"""Physical KV-Cache Block Manager for Tree-Aware Attention.

This module implements a GPU memory allocator for KV-cache blocks that supports
the tree structure of reasoning models. Unlike linear sequence caches, this
allocator enables multiple branches to share common prefix blocks via reference
counting, eliminating O(n) memory redundancy.

Memory Layout:
    The cache is stored as a single contiguous tensor:
    [num_layers, num_blocks, 2, block_size, num_heads, head_dim]
                             ^
                             |-- 0=Key, 1=Value
    A branch has the same blocks in every layer.

    Blocks are allocated/freed via a free-list for O(1) operations.
    A block table maps logical token positions to physical block indices.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import torch

from flash_reasoning.core.plan import Tiling, TreePlan, plan_tree


@dataclass(slots=True)
class BlockAllocationResult:
    """Result of a block allocation request.

    Attributes:
        block_indices: Tensor of allocated block indices [num_requested].
        success: Whether all requested blocks were allocated.
        available_blocks: Number of blocks remaining after allocation.
    """

    block_indices: torch.Tensor
    success: bool
    available_blocks: int


@dataclass(slots=True)
class TreePath:
    """Represents a path from root to leaf in the reasoning tree.

    Attributes:
        block_indices: Physical block indices along this path [path_length].
        seq_len: Number of tokens in this path.
        branch_id: Unique identifier for this branch.
    """

    block_indices: torch.Tensor
    seq_len: int
    branch_id: int


@dataclass(slots=True)
class BranchView:
    """What the GPU needs to know about a set of branches.

    Attributes:
        block_table: [batch, max_blocks], filled up with -1.
        seq_lens: [batch].
        plan: How to read the blocks. See `flash_reasoning.core.plan`.
    """

    block_table: torch.Tensor
    seq_lens: torch.Tensor
    plan: TreePlan


@dataclass(slots=True)
class _CachedView:
    view: BranchView
    blocks_version: int
    lens_version: int


class PhysicalKVAllocator:
    """Manages physical KV-cache blocks for tree-structured attention.

    This allocator pre-allocates a contiguous GPU tensor and manages block
    allocation via a free-list. It supports the tree structure of reasoning
    models where multiple branches share prefix blocks.

    Key Design Decisions:
        1. Single contiguous allocation: Avoids fragmentation and enables
           efficient Triton kernel access via `tl.make_block_ptr`.
        2. Free-list mechanism: O(1) alloc/free without compaction.
        3. Reference counting: Shared prefix blocks are not freed until
           all referencing branches release them.
        4. vLLM-compatible block tables: Output format matches PagedAttention
           but with tree-aware indexing (path-based rather than linear).

    Attributes:
        num_blocks: Total number of blocks in the pool.
        block_size: Number of tokens per block.
        num_kv_heads: Number of key-value heads (for GQA/MQA).
        head_dim: Dimension per head.
        dtype: Data type for KV cache (typically float16 or bfloat16).
        device: CUDA device.
    """

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype = torch.float16,
        device: torch.device | str = "cuda",
        num_layers: int = 1,
    ) -> None:
        """Initialize the KV-cache block allocator.

        Args:
            num_blocks: Total number of blocks to pre-allocate.
            block_size: Number of tokens per block (typically 16 or 32).
            num_kv_heads: Number of KV heads (may differ from Q heads in GQA).
            head_dim: Dimension per attention head.
            dtype: Data type for cache. Defaults to float16.
            device: CUDA device. Defaults to "cuda".
            num_layers: Layers of the model. All of them follow the same tree.

        Raises:
            ValueError: If parameters are non-positive or block_size is not
                        a power of 2 (required for efficient Triton tiling).
        """
        # Input validation
        if num_blocks <= 0:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}")
        if block_size <= 0 or (block_size & (block_size - 1)) != 0:
            raise ValueError(
                f"block_size must be a positive power of 2, got {block_size}"
            )
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}")
        if num_kv_heads <= 0:
            raise ValueError(f"num_kv_heads must be positive, got {num_kv_heads}")
        if head_dim <= 0 or (head_dim & (head_dim - 1)) != 0:
            raise ValueError(
                f"head_dim must be a positive power of 2, got {head_dim}"
            )

        self.num_layers = num_layers
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = torch.device(device)

        # Pre-allocate the physical KV cache.
        # Shape: [num_layers, num_blocks, 2, block_size, num_kv_heads, head_dim]
        # The '2' dimension stores [keys, values] contiguously per block.
        # This layout optimizes for loading K and V together in the kernel.
        self._kv_cache: torch.Tensor = torch.zeros(
            (num_layers, num_blocks, 2, block_size, num_kv_heads, head_dim),
            dtype=dtype,
            device=self.device,
        )

        # Views, made once: a step asks for them at every layer.
        self._layers = [(layer[:, 0], layer[:, 1]) for layer in self._kv_cache]

        # Free list: Stack of available block indices.
        # Initialized with all blocks available (LIFO for cache locality).
        self._free_list: list[int] = list(range(num_blocks - 1, -1, -1))

        # Reference counts: Track how many branches reference each block.
        # When ref_count[i] == 0, block i is on the free list.
        self._ref_counts: list[int] = [0] * num_blocks

        # Branch tracking: Maps branch_id -> list of block indices.
        self._branch_blocks: dict[int, list[int]] = {}
        # Tokens in each branch, which can end inside its last block.
        self._branch_lens: dict[int, int] = {}
        self._next_branch_id: int = 0

        # They change when a branch gets a block, and when it gets a token.
        self._blocks_version = 0
        self._lens_version = 0
        # The last sets of branches asked for.
        self._views: dict[tuple, _CachedView] = {}

    @property
    def kv_cache(self) -> torch.Tensor:
        """The KV cache tensor of the first layer.

        Shape: [num_blocks, 2, block_size, num_kv_heads, head_dim]
        Use kv_cache[block_idx, 0] for keys, kv_cache[block_idx, 1] for values.
        """
        return self._kv_cache[0]

    def layer(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Keys and values of one layer, each [num_blocks, block_size, num_kv_heads, head_dim]."""
        return self._layers[index]

    @property
    def keys(self) -> torch.Tensor:
        """View of all key blocks of the first layer. Shape: [num_blocks, block_size, num_kv_heads, head_dim]."""
        return self._kv_cache[0, :, 0]

    @property
    def values(self) -> torch.Tensor:
        """View of all value blocks of the first layer. Shape: [num_blocks, block_size, num_kv_heads, head_dim]."""
        return self._kv_cache[0, :, 1]

    @property
    def num_free_blocks(self) -> int:
        """Number of blocks currently available."""
        return len(self._free_list)

    @property
    def num_used_blocks(self) -> int:
        """Number of blocks currently allocated."""
        return self.num_blocks - len(self._free_list)

    def alloc(self, num_requested: int) -> BlockAllocationResult:
        """Allocate block indices from the pool.

        Args:
            num_requested: Number of blocks to allocate.

        Returns:
            BlockAllocationResult with allocated indices (may be partial).

        Note:
            This is a low-level allocation. For tree-aware allocation with
            prefix sharing, use `alloc_branch` or `extend_branch`.
        """
        if num_requested <= 0:
            return BlockAllocationResult(
                block_indices=torch.empty(0, dtype=torch.int32, device=self.device),
                success=True,
                available_blocks=self.num_free_blocks,
            )

        available = min(num_requested, len(self._free_list))
        if available == 0:
            return BlockAllocationResult(
                block_indices=torch.empty(0, dtype=torch.int32, device=self.device),
                success=False,
                available_blocks=0,
            )

        allocated = self._pop_blocks(available)
        return BlockAllocationResult(
            block_indices=torch.tensor(allocated, dtype=torch.int32, device=self.device),
            success=available == num_requested,
            available_blocks=len(self._free_list),
        )

    def _pop_blocks(self, count: int) -> list[int]:
        """Take `count` blocks from the free list (LIFO). The caller checks there are enough."""
        taken = [self._free_list.pop() for _ in range(count)]
        for block_idx in taken:
            self._ref_counts[block_idx] = 1
        return taken

    def free(self, block_indices: torch.Tensor | list[int]) -> None:
        """Free block indices back to the pool.

        Args:
            block_indices: Tensor or list of block indices to free.

        Note:
            This is low-level. For tree-aware deallocation with reference
            counting, use `release_branch`.
        """
        if isinstance(block_indices, torch.Tensor):
            indices = block_indices.cpu().tolist()
        else:
            indices = block_indices

        for idx in indices:
            if 0 <= idx < self.num_blocks and self._ref_counts[idx] > 0:
                self._ref_counts[idx] = 0
                self._free_list.append(idx)

    def alloc_branch(
        self,
        num_tokens: int,
        parent_branch_id: Optional[int] = None,
        fork_position: Optional[int] = None,
    ) -> TreePath:
        """Allocate blocks for a new branch, optionally sharing prefix with parent.

        This is the primary allocation method for tree-structured generation.
        When forking from a parent branch, the new branch shares all prefix
        blocks up to `fork_position` (with incremented reference counts).

        Args:
            num_tokens: Total number of tokens in this branch path.
            parent_branch_id: ID of the parent branch to fork from (or None for root).
            fork_position: Token position at which to fork (inclusive prefix).
                           Required if parent_branch_id is provided.

        Returns:
            TreePath containing physical block indices for the full path.

        Raises:
            ValueError: If parent_branch_id is invalid or fork_position is out of range.
            RuntimeError: If insufficient blocks are available.
        """
        if num_tokens < 0:
            raise ValueError(f"num_tokens must not be negative, got {num_tokens}")
        num_blocks_needed = (num_tokens + self.block_size - 1) // self.block_size

        if parent_branch_id is None:
            # Root allocation: no prefix sharing
            return self._path(self._add_branch(self._take_blocks(num_blocks_needed), num_tokens))
        if fork_position is None:
            raise ValueError("fork_position required when forking from parent")
        return self._path(self._fork(parent_branch_id, num_tokens, fork_position))

    def fork(self, branch_id: int, count: int) -> list[int]:
        """Start `count` branches from the end of another, and return their ids.

        They share its full blocks. Each gets a copy of the last one if it is not full.

        Raises:
            ValueError: If branch_id is invalid.
            RuntimeError: If insufficient blocks are available. No branch is made then.
        """
        length = self._length(branch_id)
        needed = count if length % self.block_size else 0
        if needed > self.num_free_blocks:
            raise RuntimeError(
                f"Insufficient blocks: requested {needed}, available {self.num_free_blocks}"
            )
        return [self._fork(branch_id, length, length) for _ in range(count)]

    def _length(self, branch_id: int) -> int:
        if branch_id not in self._branch_lens:
            raise ValueError(f"Invalid branch_id: {branch_id}")
        return self._branch_lens[branch_id]

    def _fork(self, parent: int, num_tokens: int, fork_position: int) -> int:
        """A branch of `num_tokens` that leaves `parent` at `fork_position`."""
        if parent not in self._branch_blocks:
            raise ValueError(f"Invalid parent_branch_id: {parent}")
        parent_blocks = self._branch_blocks[parent]
        parent_len = self._branch_lens[parent]
        if fork_position < 0 or fork_position > parent_len:
            raise ValueError(
                f"fork_position {fork_position} out of range [0, {parent_len}]"
            )

        # Only full blocks are shared. The tokens of a block that the fork cuts in
        # two are copied, so that no branch writes over another.
        inherited = min(fork_position, num_tokens)
        num_shared_blocks = inherited // self.block_size
        num_blocks_needed = (num_tokens + self.block_size - 1) // self.block_size
        new_blocks = self._take_blocks(num_blocks_needed - num_shared_blocks)
        cut = inherited % self.block_size
        if cut:
            source = parent_blocks[num_shared_blocks]
            self._kv_cache[:, new_blocks[0], :, :cut] = self._kv_cache[:, source, :, :cut]

        # Increment ref counts on shared blocks
        shared_blocks = parent_blocks[:num_shared_blocks]
        for block_idx in shared_blocks:
            self._ref_counts[block_idx] += 1

        return self._add_branch(shared_blocks + new_blocks, num_tokens)

    def _take_blocks(self, count: int) -> list[int]:
        """Take `count` free blocks, or raise and take none."""
        if count > self.num_free_blocks:
            raise RuntimeError(
                f"Insufficient blocks: requested {count}, "
                f"available {self.num_free_blocks}"
            )
        return self._pop_blocks(count)

    def _add_branch(self, blocks: list[int], num_tokens: int) -> int:
        """Register a branch over `blocks`."""
        branch_id = self._next_branch_id
        self._next_branch_id += 1
        self._branch_blocks[branch_id] = blocks
        self._branch_lens[branch_id] = num_tokens
        return branch_id

    def _path(self, branch_id: int) -> TreePath:
        return TreePath(
            block_indices=torch.tensor(
                self._branch_blocks[branch_id], dtype=torch.int32, device=self.device
            ),
            seq_len=self._branch_lens[branch_id],
            branch_id=branch_id,
        )

    def extend_branch(self, branch_id: int, additional_tokens: int) -> TreePath:
        """Extend an existing branch with additional tokens.

        Args:
            branch_id: ID of the branch to extend.
            additional_tokens: Number of new tokens to accommodate.

        Returns:
            Updated TreePath with new block indices if needed.

        Raises:
            ValueError: If branch_id is invalid.
            RuntimeError: If insufficient blocks are available.
        """
        self.extend_branches([branch_id], additional_tokens)
        return self._path(branch_id)

    def extend_branches(self, branch_ids: Sequence[int], additional_tokens: int = 1) -> None:
        """Make room for `additional_tokens` more in each of the branches.

        Raises:
            ValueError: If a branch_id is invalid or appears twice.
            RuntimeError: If insufficient blocks are available. No branch grows then.
        """
        if additional_tokens < 0:
            raise ValueError(
                f"additional_tokens must not be negative, got {additional_tokens}"
            )
        if len(set(branch_ids)) != len(branch_ids):
            raise ValueError("A branch appears twice")

        # The new tokens fill the last block first. It is never shared unless full.
        new_lens = [self._length(branch_id) + additional_tokens for branch_id in branch_ids]
        missing = [
            (new_len + self.block_size - 1) // self.block_size - len(self._branch_blocks[branch_id])
            for branch_id, new_len in zip(branch_ids, new_lens)
        ]
        taken = self._take_blocks(sum(missing))
        for branch_id, new_len, count in zip(branch_ids, new_lens, missing):
            self._branch_lens[branch_id] = new_len
            if count:
                self._branch_blocks[branch_id].extend(taken[-count:])
                del taken[-count:]
                self._blocks_version += 1
        self._lens_version += 1

    def release_branch(self, branch_id: int) -> None:
        """Release a branch, decrementing ref counts on its blocks.

        Blocks are only returned to the free list when their ref count
        reaches zero (i.e., no other branches reference them).

        Args:
            branch_id: ID of the branch to release.
        """
        if branch_id not in self._branch_blocks:
            return

        blocks = self._branch_blocks.pop(branch_id)
        del self._branch_lens[branch_id]
        for block_idx in blocks:
            self._ref_counts[block_idx] -= 1
            if self._ref_counts[block_idx] == 0:
                self._free_list.append(block_idx)

    def get_block_table(
        self,
        branch_ids: list[int],
        max_seq_len: Optional[int] = None,
    ) -> torch.Tensor:
        """Generate a block table tensor for the given branches.

        The block table is compatible with vLLM's PagedAttention format but
        extended for tree structures. Each row represents a branch's path.

        Args:
            branch_ids: List of branch IDs to include in the table.
            max_seq_len: Maximum sequence length (in tokens) to pad to.
                        If None, uses the longest branch.

        Returns:
            Block table tensor of shape [num_branches, max_blocks].
            Padding uses -1 to indicate invalid blocks.
        """
        if not branch_ids:
            return torch.empty((0, 0), dtype=torch.int32, device=self.device)

        rows = [self._branch_blocks.get(branch_id, []) for branch_id in branch_ids]
        if max_seq_len is not None:
            max_blocks = (max_seq_len + self.block_size - 1) // self.block_size
        else:
            max_blocks = max(len(row) for row in rows)
        return torch.from_numpy(self._table(rows, max_blocks)).to(self.device)

    @staticmethod
    def _table(rows: list[list[int]], max_blocks: int) -> np.ndarray:
        table = np.full((len(rows), max_blocks), -1, dtype=np.int32)
        for i, row in enumerate(rows):
            row = row[:max_blocks]
            table[i, : len(row)] = row
        return table

    def view(
        self,
        branch_ids: Sequence[int],
        num_q_heads: int,
        tiling: Tiling | None = None,
    ) -> BranchView:
        """The block table, the lengths and the plan of some branches.

        What did not change since the last call for the same branches is not made
        again: with one more token for each, usually only the lengths are. The plan
        is made again when the branches have grown by an eighth.

        Raises:
            ValueError: If a branch_id is invalid.
        """
        ids = tuple(branch_ids)
        for branch_id in ids:
            self._length(branch_id)
        tiling = tiling or Tiling.for_cache(self.head_dim, self.dtype, self.device)
        key = (ids, num_q_heads, tiling)
        cached = self._views.get(key)
        if (
            cached is not None
            and cached.blocks_version == self._blocks_version
            and cached.lens_version == self._lens_version
        ):
            return cached.view

        lens = np.array([self._branch_lens[branch_id] for branch_id in ids], dtype=np.int32)
        seq_lens = torch.from_numpy(lens).to(self.device)
        if cached is not None and cached.blocks_version == self._blocks_version:
            view = BranchView(cached.view.block_table, seq_lens, cached.view.plan)
        else:
            rows = [self._branch_blocks[branch_id] for branch_id in ids]
            table = self._table(rows, max(map(len, rows), default=0))
            # A branch keeps the blocks it has, so an old plan is still right.
            plan = cached.view.plan if cached is not None else None
            if plan is None or sum(map(len, rows)) * 8 > plan.blocks_flat * 9:
                plan = plan_tree(
                    table, lens, self.block_size, num_q_heads, self.num_kv_heads, tiling
                ).to(self.device)
            view = BranchView(torch.from_numpy(table).to(self.device), seq_lens, plan)
        self._views.pop(key, None)
        self._views[key] = _CachedView(view, self._blocks_version, self._lens_version)
        if len(self._views) > 4:
            del self._views[next(iter(self._views))]
        return view

    def get_seq_lens(self, branch_ids: list[int]) -> torch.Tensor:
        """Get sequence lengths for the given branches.

        Returns:
            Tensor of shape [num_branches] with token counts, 0 for an unknown branch.
        """
        seq_lens = [self._branch_lens.get(bid, 0) for bid in branch_ids]
        return torch.tensor(seq_lens, dtype=torch.int32, device=self.device)

    def write_kv(
        self,
        branch_id: int,
        token_positions: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        layer: int = 0,
    ) -> None:
        """Write key-value pairs to the cache at specified positions.

        Args:
            branch_id: Branch to write to.
            token_positions: Positions in the sequence [num_tokens].
            keys: Key tensor [num_tokens, num_kv_heads, head_dim].
            values: Value tensor [num_tokens, num_kv_heads, head_dim].
            layer: The layer they belong to.

        Raises:
            ValueError: If shapes don't match or positions are out of range.
        """
        if branch_id not in self._branch_blocks:
            raise ValueError(f"Invalid branch_id: {branch_id}")

        blocks = self._branch_blocks[branch_id]
        if not blocks:
            raise ValueError(f"Branch {branch_id} has no allocated blocks")

        # Validate shapes
        num_tokens = token_positions.shape[0]
        assert keys.shape == (num_tokens, self.num_kv_heads, self.head_dim), (
            f"Keys shape mismatch: expected ({num_tokens}, {self.num_kv_heads}, "
            f"{self.head_dim}), got {keys.shape}"
        )
        assert values.shape == keys.shape, (
            f"Values shape mismatch: expected {keys.shape}, got {values.shape}"
        )

        if num_tokens == 0:
            return

        positions = token_positions.to(self.device, torch.long)
        seq_len = self._branch_lens[branch_id]
        first, last = int(positions.min()), int(positions.max())
        if first < 0 or last >= seq_len:
            raise ValueError(
                f"Positions from {first} to {last} out of range [0, {seq_len}) "
                f"for branch {branch_id}"
            )

        block_table = torch.tensor(blocks, dtype=torch.long, device=self.device)
        physical = block_table[positions // self.block_size]
        offset = positions % self.block_size
        cache = self._kv_cache[layer]
        cache[physical, 0, offset] = keys.to(self.device, self.dtype)
        cache[physical, 1, offset] = values.to(self.device, self.dtype)

    def write_last(
        self,
        view: BranchView,
        keys: torch.Tensor,
        values: torch.Tensor,
        layer: int = 0,
    ) -> None:
        """Write the last token of every branch of a view, with no trip to the CPU.

        Args:
            view: From `view`, after `extend_branches`.
            keys, values: [batch, num_kv_heads, head_dim].
            layer: The layer they belong to.
        """
        last = (view.seq_lens - 1).long()
        blocks = view.block_table.gather(1, (last // self.block_size)[:, None])[:, 0].long()
        offset = last % self.block_size
        cache = self._kv_cache[layer]
        cache[blocks, 0, offset] = keys.to(self.dtype)
        cache[blocks, 1, offset] = values.to(self.dtype)

    def reset(self) -> None:
        """Reset the allocator to initial state, freeing all blocks."""
        self._free_list = list(range(self.num_blocks - 1, -1, -1))
        self._ref_counts = [0] * self.num_blocks
        self._branch_blocks.clear()
        self._branch_lens.clear()
        self._next_branch_id = 0
        self._views.clear()
        # Optionally zero the cache (for debugging)
        # self._kv_cache.zero_()

    def memory_stats(self) -> dict[str, int | float]:
        """Return memory usage statistics.

        Returns:
            Dictionary with memory usage information.
        """
        bytes_per_block = (
            2  # K and V
            * self.num_layers
            * self.block_size
            * self.num_kv_heads
            * self.head_dim
            * self._kv_cache.element_size()
        )
        total_bytes = self.num_blocks * bytes_per_block
        used_bytes = self.num_used_blocks * bytes_per_block

        return {
            "num_blocks": self.num_blocks,
            "num_used_blocks": self.num_used_blocks,
            "num_free_blocks": self.num_free_blocks,
            "num_branches": len(self._branch_blocks),
            "total_bytes": total_bytes,
            "used_bytes": used_bytes,
            "utilization": used_bytes / total_bytes if total_bytes > 0 else 0.0,
        }
