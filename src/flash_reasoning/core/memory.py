"""Physical KV-Cache Block Manager for Tree-Aware Attention.

This module implements a GPU memory allocator for KV-cache blocks that supports
the tree structure of reasoning models. Unlike linear sequence caches, this
allocator enables multiple branches to share common prefix blocks via reference
counting, eliminating O(n) memory redundancy.

Memory Layout:
    The cache is stored as a single contiguous tensor:
    [num_blocks, 2, block_size, num_heads, head_dim]
                 ^
                 |-- 0=Key, 1=Value

    Blocks are allocated/freed via a free-list for O(1) operations.
    A block table maps logical token positions to physical block indices.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch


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
    ) -> None:
        """Initialize the KV-cache block allocator.

        Args:
            num_blocks: Total number of blocks to pre-allocate.
            block_size: Number of tokens per block (typically 16 or 32).
            num_kv_heads: Number of KV heads (may differ from Q heads in GQA).
            head_dim: Dimension per attention head.
            dtype: Data type for cache. Defaults to float16.
            device: CUDA device. Defaults to "cuda".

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
        if num_kv_heads <= 0:
            raise ValueError(f"num_kv_heads must be positive, got {num_kv_heads}")
        if head_dim <= 0 or (head_dim & (head_dim - 1)) != 0:
            raise ValueError(
                f"head_dim must be a positive power of 2, got {head_dim}"
            )

        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = torch.device(device)

        # Pre-allocate the physical KV cache.
        # Shape: [num_blocks, 2, block_size, num_kv_heads, head_dim]
        # The '2' dimension stores [keys, values] contiguously per block.
        # This layout optimizes for loading K and V together in the kernel.
        self._kv_cache: torch.Tensor = torch.zeros(
            (num_blocks, 2, block_size, num_kv_heads, head_dim),
            dtype=dtype,
            device=self.device,
        )

        # Free list: Stack of available block indices.
        # Initialized with all blocks available (LIFO for cache locality).
        self._free_list: list[int] = list(range(num_blocks - 1, -1, -1))

        # Reference counts: Track how many branches reference each block.
        # When ref_count[i] == 0, block i is on the free list.
        self._ref_counts: torch.Tensor = torch.zeros(
            num_blocks, dtype=torch.int32, device="cpu"
        )

        # Branch tracking: Maps branch_id -> list of block indices.
        self._branch_blocks: dict[int, list[int]] = {}
        self._next_branch_id: int = 0

    @property
    def kv_cache(self) -> torch.Tensor:
        """The underlying KV cache tensor.

        Shape: [num_blocks, 2, block_size, num_kv_heads, head_dim]
        Use kv_cache[block_idx, 0] for keys, kv_cache[block_idx, 1] for values.
        """
        return self._kv_cache

    @property
    def keys(self) -> torch.Tensor:
        """View of all key blocks. Shape: [num_blocks, block_size, num_kv_heads, head_dim]."""
        return self._kv_cache[:, 0]

    @property
    def values(self) -> torch.Tensor:
        """View of all value blocks. Shape: [num_blocks, block_size, num_kv_heads, head_dim]."""
        return self._kv_cache[:, 1]

    @property
    def num_free_blocks(self) -> int:
        """Number of blocks currently available."""
        return len(self._free_list)

    @property
    def num_used_blocks(self) -> int:
        """Number of blocks currently allocated."""
        return self.num_blocks - len(self._free_list)

    def alloc(self, num_requested: int) -> BlockAllocationResult:
        """Allocate contiguous block indices from the pool.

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

        # Pop from free list (LIFO)
        allocated: list[int] = []
        for _ in range(available):
            block_idx = self._free_list.pop()
            self._ref_counts[block_idx] = 1
            allocated.append(block_idx)

        return BlockAllocationResult(
            block_indices=torch.tensor(allocated, dtype=torch.int32, device=self.device),
            success=available == num_requested,
            available_blocks=len(self._free_list),
        )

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
        num_blocks_needed = (num_tokens + self.block_size - 1) // self.block_size

        if parent_branch_id is None:
            # Root allocation: no prefix sharing
            result = self.alloc(num_blocks_needed)
            if not result.success:
                raise RuntimeError(
                    f"Insufficient blocks: requested {num_blocks_needed}, "
                    f"available {result.available_blocks}"
                )

            branch_id = self._next_branch_id
            self._next_branch_id += 1
            self._branch_blocks[branch_id] = result.block_indices.cpu().tolist()

            return TreePath(
                block_indices=result.block_indices,
                seq_len=num_tokens,
                branch_id=branch_id,
            )

        # Forking from parent: share prefix blocks
        if parent_branch_id not in self._branch_blocks:
            raise ValueError(f"Invalid parent_branch_id: {parent_branch_id}")
        if fork_position is None:
            raise ValueError("fork_position required when forking from parent")

        parent_blocks = self._branch_blocks[parent_branch_id]
        parent_token_count = len(parent_blocks) * self.block_size

        if fork_position < 0 or fork_position > parent_token_count:
            raise ValueError(
                f"fork_position {fork_position} out of range [0, {parent_token_count}]"
            )

        # Calculate how many parent blocks to share
        num_shared_blocks = (fork_position + self.block_size - 1) // self.block_size
        num_shared_blocks = min(num_shared_blocks, len(parent_blocks))

        # Calculate how many new blocks we need
        num_new_blocks = num_blocks_needed - num_shared_blocks
        if num_new_blocks < 0:
            num_new_blocks = 0
            num_shared_blocks = num_blocks_needed

        # Allocate new blocks
        if num_new_blocks > 0:
            result = self.alloc(num_new_blocks)
            if not result.success:
                raise RuntimeError(
                    f"Insufficient blocks: requested {num_new_blocks}, "
                    f"available {result.available_blocks}"
                )
            new_block_list = result.block_indices.cpu().tolist()
        else:
            new_block_list = []

        # Increment ref counts on shared blocks
        shared_blocks = parent_blocks[:num_shared_blocks]
        for block_idx in shared_blocks:
            self._ref_counts[block_idx] += 1

        # Construct the full path
        all_blocks = shared_blocks + new_block_list

        branch_id = self._next_branch_id
        self._next_branch_id += 1
        self._branch_blocks[branch_id] = all_blocks

        return TreePath(
            block_indices=torch.tensor(all_blocks, dtype=torch.int32, device=self.device),
            seq_len=num_tokens,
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
        if branch_id not in self._branch_blocks:
            raise ValueError(f"Invalid branch_id: {branch_id}")

        current_blocks = self._branch_blocks[branch_id]
        current_capacity = len(current_blocks) * self.block_size

        # Calculate how many tokens we can still fit in the last block
        # For simplicity, we assume the branch is at full capacity
        new_total_blocks = (
            current_capacity + additional_tokens + self.block_size - 1
        ) // self.block_size
        new_blocks_needed = new_total_blocks - len(current_blocks)

        if new_blocks_needed > 0:
            result = self.alloc(new_blocks_needed)
            if not result.success:
                raise RuntimeError(
                    f"Insufficient blocks: requested {new_blocks_needed}, "
                    f"available {result.available_blocks}"
                )
            current_blocks.extend(result.block_indices.cpu().tolist())

        return TreePath(
            block_indices=torch.tensor(
                current_blocks, dtype=torch.int32, device=self.device
            ),
            seq_len=current_capacity + additional_tokens,
            branch_id=branch_id,
        )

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

        # Gather block lists for each branch
        block_lists: list[list[int]] = []
        for bid in branch_ids:
            if bid in self._branch_blocks:
                block_lists.append(self._branch_blocks[bid])
            else:
                block_lists.append([])

        # Determine max blocks
        if max_seq_len is not None:
            max_blocks = (max_seq_len + self.block_size - 1) // self.block_size
        else:
            max_blocks = max(len(bl) for bl in block_lists) if block_lists else 0

        if max_blocks == 0:
            return torch.empty(
                (len(branch_ids), 0), dtype=torch.int32, device=self.device
            )

        # Build padded block table
        block_table = torch.full(
            (len(branch_ids), max_blocks),
            fill_value=-1,
            dtype=torch.int32,
            device=self.device,
        )

        for i, blocks in enumerate(block_lists):
            valid_len = min(len(blocks), max_blocks)
            if valid_len > 0:
                block_table[i, :valid_len] = torch.tensor(
                    blocks[:valid_len], dtype=torch.int32, device=self.device
                )

        return block_table

    def get_seq_lens(self, branch_ids: list[int]) -> torch.Tensor:
        """Get sequence lengths for the given branches.

        Returns:
            Tensor of shape [num_branches] with token counts.
        """
        # Note: This returns the capacity, not actual tokens stored.
        # In practice, you'd track actual seq_len separately.
        seq_lens = []
        for bid in branch_ids:
            if bid in self._branch_blocks:
                seq_lens.append(len(self._branch_blocks[bid]) * self.block_size)
            else:
                seq_lens.append(0)
        return torch.tensor(seq_lens, dtype=torch.int32, device=self.device)

    def write_kv(
        self,
        branch_id: int,
        token_positions: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> None:
        """Write key-value pairs to the cache at specified positions.

        Args:
            branch_id: Branch to write to.
            token_positions: Positions in the sequence [num_tokens].
            keys: Key tensor [num_tokens, num_kv_heads, head_dim].
            values: Value tensor [num_tokens, num_kv_heads, head_dim].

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

        # Convert positions to block indices and offsets
        positions = token_positions.cpu().tolist()
        max_pos = len(blocks) * self.block_size

        for i, pos in enumerate(positions):
            if pos < 0 or pos >= max_pos:
                raise ValueError(
                    f"Position {pos} out of range [0, {max_pos}) for branch {branch_id}"
                )

            block_idx_in_path = pos // self.block_size
            offset_in_block = pos % self.block_size
            physical_block = blocks[block_idx_in_path]

            # Write K and V
            self._kv_cache[physical_block, 0, offset_in_block] = keys[i]
            self._kv_cache[physical_block, 1, offset_in_block] = values[i]

    def reset(self) -> None:
        """Reset the allocator to initial state, freeing all blocks."""
        self._free_list = list(range(self.num_blocks - 1, -1, -1))
        self._ref_counts.zero_()
        self._branch_blocks.clear()
        self._next_branch_id = 0
        # Optionally zero the cache (for debugging)
        # self._kv_cache.zero_()

    def memory_stats(self) -> dict[str, int | float]:
        """Return memory usage statistics.

        Returns:
            Dictionary with memory usage information.
        """
        bytes_per_block = (
            2  # K and V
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
