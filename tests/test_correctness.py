"""Correctness tests for Flash-Reasoning tree attention.

This module verifies that the Triton tree_decode_kernel produces numerically
equivalent results to PyTorch's scaled_dot_product_attention.

Test Scenarios:
    1. Single branch (linear sequence) - baseline correctness
    2. Forked tree (1 root -> 2 branches) - shared prefix handling
    3. Multi-level tree - deep tree structure
    4. GQA configurations - grouped query attention

Tolerance:
    Float16 has ~3 decimal digits of precision. We use:
    - rtol=1e-2, atol=1e-2 for float16
    - rtol=1e-5, atol=1e-5 for float32
"""

from __future__ import annotations

import math

import pytest
import torch

from flash_reasoning.core.memory import PhysicalKVAllocator
from flash_reasoning.kernels.tree_attention import tree_decode_attention
from flash_reasoning.ops.attention import reference_attention


def _check_cuda_available() -> None:
    """Skip test if CUDA is not available."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")


def _extract_kv_for_branch(
    allocator: PhysicalKVAllocator,
    branch_id: int,
    seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract linearized K, V tensors for a branch from the allocator.

    This reconstructs the full K, V sequence from scattered blocks for
    comparison with reference implementation.

    Args:
        allocator: The allocator containing the KV cache.
        branch_id: Branch to extract.
        seq_len: Number of valid tokens.

    Returns:
        Tuple of (K, V) tensors, each [1, num_kv_heads, seq_len, head_dim].
    """
    blocks = allocator._branch_blocks[branch_id]
    block_size = allocator.block_size
    num_kv_heads = allocator.num_kv_heads
    head_dim = allocator.head_dim

    k_list: list[torch.Tensor] = []
    v_list: list[torch.Tensor] = []

    tokens_collected = 0
    for block_idx in blocks:
        if tokens_collected >= seq_len:
            break

        tokens_in_block = min(block_size, seq_len - tokens_collected)
        # K shape from cache: [block_size, num_kv_heads, head_dim]
        k_block = allocator.keys[block_idx, :tokens_in_block]  # [T, H, D]
        v_block = allocator.values[block_idx, :tokens_in_block]

        k_list.append(k_block)
        v_list.append(v_block)
        tokens_collected += tokens_in_block

    # Concatenate: [seq_len, num_kv_heads, head_dim]
    k = torch.cat(k_list, dim=0)
    v = torch.cat(v_list, dim=0)

    # Transpose to [1, num_kv_heads, seq_len, head_dim] for SDPA
    k = k.permute(1, 0, 2).unsqueeze(0)
    v = v.permute(1, 0, 2).unsqueeze(0)

    return k, v


class TestTreeDecodeKernel:
    """Test suite for tree_decode_attention Triton kernel."""

    @pytest.fixture(autouse=True)
    def setup(self) -> None:
        """Common test configuration."""
        _check_cuda_available()
        self.device = torch.device("cuda")
        self.dtype = torch.float16
        # Tolerance for float16
        self.rtol = 1e-2
        self.atol = 1e-2

    def test_single_branch_basic(self) -> None:
        """Test single branch (no tree structure) - baseline correctness."""
        # Configuration
        num_blocks = 64
        block_size = 16
        num_kv_heads = 8
        num_q_heads = 32  # 4x GQA
        head_dim = 64
        seq_len = 48  # 3 blocks

        # Create allocator and allocate a branch
        allocator = PhysicalKVAllocator(
            num_blocks=num_blocks,
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=self.dtype,
            device=self.device,
        )

        path = allocator.alloc_branch(seq_len)

        # Generate random K, V and write to cache
        k_data = torch.randn(
            seq_len, num_kv_heads, head_dim,
            dtype=self.dtype, device=self.device
        )
        v_data = torch.randn(
            seq_len, num_kv_heads, head_dim,
            dtype=self.dtype, device=self.device
        )

        positions = torch.arange(seq_len, device=self.device)
        allocator.write_kv(path.branch_id, positions, k_data, v_data)

        # Generate query
        q = torch.randn(1, num_q_heads, head_dim, dtype=self.dtype, device=self.device)

        # Run Triton kernel
        block_table = allocator.get_block_table([path.branch_id])
        seq_lens = torch.tensor([seq_len], dtype=torch.int32, device=self.device)

        triton_out = tree_decode_attention(
            q=q,
            k_cache=allocator.keys,
            v_cache=allocator.values,
            block_table=block_table,
            seq_lens=seq_lens,
        )

        # Run reference
        k_ref, v_ref = _extract_kv_for_branch(allocator, path.branch_id, seq_len)
        ref_out = reference_attention(q, k_ref, v_ref)

        # Compare
        torch.testing.assert_close(
            triton_out, ref_out,
            rtol=self.rtol, atol=self.atol,
            msg="Single branch output mismatch"
        )

    def test_forked_tree_shared_prefix(self) -> None:
        """Test forked tree: 1 root -> 2 branches with shared prefix.

        This is the critical test for tree-aware attention. Two branches
        share a common prefix (root), but diverge at a fork point.

        Tree Structure:
            Root (64 tokens)
               ├── Branch 1 (+16 new tokens = 80 total)
               └── Branch 2 (+16 new tokens = 80 total)

        The Triton kernel must:
            1. Correctly iterate over shared root blocks for both branches.
            2. Then continue to branch-specific blocks.
            3. Produce outputs identical to processing each linearized sequence.
        """
        # Configuration
        num_blocks = 128
        block_size = 16
        num_kv_heads = 8
        num_q_heads = 32
        head_dim = 64

        # Sequence lengths
        root_len = 64  # 4 blocks
        branch_extension = 16  # 1 block per branch
        total_len = root_len + branch_extension  # 80 tokens

        allocator = PhysicalKVAllocator(
            num_blocks=num_blocks,
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=self.dtype,
            device=self.device,
        )

        # Allocate root
        root = allocator.alloc_branch(root_len)

        # Generate and write root K, V
        k_root = torch.randn(
            root_len, num_kv_heads, head_dim,
            dtype=self.dtype, device=self.device
        )
        v_root = torch.randn(
            root_len, num_kv_heads, head_dim,
            dtype=self.dtype, device=self.device
        )
        allocator.write_kv(
            root.branch_id,
            torch.arange(root_len, device=self.device),
            k_root, v_root
        )

        # Fork into two branches at position 64
        branch1 = allocator.alloc_branch(
            total_len, parent_branch_id=root.branch_id, fork_position=root_len
        )
        branch2 = allocator.alloc_branch(
            total_len, parent_branch_id=root.branch_id, fork_position=root_len
        )

        # Generate and write branch-specific K, V
        k_b1 = torch.randn(
            branch_extension, num_kv_heads, head_dim,
            dtype=self.dtype, device=self.device
        )
        v_b1 = torch.randn(
            branch_extension, num_kv_heads, head_dim,
            dtype=self.dtype, device=self.device
        )
        k_b2 = torch.randn(
            branch_extension, num_kv_heads, head_dim,
            dtype=self.dtype, device=self.device
        )
        v_b2 = torch.randn(
            branch_extension, num_kv_heads, head_dim,
            dtype=self.dtype, device=self.device
        )

        # Write to branches (positions 64-79)
        branch_positions = torch.arange(
            root_len, total_len, device=self.device
        )
        allocator.write_kv(branch1.branch_id, branch_positions, k_b1, v_b1)
        allocator.write_kv(branch2.branch_id, branch_positions, k_b2, v_b2)

        # Generate queries for both branches (batch=2)
        q = torch.randn(2, num_q_heads, head_dim, dtype=self.dtype, device=self.device)

        # Run Triton kernel
        branch_ids = [branch1.branch_id, branch2.branch_id]
        block_table = allocator.get_block_table(branch_ids)
        seq_lens = torch.tensor(
            [total_len, total_len], dtype=torch.int32, device=self.device
        )

        triton_out = tree_decode_attention(
            q=q,
            k_cache=allocator.keys,
            v_cache=allocator.values,
            block_table=block_table,
            seq_lens=seq_lens,
        )

        # Run reference for each branch
        k1_ref, v1_ref = _extract_kv_for_branch(allocator, branch1.branch_id, total_len)
        k2_ref, v2_ref = _extract_kv_for_branch(allocator, branch2.branch_id, total_len)

        ref_out1 = reference_attention(q[0:1], k1_ref, v1_ref)
        ref_out2 = reference_attention(q[1:2], k2_ref, v2_ref)
        ref_out = torch.cat([ref_out1, ref_out2], dim=0)

        # Compare
        torch.testing.assert_close(
            triton_out, ref_out,
            rtol=self.rtol, atol=self.atol,
            msg="Forked tree output mismatch"
        )

        # Verify that blocks are actually shared
        root_blocks = allocator._branch_blocks[root.branch_id]
        b1_blocks = allocator._branch_blocks[branch1.branch_id]
        b2_blocks = allocator._branch_blocks[branch2.branch_id]

        # First 4 blocks should be shared
        assert b1_blocks[:4] == root_blocks[:4], "Branch 1 should share root blocks"
        assert b2_blocks[:4] == root_blocks[:4], "Branch 2 should share root blocks"

        # 5th block should differ
        assert b1_blocks[4] != b2_blocks[4], "Branch extensions should use different blocks"

    def test_different_seq_lengths(self) -> None:
        """Test batch with different sequence lengths."""
        num_blocks = 64
        block_size = 16
        num_kv_heads = 4
        num_q_heads = 16
        head_dim = 64

        allocator = PhysicalKVAllocator(
            num_blocks=num_blocks,
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=self.dtype,
            device=self.device,
        )

        # Different seq lengths
        seq_lens_list = [32, 48, 16]
        branch_ids: list[int] = []

        for seq_len in seq_lens_list:
            path = allocator.alloc_branch(seq_len)
            branch_ids.append(path.branch_id)

            k = torch.randn(seq_len, num_kv_heads, head_dim, dtype=self.dtype, device=self.device)
            v = torch.randn(seq_len, num_kv_heads, head_dim, dtype=self.dtype, device=self.device)
            allocator.write_kv(
                path.branch_id,
                torch.arange(seq_len, device=self.device),
                k, v
            )

        # Queries
        batch = len(seq_lens_list)
        q = torch.randn(batch, num_q_heads, head_dim, dtype=self.dtype, device=self.device)

        # Triton
        block_table = allocator.get_block_table(branch_ids)
        seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32, device=self.device)

        triton_out = tree_decode_attention(
            q=q,
            k_cache=allocator.keys,
            v_cache=allocator.values,
            block_table=block_table,
            seq_lens=seq_lens,
        )

        # Reference
        for i, (bid, sl) in enumerate(zip(branch_ids, seq_lens_list)):
            k_ref, v_ref = _extract_kv_for_branch(allocator, bid, sl)
            ref_out = reference_attention(q[i:i+1], k_ref, v_ref)

            torch.testing.assert_close(
                triton_out[i:i+1], ref_out,
                rtol=self.rtol, atol=self.atol,
                msg=f"Mismatch for batch element {i} with seq_len={sl}"
            )

    def test_mha_no_gqa(self) -> None:
        """Test standard MHA (num_q_heads == num_kv_heads)."""
        num_blocks = 32
        block_size = 16
        num_heads = 8  # Same for Q and KV
        head_dim = 64
        seq_len = 32

        allocator = PhysicalKVAllocator(
            num_blocks=num_blocks,
            block_size=block_size,
            num_kv_heads=num_heads,
            head_dim=head_dim,
            dtype=self.dtype,
            device=self.device,
        )

        path = allocator.alloc_branch(seq_len)
        k = torch.randn(seq_len, num_heads, head_dim, dtype=self.dtype, device=self.device)
        v = torch.randn(seq_len, num_heads, head_dim, dtype=self.dtype, device=self.device)
        allocator.write_kv(
            path.branch_id, torch.arange(seq_len, device=self.device), k, v
        )

        q = torch.randn(1, num_heads, head_dim, dtype=self.dtype, device=self.device)

        block_table = allocator.get_block_table([path.branch_id])
        seq_lens = torch.tensor([seq_len], dtype=torch.int32, device=self.device)

        triton_out = tree_decode_attention(
            q=q,
            k_cache=allocator.keys,
            v_cache=allocator.values,
            block_table=block_table,
            seq_lens=seq_lens,
        )

        k_ref, v_ref = _extract_kv_for_branch(allocator, path.branch_id, seq_len)
        ref_out = reference_attention(q, k_ref, v_ref)

        torch.testing.assert_close(
            triton_out, ref_out,
            rtol=self.rtol, atol=self.atol,
            msg="MHA (no GQA) output mismatch"
        )


class TestPhysicalKVAllocator:
    """Unit tests for the PhysicalKVAllocator."""

    @pytest.fixture(autouse=True)
    def setup(self) -> None:
        _check_cuda_available()
        self.device = torch.device("cuda")

    def test_basic_alloc_free(self) -> None:
        """Test basic allocation and deallocation."""
        allocator = PhysicalKVAllocator(
            num_blocks=16, block_size=16, num_kv_heads=4, head_dim=64,
            device=self.device
        )

        assert allocator.num_free_blocks == 16
        assert allocator.num_used_blocks == 0

        result = allocator.alloc(4)
        assert result.success
        assert len(result.block_indices) == 4
        assert allocator.num_free_blocks == 12

        allocator.free(result.block_indices)
        assert allocator.num_free_blocks == 16

    def test_alloc_exhaustion(self) -> None:
        """Test behavior when blocks are exhausted."""
        allocator = PhysicalKVAllocator(
            num_blocks=8, block_size=16, num_kv_heads=4, head_dim=64,
            device=self.device
        )

        result = allocator.alloc(10)  # Request more than available
        assert not result.success
        assert len(result.block_indices) == 8  # Partial allocation

    def test_branch_allocation_and_forking(self) -> None:
        """Test tree-aware branch allocation with prefix sharing."""
        allocator = PhysicalKVAllocator(
            num_blocks=32, block_size=16, num_kv_heads=4, head_dim=64,
            device=self.device
        )

        # Allocate root
        root = allocator.alloc_branch(64)  # 4 blocks
        assert root.branch_id == 0
        assert len(root.block_indices) == 4

        # Fork from root
        child1 = allocator.alloc_branch(80, root.branch_id, 64)  # 5 blocks
        child2 = allocator.alloc_branch(80, root.branch_id, 64)

        # Should share first 4 blocks
        assert (child1.block_indices[:4] == root.block_indices).all()
        assert (child2.block_indices[:4] == root.block_indices).all()

        # 5th blocks should differ
        assert child1.block_indices[4] != child2.block_indices[4]

        # Check reference counts
        for idx in root.block_indices.tolist():
            assert allocator._ref_counts[idx] == 3  # root + 2 children

    def test_branch_release_with_ref_counting(self) -> None:
        """Test that shared blocks are only freed when all refs are released."""
        allocator = PhysicalKVAllocator(
            num_blocks=16, block_size=16, num_kv_heads=4, head_dim=64,
            device=self.device
        )

        root = allocator.alloc_branch(32)  # 2 blocks
        child = allocator.alloc_branch(48, root.branch_id, 32)  # 3 blocks

        initial_free = allocator.num_free_blocks

        # Release child - shared blocks should stay allocated
        allocator.release_branch(child.branch_id)

        # Only the 1 unique child block should be freed
        assert allocator.num_free_blocks == initial_free + 1

        # Release root - all blocks should be freed now
        allocator.release_branch(root.branch_id)
        assert allocator.num_free_blocks == initial_free + 3

    def test_block_table_generation(self) -> None:
        """Test block table generation for batched attention."""
        allocator = PhysicalKVAllocator(
            num_blocks=32, block_size=16, num_kv_heads=4, head_dim=64,
            device=self.device
        )

        p1 = allocator.alloc_branch(32)  # 2 blocks
        p2 = allocator.alloc_branch(48)  # 3 blocks
        p3 = allocator.alloc_branch(16)  # 1 block

        block_table = allocator.get_block_table([p1.branch_id, p2.branch_id, p3.branch_id])

        assert block_table.shape == (3, 3)  # max 3 blocks
        # Check padding
        assert block_table[0, 2] == -1  # p1 only has 2 blocks
        assert block_table[2, 1] == -1  # p3 only has 1 block
        assert block_table[2, 2] == -1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
