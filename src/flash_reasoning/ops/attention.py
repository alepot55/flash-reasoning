"""PyTorch operation wrappers for Flash-Reasoning kernels.

This module provides high-level PyTorch interfaces that integrate with the
PhysicalKVAllocator and wrap the Triton kernels for tree-aware attention.
"""

from __future__ import annotations

import math
from typing import Optional

import torch

from flash_reasoning.core.memory import PhysicalKVAllocator
from flash_reasoning.kernels.tree_attention import tree_decode_attention


def tree_attention(
    q: torch.Tensor,
    allocator: PhysicalKVAllocator,
    branch_ids: list[int],
    seq_lens: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """Compute tree-aware decode attention using the physical allocator.

    This is the primary user-facing API for tree attention. It extracts the
    KV cache and block table from the allocator and dispatches to the Triton
    kernel.

    Args:
        q: Query tensor of shape [batch, num_q_heads, head_dim].
           batch must equal len(branch_ids).
        allocator: The PhysicalKVAllocator managing the KV cache.
        branch_ids: List of branch IDs to compute attention for.
                    Each branch represents a path in the reasoning tree.
        seq_lens: Optional sequence lengths. If None, uses the length of each branch.
        scale: Attention scale. If None, uses 1/sqrt(head_dim).

    Returns:
        Output tensor of shape [batch, num_q_heads, head_dim].

    Raises:
        AssertionError: If tensor shapes are incompatible.
        ValueError: If any branch_id is invalid.

    Example:
        >>> allocator = PhysicalKVAllocator(1024, 16, 8, 128)
        >>> root = allocator.alloc_branch(64)
        >>> branch1 = allocator.alloc_branch(80, root.branch_id, 64)
        >>> branch2 = allocator.alloc_branch(80, root.branch_id, 64)
        >>> q = torch.randn(2, 32, 128, device="cuda", dtype=torch.float16)
        >>> out = tree_attention(q, allocator, [branch1.branch_id, branch2.branch_id])
    """
    batch = len(branch_ids)
    assert q.shape[0] == batch, (
        f"Query batch size ({q.shape[0]}) != len(branch_ids) ({batch})"
    )

    for branch_id in branch_ids:
        if branch_id not in allocator._branch_blocks:
            raise ValueError(f"Invalid branch_id: {branch_id}")

    # Get block table
    block_table = allocator.get_block_table(branch_ids)

    # Get sequence lengths if not provided
    if seq_lens is None:
        seq_lens = allocator.get_seq_lens(branch_ids)

    # Extract K and V caches (reshape from [blocks, 2, ...] to separate tensors)
    k_cache = allocator.keys  # [num_blocks, block_size, num_kv_heads, head_dim]
    v_cache = allocator.values

    return tree_decode_attention(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        block_table=block_table,
        seq_lens=seq_lens,
        scale=scale,
    )


def reference_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """Reference implementation using PyTorch's scaled_dot_product_attention.

    This is used for correctness testing against the Triton kernel.

    Args:
        q: Query tensor [batch, num_q_heads, seq_len_q, head_dim] or
           [batch, num_q_heads, head_dim] for single-token decode.
        k: Key tensor [batch, num_kv_heads, seq_len_kv, head_dim].
        v: Value tensor [batch, num_kv_heads, seq_len_kv, head_dim].
        scale: Optional scale factor.

    Returns:
        Output tensor same shape as q.
    """
    # Handle decode case: add seq_len=1 dimension
    squeeze_output = False
    if q.dim() == 3:
        q = q.unsqueeze(2)  # [batch, heads, 1, dim]
        squeeze_output = True

    batch, num_q_heads, seq_len_q, head_dim = q.shape
    _, num_kv_heads, seq_len_kv, _ = k.shape

    # GQA expansion: repeat KV heads to match Q heads
    if num_q_heads != num_kv_heads:
        assert num_q_heads % num_kv_heads == 0
        repeat_factor = num_q_heads // num_kv_heads
        k = k.repeat_interleave(repeat_factor, dim=1)
        v = v.repeat_interleave(repeat_factor, dim=1)

    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)

    # Use PyTorch's optimized SDPA
    out = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, scale=scale, is_causal=False
    )

    if squeeze_output:
        out = out.squeeze(2)

    return out
