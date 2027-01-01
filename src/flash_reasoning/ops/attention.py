"""PyTorch operation wrappers for Flash-Reasoning kernels.

This module provides high-level PyTorch interfaces that integrate with the
PhysicalKVAllocator and wrap the Triton kernels for tree-aware attention.
"""

from __future__ import annotations

import math
from typing import Optional

import torch

from flash_reasoning.core.memory import PhysicalKVAllocator
from flash_reasoning.core.plan import Tiling, plan_tree
from flash_reasoning.kernels.shared_prefix import shared_prefix_attention


def tree_attention(
    q: torch.Tensor,
    allocator: PhysicalKVAllocator,
    branch_ids: list[int],
    seq_lens: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    layer: int = 0,
    tiling: Optional[Tiling] = None,
) -> torch.Tensor:
    """Attention for one new token in each branch.

    What several branches have in common is found from their blocks and read once
    for all of them. The plan for that is kept until the branches change.

    Args:
        q: Queries of shape [batch, num_q_heads, head_dim], one row for each branch.
        allocator: The cache with the keys and values.
        branch_ids: The branches, in the order of `q`.
        seq_lens: Tokens to look at in each branch. All of them if left out.
        scale: 1 / sqrt(head_dim) if left out.
        layer: The layer of the cache to read.
        tiling: How to cut the work. It changes the speed and not the answer.

    Returns:
        A tensor of the shape of `q`.

    Raises:
        ValueError: If a branch does not exist, or the shapes do not fit.
    """
    if q.shape[0] != len(branch_ids):
        raise ValueError(f"{q.shape[0]} queries for {len(branch_ids)} branches")
    view = allocator.view(branch_ids, q.shape[1], tiling)
    block_table, plan = view.block_table, view.plan
    if seq_lens is None:
        seq_lens = view.seq_lens
    else:
        plan = plan_tree(
            block_table, seq_lens, allocator.block_size, q.shape[1], allocator.num_kv_heads,
            view.plan.tiling,
        ).to(q.device)
        seq_lens = seq_lens.to(q.device, torch.int32)
    keys, values = allocator.layer(layer)
    return shared_prefix_attention(q, keys, values, block_table, seq_lens, plan, scale)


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
