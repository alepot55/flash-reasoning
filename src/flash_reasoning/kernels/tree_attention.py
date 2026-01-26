"""Tree-Aware Decode Attention Triton Kernel.

This module implements a Grouped-Query Attention (GQA) kernel optimized for
tree-structured KV-cache access. Unlike standard attention kernels that iterate
over linear sequences, this kernel follows a block table that represents paths
from root to leaf in a reasoning tree.

Key Optimizations:
    1. Online Softmax: FlashAttention-style numerically stable attention with
       O(1) memory per query token (no materialization of full attention matrix).
    2. Non-contiguous KV Loading: Uses block table indirection to load KV blocks
       that may be physically scattered (due to shared prefix allocation).
    3. **Fused GQA**: Each program loads K/V once and computes attention for ALL
       Q heads that share that KV head. This reduces KV memory traffic by the
       GQA ratio (e.g., 4x for 32 Q heads / 8 KV heads).
    4. Autotuning: Explores optimal thread-block configurations (num_warps,
       num_stages) for different GPU architectures (A100 vs H100).

Memory Access Pattern:
    For each query (leaf node), the kernel:
    1. Loads the query vectors for all Q heads in the GQA group.
    2. Iterates over the block table to load KV blocks ONCE per group.
    3. For shared prefix blocks, the same physical block is accessed by multiple
       branches (L2 cache hit expected for concurrent tree decoding).
    4. Accumulates attention using online softmax (running max + sum) per Q head.
    5. Writes output vectors for all Q heads in the group.

Performance Notes:
    - BLOCK_SIZE should match the KV cache block size for aligned access.
    - Tile sizes are chosen for A100/H100 SRAM (~164KB L1/shared).
    - HEAD_DIM is typically 64 or 128; we tile over it if necessary.

Autotuning Strategy:
    - num_warps: Controls thread-level parallelism within a CTA.
      4 warps = 128 threads, 8 warps = 256 threads.
      Higher warp counts improve occupancy but may cause register pressure.
    - num_stages: Controls software pipelining depth for memory operations.
      Higher values (3-4) hide memory latency but require more shared memory.
      A100 benefits from 3-4 stages; older GPUs may prefer 2.
    - The autotuner profiles each configuration and caches the fastest one
      per (batch_size, head_dim, block_size, GPU arch) tuple.

Fused GQA Benefit:
    Standard kernel: K/V loaded (batch * num_q_heads) times
    Fused kernel:    K/V loaded (batch * num_kv_heads) times
    Reduction factor = num_q_heads / num_kv_heads (typically 4-8x)
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import triton
import triton.language as tl


def _get_autotune_configs() -> list[triton.Config]:
    """Generate autotuning configurations for tree_decode_kernel.

    We explore combinations of:
      - num_warps: [2, 4, 8] - thread-block size
      - num_stages: [2, 3, 4, 5] - pipelining depth for memory prefetch

    Note: BLOCK_SIZE is fixed by the allocator's block_size parameter and
    cannot be autotuned independently. HEAD_DIM is determined by the model.

    The optimal configuration depends on:
      1. GPU architecture (SM count, L2 cache size, memory bandwidth)
      2. Workload characteristics (batch size, sequence length)

    Returns:
        List of triton.Config objects for autotuning.
    """
    configs = []
    for num_warps in [2, 4, 8]:
        for num_stages in [2, 3, 4, 5]:
            configs.append(
                triton.Config(
                    kwargs={},
                    num_warps=num_warps,
                    num_stages=num_stages,
                )
            )
    return configs


@triton.autotune(
    configs=_get_autotune_configs(),
    key=["HEAD_DIM", "BLOCK_SIZE", "NUM_KV_HEADS", "NUM_Q_HEADS_PER_KV"],
)
@triton.jit
def tree_decode_kernel_fused_gqa(
    # Query tensor: [batch, num_q_heads, head_dim]
    Q,
    # Key cache: [num_blocks, block_size, num_kv_heads, head_dim]
    K_cache,
    # Value cache: [num_blocks, block_size, num_kv_heads, head_dim]
    V_cache,
    # Output tensor: [batch, num_q_heads, head_dim]
    Out,
    # Block table: [batch, max_num_blocks]
    block_table,
    # Sequence lengths: [batch]
    seq_lens,
    # Scaling factor: 1/sqrt(head_dim)
    scale: tl.constexpr,
    # Strides for Q
    stride_qb,
    stride_qh,
    stride_qd,
    # Strides for K cache
    stride_kb,
    stride_ks,
    stride_kh,
    stride_kd,
    # Strides for V cache
    stride_vb,
    stride_vs,
    stride_vh,
    stride_vd,
    # Strides for output
    stride_ob,
    stride_oh,
    stride_od,
    # Strides for block table
    stride_bt_b,
    stride_bt_s,
    # Configuration
    BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    NUM_Q_HEADS_PER_KV: tl.constexpr,
):
    """Triton kernel with fused GQA processing.

    Grid: (batch, num_kv_heads)  <-- Note: indexed by KV heads, not Q heads!

    Each program loads K/V once and computes attention for ALL Q heads
    that share this KV head. This amortizes memory traffic across the
    GQA group.

    For GQA with 32 Q heads and 8 KV heads:
      - Standard: 32 programs per batch, each loading full KV
      - Fused: 8 programs per batch, each loading KV once for 4 Q heads
      - Memory traffic reduction: 4x
    """
    batch_idx = tl.program_id(0)
    kv_head_idx = tl.program_id(1)

    # Get sequence length for this batch element
    seq_len = tl.load(seq_lens + batch_idx)
    num_valid_blocks = (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE

    # Compute which Q heads this program is responsible for
    # Q heads [kv_head_idx * NUM_Q_HEADS_PER_KV : (kv_head_idx + 1) * NUM_Q_HEADS_PER_KV]
    q_head_start = kv_head_idx * NUM_Q_HEADS_PER_KV

    # Load all Q vectors for this GQA group: [NUM_Q_HEADS_PER_KV, HEAD_DIM]
    q_offs_d = tl.arange(0, HEAD_DIM)
    q_offs_h = tl.arange(0, NUM_Q_HEADS_PER_KV)

    q_base = Q + batch_idx * stride_qb + q_head_start * stride_qh
    q_ptrs = q_base + q_offs_h[:, None] * stride_qh + q_offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs)  # [NUM_Q_HEADS_PER_KV, HEAD_DIM]

    # Initialize accumulators for online softmax - one per Q head
    # Shape: [NUM_Q_HEADS_PER_KV] for m/l, [NUM_Q_HEADS_PER_KV, HEAD_DIM] for acc
    m = tl.full([NUM_Q_HEADS_PER_KV], float("-inf"), dtype=tl.float32)
    l = tl.zeros([NUM_Q_HEADS_PER_KV], dtype=tl.float32)
    acc = tl.zeros([NUM_Q_HEADS_PER_KV, HEAD_DIM], dtype=tl.float32)

    token_offs = tl.arange(0, BLOCK_SIZE)

    # Iterate over KV blocks - LOAD ONCE, compute for all Q heads
    for block_idx in range(num_valid_blocks):
        bt_ptr = block_table + batch_idx * stride_bt_b + block_idx * stride_bt_s
        physical_block = tl.load(bt_ptr)

        if physical_block >= 0:
            block_start = block_idx * BLOCK_SIZE
            block_end = tl.minimum(block_start + BLOCK_SIZE, seq_len)
            num_valid_tokens = block_end - block_start
            valid_mask = token_offs < num_valid_tokens

            # Load K block ONCE: [BLOCK_SIZE, HEAD_DIM]
            k_base = K_cache + physical_block * stride_kb + kv_head_idx * stride_kh
            k_ptrs = k_base + token_offs[:, None] * stride_ks + q_offs_d[None, :] * stride_kd
            k = tl.load(k_ptrs, mask=valid_mask[:, None], other=0.0).to(tl.float32)

            # Compute QK^T for ALL Q heads at once: [NUM_Q_HEADS_PER_KV, BLOCK_SIZE]
            # q: [NUM_Q_HEADS_PER_KV, HEAD_DIM], k: [BLOCK_SIZE, HEAD_DIM]
            # qk[h, t] = sum_d(q[h, d] * k[t, d]) = (q @ k^T)
            qk = tl.dot(q.to(tl.float32), tl.trans(k)) * scale  # [NUM_Q_HEADS_PER_KV, BLOCK_SIZE]

            # Mask invalid positions
            qk = tl.where(valid_mask[None, :], qk, float("-inf"))

            # Online softmax update - vectorized over Q heads
            block_max = tl.max(qk, axis=1)  # [NUM_Q_HEADS_PER_KV]
            m_new = tl.maximum(m, block_max)

            # Rescale previous accumulators
            alpha = tl.exp(m - m_new)  # [NUM_Q_HEADS_PER_KV]
            acc = acc * alpha[:, None]
            l = l * alpha

            # Compute exp(qk - m_new)
            p = tl.exp(qk - m_new[:, None])  # [NUM_Q_HEADS_PER_KV, BLOCK_SIZE]

            # Load V block ONCE: [BLOCK_SIZE, HEAD_DIM]
            v_base = V_cache + physical_block * stride_vb + kv_head_idx * stride_vh
            v_ptrs = v_base + token_offs[:, None] * stride_vs + q_offs_d[None, :] * stride_vd
            v = tl.load(v_ptrs, mask=valid_mask[:, None], other=0.0).to(tl.float32)

            # Accumulate: acc[h] += sum_t(p[h, t] * v[t])
            # p: [NUM_Q_HEADS_PER_KV, BLOCK_SIZE], v: [BLOCK_SIZE, HEAD_DIM]
            acc = acc + tl.dot(p, v)  # [NUM_Q_HEADS_PER_KV, HEAD_DIM]

            # Update running sum
            l = l + tl.sum(p, axis=1)  # [NUM_Q_HEADS_PER_KV]
            m = m_new

    # Final normalization
    out = acc / l[:, None]
    out = tl.where(l[:, None] > 0, out, tl.zeros([NUM_Q_HEADS_PER_KV, HEAD_DIM], dtype=tl.float32))

    # Store outputs for all Q heads in this group
    out_base = Out + batch_idx * stride_ob + q_head_start * stride_oh
    out_ptrs = out_base + q_offs_h[:, None] * stride_oh + q_offs_d[None, :] * stride_od
    tl.store(out_ptrs, out.to(Out.dtype.element_ty))


# Keep the original kernel for fallback/comparison
@triton.autotune(
    configs=_get_autotune_configs(),
    key=["HEAD_DIM", "BLOCK_SIZE", "NUM_KV_HEADS", "NUM_Q_HEADS_PER_KV"],
)
@triton.jit
def tree_decode_kernel(
    # Query tensor: [batch, num_q_heads, head_dim]
    Q,
    # Key cache: [num_blocks, block_size, num_kv_heads, head_dim]
    K_cache,
    # Value cache: [num_blocks, block_size, num_kv_heads, head_dim]
    V_cache,
    # Output tensor: [batch, num_q_heads, head_dim]
    Out,
    # Block table: [batch, max_num_blocks]
    block_table,
    # Sequence lengths: [batch]
    seq_lens,
    # Scaling factor: 1/sqrt(head_dim)
    scale: tl.constexpr,
    # Strides for Q
    stride_qb,
    stride_qh,
    stride_qd,
    # Strides for K cache (after indexing block)
    stride_kb,
    stride_ks,
    stride_kh,
    stride_kd,
    # Strides for V cache (same layout as K)
    stride_vb,
    stride_vs,
    stride_vh,
    stride_vd,
    # Strides for output
    stride_ob,
    stride_oh,
    stride_od,
    # Strides for block table
    stride_bt_b,
    stride_bt_s,
    # Configuration
    BLOCK_SIZE: tl.constexpr,  # Tokens per KV block
    HEAD_DIM: tl.constexpr,  # Dimension per head
    NUM_KV_HEADS: tl.constexpr,  # Number of KV heads
    NUM_Q_HEADS_PER_KV: tl.constexpr,  # Q heads per KV head (GQA ratio)
):
    """Triton kernel for tree-aware decode attention.

    Grid: (batch, num_q_heads)

    Each program instance computes attention for one query head at one position.
    The query is the newly generated token (leaf node in the reasoning tree).
    The kernel iterates over the KV cache blocks according to the block table,
    which represents the path from root to the current leaf.

    Memory Layout Assumptions:
        - Q is contiguous in head_dim (innermost).
        - K/V cache uses [block, seq_in_block, head, dim] layout.
        - Block table uses -1 for invalid blocks (padding).

    Algorithm (Online Softmax / FlashAttention Decode):
        1. Load Q once: O(HEAD_DIM) from HBM.
        2. For each KV block in path:
           a. Load K block: O(BLOCK_SIZE * HEAD_DIM) from HBM.
           b. Compute QK^T: O(BLOCK_SIZE) dot products.
           c. Update running max and exp-sum for softmax.
           d. Load V block and accumulate weighted sum.
        3. Rescale output by final softmax denominator.
        4. Store O once: O(HEAD_DIM) to HBM.

    Why these tile sizes:
        - BLOCK_SIZE=16: Matches typical page size; 16 tokens * 128 dim * 2 bytes
          = 4KB per block, fitting well in L2 cache (40MB on A100).
        - HEAD_DIM up to 128: Full head loaded at once for dot product.
    """
    # Program IDs
    batch_idx = tl.program_id(0)
    q_head_idx = tl.program_id(1)

    # Compute which KV head this Q head reads from (GQA)
    kv_head_idx = q_head_idx // NUM_Q_HEADS_PER_KV

    # Get sequence length for this batch element
    seq_len = tl.load(seq_lens + batch_idx)

    # Number of valid blocks = ceil(seq_len / BLOCK_SIZE)
    num_valid_blocks = (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE

    # Load the query vector: [HEAD_DIM]
    # Using vectorized load for efficiency
    q_ptr = Q + batch_idx * stride_qb + q_head_idx * stride_qh
    q_offs = tl.arange(0, HEAD_DIM)
    q = tl.load(q_ptr + q_offs * stride_qd)

    # Initialize accumulators for online softmax
    # m: running maximum of QK scores (for numerical stability)
    # l: running sum of exp(QK - m) (softmax denominator)
    # acc: running weighted sum of V (will be divided by l at the end)
    m = tl.full([1], float("-inf"), dtype=tl.float32)
    l = tl.zeros([1], dtype=tl.float32)
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

    # Iterate over KV blocks according to block table (root -> leaf path)
    for block_idx in range(num_valid_blocks):
        # Load physical block index from block table
        bt_ptr = block_table + batch_idx * stride_bt_b + block_idx * stride_bt_s
        physical_block = tl.load(bt_ptr)

        # Only process valid blocks (physical_block >= 0)
        # Invalid blocks (padding with -1) are skipped via the condition.
        # Using if/else pattern since Triton doesn't support 'continue'.
        if physical_block >= 0:
            # Compute which tokens in this block are valid
            block_start = block_idx * BLOCK_SIZE
            block_end = tl.minimum(block_start + BLOCK_SIZE, seq_len)
            num_valid_tokens = block_end - block_start

            # Mask for valid tokens in this block
            token_offs = tl.arange(0, BLOCK_SIZE)
            valid_mask = token_offs < num_valid_tokens

            # Load K block: [BLOCK_SIZE, HEAD_DIM]
            # K_cache layout: [num_blocks, block_size, num_kv_heads, head_dim]
            k_base = (
                K_cache
                + physical_block * stride_kb
                + kv_head_idx * stride_kh
            )
            # Create 2D indexing for K
            k_ptrs = k_base + token_offs[:, None] * stride_ks + q_offs[None, :] * stride_kd
            k = tl.load(k_ptrs, mask=valid_mask[:, None], other=0.0)

            # Compute QK^T: [BLOCK_SIZE] attention scores
            # qk[i] = dot(q, k[i]) for each token i in block
            qk = tl.sum(q[None, :] * k, axis=1) * scale  # [BLOCK_SIZE]

            # Mask invalid positions with -inf
            qk = tl.where(valid_mask, qk, float("-inf"))

            # Online softmax update (FlashAttention algorithm)
            # m_new = max(m, max(qk))
            block_max = tl.max(qk)
            m_new = tl.maximum(m, block_max)

            # Rescale previous accumulator: acc = acc * exp(m - m_new)
            # This corrects for the updated maximum
            alpha = tl.exp(m - m_new)
            acc = acc * alpha
            l = l * alpha

            # Compute exp(qk - m_new) for this block
            p = tl.exp(qk - m_new)  # [BLOCK_SIZE]

            # Load V block: [BLOCK_SIZE, HEAD_DIM]
            v_base = (
                V_cache
                + physical_block * stride_vb
                + kv_head_idx * stride_vh
            )
            v_ptrs = v_base + token_offs[:, None] * stride_vs + q_offs[None, :] * stride_vd
            v = tl.load(v_ptrs, mask=valid_mask[:, None], other=0.0)

            # Accumulate weighted sum: acc += p @ V
            # p: [BLOCK_SIZE], V: [BLOCK_SIZE, HEAD_DIM]
            acc = acc + tl.sum(p[:, None] * v, axis=0)

            # Update running sum
            l = l + tl.sum(p)

            # Update running max
            m = m_new

    # Final normalization: out = acc / l
    # Handle edge case where seq_len = 0 (no valid tokens)
    out = tl.where(l > 0, acc / l, tl.zeros([HEAD_DIM], dtype=tl.float32))

    # Store output: [HEAD_DIM]
    out_ptr = Out + batch_idx * stride_ob + q_head_idx * stride_oh
    tl.store(out_ptr + q_offs * stride_od, out.to(Out.dtype.element_ty))


def tree_decode_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: Optional[float] = None,
    use_fused_gqa: bool = True,
) -> torch.Tensor:
    """Compute tree-aware decode attention using Triton kernel.

    This function wraps the Triton kernels for convenient use. It handles
    extracting strides, computing default scale, and launching the kernel.

    Args:
        q: Query tensor of shape [batch, num_q_heads, head_dim].
           Represents the current token being generated at each leaf node.
        k_cache: Key cache tensor of shape [num_blocks, block_size, num_kv_heads, head_dim].
                 Physical blocks may be shared between branches.
        v_cache: Value cache tensor, same shape as k_cache.
        block_table: Block table of shape [batch, max_num_blocks].
                     Each row is a path from root to leaf (physical block indices).
                     Use -1 for padding.
        seq_lens: Sequence lengths tensor of shape [batch].
                  Number of valid tokens in each sequence's path.
        scale: Attention scale factor. If None, uses 1/sqrt(head_dim).
        use_fused_gqa: If True, use the fused GQA kernel that loads K/V once
                       per KV head group. This reduces memory traffic by the
                       GQA ratio (e.g., 4x for 32 Q heads / 8 KV heads).
                       Default: True (recommended for performance).

    Returns:
        Output tensor of shape [batch, num_q_heads, head_dim].

    Raises:
        AssertionError: If tensor shapes are incompatible.
    """
    # Shape validation
    batch, num_q_heads, head_dim = q.shape
    num_blocks, block_size, num_kv_heads, cache_head_dim = k_cache.shape

    assert head_dim == cache_head_dim, (
        f"Q head_dim ({head_dim}) != cache head_dim ({cache_head_dim})"
    )
    assert v_cache.shape == k_cache.shape, (
        f"V cache shape {v_cache.shape} != K cache shape {k_cache.shape}"
    )
    assert block_table.shape[0] == batch, (
        f"Block table batch dim ({block_table.shape[0]}) != query batch ({batch})"
    )
    assert seq_lens.shape[0] == batch, (
        f"seq_lens batch dim ({seq_lens.shape[0]}) != query batch ({batch})"
    )
    assert num_q_heads % num_kv_heads == 0, (
        f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
    )

    # Default scale
    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)

    # GQA ratio
    num_q_heads_per_kv = num_q_heads // num_kv_heads

    # Allocate output
    out = torch.empty_like(q)

    if use_fused_gqa and num_q_heads_per_kv > 1:
        # Fused GQA kernel: Grid is (batch, num_kv_heads)
        # Each program handles all Q heads that share a KV head
        grid = (batch, num_kv_heads)

        tree_decode_kernel_fused_gqa[grid](
            q,
            k_cache,
            v_cache,
            out,
            block_table,
            seq_lens,
            scale,
            # Q strides
            q.stride(0),
            q.stride(1),
            q.stride(2),
            # K cache strides
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            k_cache.stride(3),
            # V cache strides
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            v_cache.stride(3),
            # Output strides
            out.stride(0),
            out.stride(1),
            out.stride(2),
            # Block table strides
            block_table.stride(0),
            block_table.stride(1),
            # Constants
            BLOCK_SIZE=block_size,
            HEAD_DIM=head_dim,
            NUM_KV_HEADS=num_kv_heads,
            NUM_Q_HEADS_PER_KV=num_q_heads_per_kv,
        )
    else:
        # Standard kernel: Grid is (batch, num_q_heads)
        grid = (batch, num_q_heads)

        tree_decode_kernel[grid](
            q,
            k_cache,
            v_cache,
            out,
            block_table,
            seq_lens,
            scale,
            # Q strides
            q.stride(0),
            q.stride(1),
            q.stride(2),
            # K cache strides
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            k_cache.stride(3),
            # V cache strides
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            v_cache.stride(3),
            # Output strides
            out.stride(0),
            out.stride(1),
            out.stride(2),
            # Block table strides
            block_table.stride(0),
            block_table.stride(1),
            # Constants
            BLOCK_SIZE=block_size,
            HEAD_DIM=head_dim,
            NUM_KV_HEADS=num_kv_heads,
            NUM_Q_HEADS_PER_KV=num_q_heads_per_kv,
        )

    return out
