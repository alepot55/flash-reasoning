#!/usr/bin/env python3
"""Flash-Reasoning Throughput Benchmark Suite.

This benchmark demonstrates the "Memory Wall" breakthrough of tree-aware attention.
We compare two scenarios:

1. **Baseline (Linear/No Sharing)**: Standard vLLM-style decoding where each branch
   in a reasoning tree has its own copy of the KV cache. This simulates O(n*b)
   memory traffic where n = sequence length and b = batch size (branches).

2. **Flash-Reasoning (Tree/Shared Prefix)**: Tree-aware decoding where all branches
   share the common prefix blocks physically. Memory traffic is O(n + b*delta)
   where delta is the branch-specific suffix length.

Key Metrics:
    - **Latency (ms)**: Raw kernel execution time.
    - **Effective Memory Bandwidth (GB/s)**: Logical bytes accessed / time.
      For tree-aware attention, this can EXCEED the physical HBM bandwidth
      because shared blocks are loaded once into L2 cache and reused.
    - **Speedup**: Tree latency / Linear latency ratio.

GPU Memory Hierarchy (A100 Reference):
    - HBM2e: ~2 TB/s bandwidth, 40-80 GB capacity
    - L2 Cache: ~40 MB, ~5 TB/s bandwidth
    - L1/Shared Memory: ~164 KB per SM, ~19 TB/s aggregate

When tree-aware attention hits the L2 cache for shared prefixes, effective
bandwidth can approach L2 speeds rather than HBM speeds.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Optional

import torch
import triton

from flash_reasoning.core.memory import PhysicalKVAllocator
from flash_reasoning.kernels.tree_attention import tree_decode_attention


@dataclass
class BenchmarkConfig:
    """Configuration for benchmark runs."""

    # Model dimensions (Llama-70B-like for realistic workloads)
    num_q_heads: int = 64
    num_kv_heads: int = 8  # 8x GQA
    head_dim: int = 128
    block_size: int = 16

    # Sequence configuration
    prefix_length: int = 2048  # Shared prefix (common reasoning context)
    suffix_length: int = 64  # Branch-specific tokens

    # Benchmark parameters
    warmup_runs: int = 25
    benchmark_runs: int = 100

    # GPU info (will be populated)
    device_name: str = ""
    hbm_bandwidth_gb_s: float = 0.0

    def __post_init__(self) -> None:
        """Detect GPU and set bandwidth."""
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            self.device_name = props.name
            # Estimate HBM bandwidth from device name
            # These are theoretical peak bandwidths
            if "A100" in self.device_name:
                self.hbm_bandwidth_gb_s = 2039.0  # A100 80GB
            elif "H100" in self.device_name:
                self.hbm_bandwidth_gb_s = 3350.0  # H100 SXM
            elif "4090" in self.device_name:
                self.hbm_bandwidth_gb_s = 1008.0  # RTX 4090
            elif "3090" in self.device_name:
                self.hbm_bandwidth_gb_s = 936.0  # RTX 3090
            else:
                # Conservative estimate
                self.hbm_bandwidth_gb_s = 900.0


@dataclass
class BenchmarkResult:
    """Results from a single benchmark run."""

    mode: str  # "tree" or "linear"
    batch_size: int
    prefix_length: int
    suffix_length: int
    total_seq_len: int

    # Timing
    latency_ms: float

    # Memory metrics
    logical_bytes_read: int
    logical_bytes_written: int
    effective_bandwidth_gb_s: float

    # Physical metrics (for tree mode)
    physical_bytes_read: int
    cache_hit_ratio: float  # Estimated L2 hit ratio


def calculate_memory_bytes(
    batch_size: int,
    seq_len: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: torch.dtype = torch.float16,
) -> tuple[int, int]:
    """Calculate logical memory bytes for attention.

    Args:
        batch_size: Number of sequences (branches).
        seq_len: Sequence length per branch.
        num_q_heads: Number of query heads.
        num_kv_heads: Number of KV heads.
        head_dim: Dimension per head.
        dtype: Data type.

    Returns:
        Tuple of (bytes_read, bytes_written).
    """
    elem_size = torch.finfo(dtype).bits // 8

    # Reads per batch element:
    # - Q: [num_q_heads, head_dim]
    # - K: [seq_len, num_kv_heads, head_dim] (expanded via GQA)
    # - V: [seq_len, num_kv_heads, head_dim]
    q_bytes = batch_size * num_q_heads * head_dim * elem_size
    kv_bytes = batch_size * seq_len * num_kv_heads * head_dim * elem_size * 2  # K + V

    # Writes:
    # - Output: [batch_size, num_q_heads, head_dim]
    out_bytes = batch_size * num_q_heads * head_dim * elem_size

    return q_bytes + kv_bytes, out_bytes


def benchmark_tree_attention(
    config: BenchmarkConfig,
    batch_sizes: list[int],
    dtype: torch.dtype = torch.float16,
) -> list[BenchmarkResult]:
    """Benchmark tree-aware attention with shared prefixes.

    All branches share the first `prefix_length` tokens.
    Each branch has `suffix_length` unique tokens.
    """
    device = torch.device("cuda")
    results: list[BenchmarkResult] = []

    total_seq_len = config.prefix_length + config.suffix_length
    num_blocks_per_seq = (total_seq_len + config.block_size - 1) // config.block_size
    num_prefix_blocks = (config.prefix_length + config.block_size - 1) // config.block_size

    for batch_size in batch_sizes:
        # Calculate total blocks needed:
        # - prefix_blocks: shared by all branches (allocated once)
        # - suffix_blocks: unique per branch
        num_suffix_blocks = num_blocks_per_seq - num_prefix_blocks
        total_blocks_needed = num_prefix_blocks + batch_size * num_suffix_blocks

        # Allocator with enough blocks
        allocator = PhysicalKVAllocator(
            num_blocks=total_blocks_needed + 16,  # Extra headroom
            block_size=config.block_size,
            num_kv_heads=config.num_kv_heads,
            head_dim=config.head_dim,
            dtype=dtype,
            device=device,
        )

        # Allocate root (shared prefix)
        root = allocator.alloc_branch(config.prefix_length)

        # Fork into branches, all sharing the prefix
        branch_ids: list[int] = []
        for _ in range(batch_size):
            branch = allocator.alloc_branch(
                total_seq_len,
                parent_branch_id=root.branch_id,
                fork_position=config.prefix_length,
            )
            branch_ids.append(branch.branch_id)

        # Prepare tensors
        q = torch.randn(
            batch_size, config.num_q_heads, config.head_dim,
            dtype=dtype, device=device
        )
        block_table = allocator.get_block_table(branch_ids)
        seq_lens = torch.full(
            (batch_size,), total_seq_len, dtype=torch.int32, device=device
        )

        # Warm up and benchmark
        def run_kernel():
            return tree_decode_attention(
                q=q,
                k_cache=allocator.keys,
                v_cache=allocator.values,
                block_table=block_table,
                seq_lens=seq_lens,
            )

        # Use Triton's benchmarking utility (returns ms)
        latency_ms = triton.testing.do_bench(
            run_kernel,
            warmup=config.warmup_runs,
            rep=config.benchmark_runs,
        )

        # Calculate metrics
        logical_read, logical_write = calculate_memory_bytes(
            batch_size, total_seq_len,
            config.num_q_heads, config.num_kv_heads, config.head_dim, dtype
        )

        # Physical reads for tree mode:
        # - Prefix KV: loaded once (shared), hit L2 for subsequent branches
        # - Suffix KV: loaded per branch
        elem_size = torch.finfo(dtype).bits // 8
        prefix_kv_bytes = (
            config.prefix_length * config.num_kv_heads * config.head_dim * elem_size * 2
        )
        suffix_kv_bytes = (
            config.suffix_length * config.num_kv_heads * config.head_dim * elem_size * 2
        )
        q_bytes = batch_size * config.num_q_heads * config.head_dim * elem_size

        # Physical HBM reads: prefix once + suffix per branch + Q per branch
        physical_read = prefix_kv_bytes + batch_size * suffix_kv_bytes + q_bytes

        # Effective bandwidth = logical bytes / time
        total_logical_bytes = logical_read + logical_write
        effective_bw = (total_logical_bytes / 1e9) / (latency_ms / 1000)

        # Cache hit ratio: what fraction of logical reads were served from L2
        cache_hit_ratio = 1.0 - (physical_read / logical_read) if logical_read > 0 else 0.0

        results.append(BenchmarkResult(
            mode="tree",
            batch_size=batch_size,
            prefix_length=config.prefix_length,
            suffix_length=config.suffix_length,
            total_seq_len=total_seq_len,
            latency_ms=latency_ms,
            logical_bytes_read=logical_read,
            logical_bytes_written=logical_write,
            effective_bandwidth_gb_s=effective_bw,
            physical_bytes_read=physical_read,
            cache_hit_ratio=cache_hit_ratio,
        ))

        # Cleanup
        del allocator, q, block_table, seq_lens
        torch.cuda.empty_cache()

    return results


def benchmark_linear_attention(
    config: BenchmarkConfig,
    batch_sizes: list[int],
    dtype: torch.dtype = torch.float16,
) -> list[BenchmarkResult]:
    """Benchmark linear (no sharing) attention.

    Each branch has its own independent copy of the full sequence.
    This simulates standard vLLM-style decoding without tree awareness.
    """
    device = torch.device("cuda")
    results: list[BenchmarkResult] = []

    total_seq_len = config.prefix_length + config.suffix_length
    num_blocks_per_seq = (total_seq_len + config.block_size - 1) // config.block_size

    for batch_size in batch_sizes:
        # Each branch gets its own blocks (no sharing)
        total_blocks_needed = batch_size * num_blocks_per_seq

        allocator = PhysicalKVAllocator(
            num_blocks=total_blocks_needed + 16,
            block_size=config.block_size,
            num_kv_heads=config.num_kv_heads,
            head_dim=config.head_dim,
            dtype=dtype,
            device=device,
        )

        # Allocate independent branches (no parent = no sharing)
        branch_ids: list[int] = []
        for _ in range(batch_size):
            branch = allocator.alloc_branch(total_seq_len)
            branch_ids.append(branch.branch_id)

        # Prepare tensors
        q = torch.randn(
            batch_size, config.num_q_heads, config.head_dim,
            dtype=dtype, device=device
        )
        block_table = allocator.get_block_table(branch_ids)
        seq_lens = torch.full(
            (batch_size,), total_seq_len, dtype=torch.int32, device=device
        )

        def run_kernel():
            return tree_decode_attention(
                q=q,
                k_cache=allocator.keys,
                v_cache=allocator.values,
                block_table=block_table,
                seq_lens=seq_lens,
            )

        latency_ms = triton.testing.do_bench(
            run_kernel,
            warmup=config.warmup_runs,
            rep=config.benchmark_runs,
        )

        # Calculate metrics
        logical_read, logical_write = calculate_memory_bytes(
            batch_size, total_seq_len,
            config.num_q_heads, config.num_kv_heads, config.head_dim, dtype
        )

        # For linear mode, physical = logical (no sharing)
        physical_read = logical_read

        total_logical_bytes = logical_read + logical_write
        effective_bw = (total_logical_bytes / 1e9) / (latency_ms / 1000)

        results.append(BenchmarkResult(
            mode="linear",
            batch_size=batch_size,
            prefix_length=config.prefix_length,
            suffix_length=config.suffix_length,
            total_seq_len=total_seq_len,
            latency_ms=latency_ms,
            logical_bytes_read=logical_read,
            logical_bytes_written=logical_write,
            effective_bandwidth_gb_s=effective_bw,
            physical_bytes_read=physical_read,
            cache_hit_ratio=0.0,  # No cache benefit
        ))

        del allocator, q, block_table, seq_lens
        torch.cuda.empty_cache()

    return results


def print_results(
    config: BenchmarkConfig,
    tree_results: list[BenchmarkResult],
    linear_results: list[BenchmarkResult],
) -> None:
    """Print formatted benchmark results."""
    print("\n" + "=" * 100)
    print("FLASH-REASONING BENCHMARK: Tree-Aware vs Linear KV-Cache Attention")
    print("=" * 100)
    print(f"\nGPU: {config.device_name}")
    print(f"HBM Bandwidth (theoretical): {config.hbm_bandwidth_gb_s:.0f} GB/s")
    print(f"\nModel Config: {config.num_q_heads} Q-heads, {config.num_kv_heads} KV-heads, "
          f"{config.head_dim} head_dim, {config.block_size} block_size")
    print(f"Sequence: {config.prefix_length} prefix (shared) + {config.suffix_length} suffix = "
          f"{config.prefix_length + config.suffix_length} total tokens")

    # Calculate VRAM savings
    elem_size = 2  # float16
    prefix_blocks = (config.prefix_length + config.block_size - 1) // config.block_size
    suffix_blocks = (config.suffix_length + config.block_size - 1) // config.block_size
    total_blocks_per_seq = prefix_blocks + suffix_blocks
    bytes_per_block = config.block_size * config.num_kv_heads * config.head_dim * elem_size * 2  # K+V

    print("\n" + "-" * 100)
    print("VRAM USAGE COMPARISON (KV-Cache Only):")
    print("-" * 100)
    print(f"{'Batch':>6} | {'Linear VRAM':>14} | {'Tree VRAM':>14} | {'Savings':>10} | {'Reduction':>10}")
    print("-" * 100)

    for tree_r in tree_results:
        batch = tree_r.batch_size
        linear_blocks = batch * total_blocks_per_seq
        tree_blocks = prefix_blocks + batch * suffix_blocks  # Shared prefix

        linear_vram_mb = (linear_blocks * bytes_per_block) / (1024 * 1024)
        tree_vram_mb = (tree_blocks * bytes_per_block) / (1024 * 1024)
        savings_mb = linear_vram_mb - tree_vram_mb
        reduction_pct = (savings_mb / linear_vram_mb * 100) if linear_vram_mb > 0 else 0

        print(f"{batch:>6} | {linear_vram_mb:>11.1f} MB | {tree_vram_mb:>11.1f} MB | "
              f"{savings_mb:>7.1f} MB | {reduction_pct:>8.1f}%")

    print("-" * 100)

    print("\n" + "-" * 100)
    print("THROUGHPUT COMPARISON:")
    print("-" * 100)
    print(f"{'Batch':>6} | {'Mode':>8} | {'Latency':>10} | {'Eff. BW':>12} | "
          f"{'vs HBM':>8} | {'Speedup':>8} | {'L2 Hit':>8}")
    print(f"{'Size':>6} | {'':>8} | {'(ms)':>10} | {'(GB/s)':>12} | "
          f"{'Ratio':>8} | {'':>8} | {'Ratio':>8}")
    print("-" * 100)

    for tree_r, linear_r in zip(tree_results, linear_results):
        # Tree results
        speedup = linear_r.latency_ms / tree_r.latency_ms if tree_r.latency_ms > 0 else 0
        bw_ratio = tree_r.effective_bandwidth_gb_s / config.hbm_bandwidth_gb_s

        print(f"{tree_r.batch_size:>6} | {'TREE':>8} | {tree_r.latency_ms:>10.3f} | "
              f"{tree_r.effective_bandwidth_gb_s:>12.1f} | "
              f"{bw_ratio:>7.2f}x | {speedup:>7.2f}x | "
              f"{tree_r.cache_hit_ratio:>7.1%}")

        # Linear results
        bw_ratio_linear = linear_r.effective_bandwidth_gb_s / config.hbm_bandwidth_gb_s
        print(f"{linear_r.batch_size:>6} | {'LINEAR':>8} | {linear_r.latency_ms:>10.3f} | "
              f"{linear_r.effective_bandwidth_gb_s:>12.1f} | "
              f"{bw_ratio_linear:>7.2f}x | {'1.00x':>8} | "
              f"{linear_r.cache_hit_ratio:>7.1%}")
        print("-" * 100)

    print("\n" + "=" * 100)
    print("INTERPRETATION GUIDE:")
    print("=" * 100)
    print("""
- **Effective Bandwidth > HBM Bandwidth**: This indicates that the kernel is
  benefiting from L2 cache hits on shared prefix blocks. The "extra" bandwidth
  comes from the L2 cache (typically 5x faster than HBM).

- **Speedup**: Tree vs Linear latency ratio. Higher is better.
  With high batch sizes and large shared prefixes, expect 2-5x speedups.

- **L2 Hit Ratio**: Estimated fraction of logical KV reads served from cache.
  Higher ratios indicate better prefix sharing efficiency.

- **Why Tree Mode Wins**: In reasoning trees (ToT, MCTS, Beam Search), all
  branches share a common prompt/context. Linear mode re-reads this O(batch)
  times from HBM. Tree mode reads it once into L2 and serves all branches.

- **When Linear Mode is Competitive**: Single branch (batch=1), or when
  branches have minimal shared prefix (high suffix/prefix ratio).
""")


def main() -> None:
    """Run the benchmark suite."""
    parser = argparse.ArgumentParser(
        description="Flash-Reasoning Throughput Benchmark"
    )
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[1, 16, 64, 128, 256],
        help="Batch sizes (number of branches) to benchmark",
    )
    parser.add_argument(
        "--prefix-length",
        type=int,
        default=2048,
        help="Shared prefix length in tokens",
    )
    parser.add_argument(
        "--suffix-length",
        type=int,
        default=64,
        help="Branch-specific suffix length in tokens",
    )
    parser.add_argument(
        "--head-dim",
        type=int,
        default=128,
        help="Attention head dimension",
    )
    parser.add_argument(
        "--num-q-heads",
        type=int,
        default=32,
        help="Number of query heads",
    )
    parser.add_argument(
        "--num-kv-heads",
        type=int,
        default=8,
        help="Number of KV heads (GQA)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=25,
        help="Warmup iterations",
    )
    parser.add_argument(
        "--reps",
        type=int,
        default=100,
        help="Benchmark repetitions",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: CUDA not available. Benchmarks require a GPU.")
        return

    config = BenchmarkConfig(
        num_q_heads=args.num_q_heads,
        num_kv_heads=args.num_kv_heads,
        head_dim=args.head_dim,
        prefix_length=args.prefix_length,
        suffix_length=args.suffix_length,
        warmup_runs=args.warmup,
        benchmark_runs=args.reps,
    )

    print(f"\nRunning benchmarks on {config.device_name}...")
    print(f"Batch sizes: {args.batch_sizes}")

    # Run benchmarks
    tree_results = benchmark_tree_attention(config, args.batch_sizes)
    linear_results = benchmark_linear_attention(config, args.batch_sizes)

    # Print results
    print_results(config, tree_results, linear_results)


if __name__ == "__main__":
    main()
