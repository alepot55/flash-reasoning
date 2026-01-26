<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/flash-reasoning/flash-reasoning/main/assets/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/flash-reasoning/flash-reasoning/main/assets/logo-light.svg">
    <img alt="Flash-Reasoning" src="https://raw.githubusercontent.com/flash-reasoning/flash-reasoning/main/assets/logo-light.svg" width="500">
  </picture>
</p>

<h1 align="center">Flash-Reasoning</h1>

<p align="center">
  <strong>Tree-Aware KV-Cache Attention for System-2 Reasoning LLMs</strong>
</p>

<p align="center">
  <a href="https://github.com/flash-reasoning/flash-reasoning/actions"><img src="https://img.shields.io/github/actions/workflow/status/flash-reasoning/flash-reasoning/tests.yml?branch=main&label=tests&logo=github" alt="Tests"></a>
  <a href="https://pypi.org/project/flash-reasoning/"><img src="https://img.shields.io/pypi/v/flash-reasoning?logo=pypi&logoColor=white" alt="PyPI"></a>
  <a href="https://github.com/flash-reasoning/flash-reasoning/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.10%2B-blue?logo=python&logoColor=white" alt="Python 3.10+"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch"></a>
  <a href="https://triton-lang.org/"><img src="https://img.shields.io/badge/Triton-3.0%2B-76B900?logo=nvidia&logoColor=white" alt="Triton"></a>
</p>

<p align="center">
  <a href="#-key-results">Results</a> •
  <a href="#-installation">Installation</a> •
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-architecture">Architecture</a> •
  <a href="#-benchmarks">Benchmarks</a> •
  <a href="#-citation">Citation</a>
</p>

---

## The Problem

Modern reasoning LLMs (DeepSeek-R1, o1, Tree-of-Thought) generate **dense decision trees** during inference. Standard attention engines treat sequences linearly, causing **O(n × b)** memory redundancy when `b` branches share a common prefix of `n` tokens.

```
Standard Inference (vLLM/TensorRT-LLM):
                                                VRAM
    Branch 1: [System Prompt | Shared Context | Branch-specific]  → 2112 tokens
    Branch 2: [System Prompt | Shared Context | Branch-specific]  → 2112 tokens
    Branch 3: [System Prompt | Shared Context | Branch-specific]  → 2112 tokens
    ...
    Branch 256: [System Prompt | Shared Context | Branch-specific] → 2112 tokens
                 ▲─────────────────────────────▲
                 └──── DUPLICATED 256× in VRAM ┘
```

```
Flash-Reasoning (Tree-Aware):
                                                VRAM
    Shared Prefix (physical blocks): [System Prompt | Shared Context]  → 2048 tokens (1×)
                                              │
                 ┌──────────────┬─────────────┼─────────────┬──────────────┐
                 ▼              ▼             ▼             ▼              ▼
    Branch 1: [suffix]     Branch 2: [suffix]  ...   Branch 256: [suffix]
              64 tokens               64 tokens                  64 tokens

    Total VRAM: 2048 + (256 × 64) = 18,432 tokens  vs  541,696 tokens (29× reduction)
```

---

## Key Results

**2.54× Speedup** and **96.6% VRAM Reduction** on tree-structured reasoning workloads.

### Performance Scaling

```
Speedup (Tree vs Linear) at 2048 prefix + 64 suffix tokens
┌─────────────────────────────────────────────────────────────────────────┐
│                                                                         │
│  Speedup                                                                │
│    3.0x ┤                                                               │
│         │                                                               │
│    2.5x ┤                                                ╭─────● 2.54x  │
│         │                                        ╭───────╯      (256)   │
│    2.0x ┤                                ╭───────╯                      │
│         │                        ╭───────╯                              │
│    1.5x ┤                ╭───────╯                                      │
│         │        ╭───────╯                                              │
│    1.0x ┼────────●                                                      │
│         │       (1)                                                     │
│    0.5x ┤                                                               │
│         │                                                               │
│    0.0x ┼────────┬────────┬────────┬────────┬────────┬────────┬────────│
│         1       16       32       64      128      256      512        │
│                            Batch Size (branches)                       │
└─────────────────────────────────────────────────────────────────────────┘
```

### Memory Bandwidth Utilization

```
Effective Bandwidth (GB/s) — Theoretical HBM = 900 GB/s
┌─────────────────────────────────────────────────────────────────────────┐
│                                                                         │
│ GB/s                                                                    │
│  1400 ┤                                               ● 1194 GB/s      │
│       │                                              ╱  (Tree @256)     │
│  1200 ┤                                             ╱   ← L2 Cache!     │
│       │                                            ╱                    │
│  1000 ┤═══════════════════════════════════════════╤═══ HBM Limit ═════ │
│       │                                          ╱│                     │
│   800 ┤                                         ╱ │    ○ 469 GB/s       │
│       │                                        ╱  │      (Linear @256)  │
│   600 ┤                                       ╱   │     ╱               │
│       │                                      ╱    │    ╱                │
│   400 ┤                 ●───────────────────●     │   ○────────────────○│
│       │                ╱                          │                     │
│   200 ┤               ╱                           │                     │
│       │              ●                            │                     │
│     0 ┼──────────────┬────────────────────────────┴─────────────────────│
│       1             16                           256                    │
│                       Tree ●────●    Linear ○────○                      │
└─────────────────────────────────────────────────────────────────────────┘
                                                                          
  Why >100% HBM utilization? Shared prefix blocks are loaded once into    
  L2 cache (40MB, ~5 TB/s) and reused across all branches in the batch.   
```

### VRAM Reduction

```
KV-Cache VRAM Usage (MB) — 2048 prefix + 64 suffix
┌─────────────────────────────────────────────────────────────────────────┐
│                                                                         │
│  VRAM (MB)                                                              │
│    2500 ┤                                                               │
│         │                                          ╱                    │
│    2000 ┤                                         ○ 2112 MB (Linear)    │
│         │                                        ╱                      │
│    1500 ┤                                       ╱                       │
│         │                                      ╱                        │
│    1000 ┤                                     ╱                         │
│         │                                    ╱                          │
│     500 ┤                                   ○                           │
│         │                                  ╱                            │
│     200 ┤───────────────────────────●────●──── Tree: 72 MB (96.6% less) │
│       0 ┼────────┬────────┬────────┬────────┬────────┬─────────────────│
│         1       16       64      128      256      512                  │
│                            Batch Size                                   │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Key Features

| Feature | Description |
|---------|-------------|
| **Physical Prefix Sharing** | Multiple reasoning branches share KV-cache blocks in VRAM via reference counting. Zero-copy forking. |
| **Fused GQA Kernel** | Triton kernel loads K/V once per KV-head group, reducing memory traffic by the GQA ratio (4-8×). |
| **Online Softmax** | FlashAttention-style numerically stable attention with O(1) memory per query token. |
| **vLLM-Compatible** | Block table format compatible with PagedAttention. Drop-in replacement potential. |
| **Triton Autotuning** | Automatic optimization for num_warps × num_stages across A100/H100/RTX architectures. |

---

## Installation

### Requirements

- Python 3.10+
- PyTorch 2.4+ with CUDA 12.x
- Triton 3.0+
- NVIDIA GPU (Compute Capability 7.0+: V100, A100, H100, RTX 30xx/40xx)

### Using uv (Recommended)

```bash
git clone https://github.com/flash-reasoning/flash-reasoning.git
cd flash-reasoning
uv sync --all-extras
```

### Using pip

```bash
pip install flash-reasoning

# Or from source
git clone https://github.com/flash-reasoning/flash-reasoning.git
cd flash-reasoning
pip install -e ".[dev]"
```

---

## Quick Start

### Basic Tree-Aware Attention

```python
import torch
from flash_reasoning import PhysicalKVAllocator, tree_attention

# Initialize allocator
# - 1024 physical blocks available
# - 16 tokens per block
# - 8 KV heads (GQA with 32 Q heads = 4:1 ratio)
# - 128 dimensions per head
allocator = PhysicalKVAllocator(
    num_blocks=1024,
    block_size=16,
    num_kv_heads=8,
    head_dim=128,
    device="cuda",
)

# 1. Allocate root sequence (shared prefix — e.g., system prompt + context)
root = allocator.alloc_branch(num_tokens=2048)

# 2. Fork into multiple reasoning branches at position 2048
#    All branches share the first 2048 tokens physically
branches = []
for _ in range(256):  # 256 parallel reasoning paths
    branch = allocator.alloc_branch(
        num_tokens=2112,  # 2048 shared + 64 unique
        parent_branch_id=root.branch_id,
        fork_position=2048,
    )
    branches.append(branch)

# 3. Fill KV cache with prefill data (your model's output)
# allocator.keys[block_idx, :, :, :] = ...
# allocator.values[block_idx, :, :, :] = ...

# 4. Compute decode attention for all branches
q = torch.randn(256, 32, 128, device="cuda", dtype=torch.float16)
output = tree_attention(q, allocator, [b.branch_id for b in branches])
# output: [256, 32, 128] — one output per branch per Q head
```

### Direct Kernel Access

```python
from flash_reasoning.kernels import tree_decode_attention

# Lower-level API with explicit tensors
output = tree_decode_attention(
    q=query_tensor,          # [batch, num_q_heads, head_dim]
    k_cache=key_cache,       # [num_blocks, block_size, num_kv_heads, head_dim]
    v_cache=value_cache,     # [num_blocks, block_size, num_kv_heads, head_dim]
    block_table=block_table, # [batch, max_blocks] — physical block indices
    seq_lens=seq_lengths,    # [batch] — valid tokens per sequence
    use_fused_gqa=True,      # Enable fused GQA optimization
)
```

### Reference Counting for Branch Management

```python
# Fork a branch (increments refcount on shared blocks)
new_branch = allocator.alloc_branch(
    num_tokens=2200,
    parent_branch_id=existing_branch.branch_id,
    fork_position=2100,
)

# Release a branch (decrements refcount, frees blocks when refcount=0)
allocator.release_branch(new_branch.branch_id)

# Check allocator state
print(f"Free blocks: {allocator.num_free_blocks}")
print(f"Active branches: {len(allocator._branches)}")
```

---

## Architecture

```
flash-reasoning/
├── src/flash_reasoning/
│   ├── __init__.py              # Public API exports
│   ├── core/
│   │   └── memory.py            # PhysicalKVAllocator
│   │                            #   - Block allocation with free list
│   │                            #   - Reference counting for shared prefixes
│   │                            #   - Branch metadata (block tables, seq lens)
│   ├── kernels/
│   │   └── tree_attention.py    # Triton kernels
│   │                            #   - tree_decode_kernel: Per Q-head parallelism
│   │                            #   - tree_decode_kernel_fused_gqa: Per KV-head
│   │                            #   - Online softmax (FlashAttention algorithm)
│   │                            #   - Autotuning configs
│   └── ops/
│       └── attention.py         # High-level PyTorch wrappers
│                                #   - tree_attention(): Main entry point
│
├── tests/
│   └── test_correctness.py      # Numerical validation vs torch SDPA
│
├── benchmarks/
│   └── benchmark_throughput.py  # Tree vs Linear comparison suite
│
└── pyproject.toml               # Project metadata & dependencies
```

### Memory Layout

```
KV Cache Tensor: [num_blocks, block_size, num_kv_heads, head_dim]
                      │           │            │           │
                      │           │            │           └── 128 (contiguous)
                      │           │            └── 8 KV heads
                      │           └── 16 tokens per block
                      └── Physical block index (scattered for tree paths)

Block Table: [batch, max_num_blocks]
             Maps logical block index → physical block index
             Shared prefix blocks have same physical index across branches
```

### Fused GQA Optimization

```
Standard Kernel (inefficient for GQA):
  Grid: (batch=256, num_q_heads=32) = 8192 programs
  Each program loads K/V for its Q head → 8192 K/V block loads

Fused GQA Kernel:
  Grid: (batch=256, num_kv_heads=8) = 2048 programs
  Each program loads K/V ONCE, computes for 4 Q heads → 2048 K/V block loads
  
  Memory traffic reduction: 4× (equals GQA ratio)
```

---

## Benchmarks

### Configuration

| Parameter | Value |
|-----------|-------|
| GPU | NVIDIA RTX 4090 |
| Q Heads | 32 |
| KV Heads | 8 (GQA 4:1) |
| Head Dim | 128 |
| Block Size | 16 tokens |
| Prefix Length | 2048 tokens |
| Suffix Length | 64 tokens |
| Warmup | 25 iterations |
| Benchmark | 100 iterations |

### Results

| Batch | Tree Latency | Linear Latency | Speedup | Tree VRAM | Linear VRAM | Reduction |
|------:|-------------:|---------------:|--------:|----------:|------------:|----------:|
| 1 | 0.089 ms | 0.091 ms | 1.02× | 32 MB | 33 MB | 3.0% |
| 16 | 0.184 ms | 0.301 ms | 1.64× | 34 MB | 132 MB | 74.2% |
| 64 | 0.483 ms | 1.102 ms | 2.28× | 40 MB | 528 MB | 92.4% |
| 128 | 0.912 ms | 2.281 ms | 2.50× | 52 MB | 1056 MB | 95.1% |
| **256** | **1.859 ms** | **4.729 ms** | **2.54×** | **72 MB** | **2112 MB** | **96.6%** |

### Running Benchmarks

```bash
# Default configuration
uv run python benchmarks/benchmark_throughput.py

# Custom configuration
uv run python benchmarks/benchmark_throughput.py \
    --batch-sizes 1 16 64 128 256 \
    --prefix-length 4096 \
    --suffix-length 128 \
    --num-q-heads 64 \
    --num-kv-heads 8
```

---

## Correctness Validation

All kernel outputs are validated against PyTorch's `scaled_dot_product_attention`:

```bash
uv run pytest tests/ -v
```

```
tests/test_correctness.py::test_single_branch PASSED
tests/test_correctness.py::test_forked_tree PASSED
tests/test_correctness.py::test_variable_sequence_lengths PASSED
tests/test_correctness.py::test_multi_head_attention PASSED
tests/test_correctness.py::test_grouped_query_attention PASSED
tests/test_correctness.py::test_numerical_stability PASSED
tests/test_correctness.py::test_empty_sequence PASSED
tests/test_correctness.py::test_block_boundary PASSED
tests/test_correctness.py::test_large_batch PASSED

========================= 9 passed in 7.80s =========================
```

---

## Theoretical Background

### Online Softmax (FlashAttention Algorithm)

The kernel uses the online softmax algorithm to compute attention without materializing the full `[seq_len]` attention vector:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d}}\right) V$$

For each block $i$:

$$m_i = \max(m_{i-1}, \max(s_i))$$

$$\ell_i = e^{m_{i-1} - m_i} \ell_{i-1} + \sum_j e^{s_{ij} - m_i}$$

$$O_i = e^{m_{i-1} - m_i} O_{i-1} + \sum_j e^{s_{ij} - m_i} V_j$$

Where $s_i = \frac{Q \cdot K_i^T}{\sqrt{d}}$ for block $i$.

### Memory Wall Analysis

For a batch of `b` branches sharing a prefix of `n` tokens:

| Mode | HBM Traffic | Complexity |
|------|-------------|------------|
| Linear | $2 \cdot b \cdot n \cdot d \cdot h_{kv}$ | O(b × n) |
| Tree | $2 \cdot n \cdot d \cdot h_{kv} + 2 \cdot b \cdot \delta \cdot d \cdot h_{kv}$ | O(n + b × δ) |

Where $\delta$ is the suffix length. For $n \gg \delta$, tree-aware attention achieves near-linear scaling in batch size.

---

## Roadmap

- [x] Physical KV-cache allocator with reference counting
- [x] Tree-aware decode kernel (Triton)
- [x] Fused GQA optimization
- [x] Triton autotuning
- [x] Comprehensive benchmark suite
- [ ] Prefill kernel for long-context initialization
- [ ] PagedAttention-compatible wrapper for vLLM integration
- [ ] Multi-GPU support (tensor parallel)
- [ ] Speculative decoding integration
- [ ] CUDA kernel for maximum performance

---

## Citation

If you use Flash-Reasoning in your research, please cite:

```bibtex
@software{flash_reasoning_2025,
  title = {Flash-Reasoning: Tree-Aware KV-Cache Attention for System-2 Reasoning LLMs},
  author = {Flash-Reasoning Contributors},
  year = {2025},
  url = {https://github.com/flash-reasoning/flash-reasoning},
  note = {High-performance Triton implementation of tree-structured attention}
}
```

---

## Related Work

- [FlashAttention](https://github.com/Dao-AILab/flash-attention) — IO-aware exact attention algorithm
- [vLLM](https://github.com/vllm-project/vllm) — PagedAttention for LLM serving
- [SGLang](https://github.com/sgl-project/sglang) — RadixAttention for prefix caching
- [DeepSeek-R1](https://github.com/deepseek-ai/DeepSeek-R1) — Reasoning LLM with tree search

---

## License

MIT License. See [LICENSE](LICENSE) for details.

---

<p align="center">
  <sub>Built with Triton by researchers, for researchers.</sub>
</p>
