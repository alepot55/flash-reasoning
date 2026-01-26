<h1 align="center">⚡ Flash-Reasoning</h1>

<p align="center">
  <strong>Tree-Aware KV-Cache Attention for Reasoning LLMs</strong>
</p>

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.10%2B-blue?logo=python&logoColor=white" alt="Python 3.10+"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch"></a>
  <a href="https://triton-lang.org/"><img src="https://img.shields.io/badge/Triton-3.0%2B-76B900?logo=nvidia&logoColor=white" alt="Triton"></a>
  <a href="https://github.com/alepot55/flash-reasoning/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License"></a>
</p>

---

## The Problem

Reasoning LLMs (DeepSeek-R1, o1, Tree-of-Thought) generate **decision trees** during inference. Standard engines treat sequences linearly → **O(n × b)** memory waste when `b` branches share a prefix.

```mermaid
flowchart LR
    subgraph Standard["❌ Standard (vLLM)"]
        direction TB
        B1["Branch 1: [Prefix | Suffix]"] --> M1["2112 tokens"]
        B2["Branch 2: [Prefix | Suffix]"] --> M2["2112 tokens"]
        B3["Branch 256: [Prefix | Suffix]"] --> M3["2112 tokens"]
    end
    
    subgraph Tree["✅ Flash-Reasoning"]
        direction TB
        P["Shared Prefix<br/>2048 tokens (1×)"] --> S1["Suffix 1<br/>64 tok"]
        P --> S2["Suffix 2<br/>64 tok"]
        P --> S3["Suffix 256<br/>64 tok"]
    end
    
    Standard -.->|"541K tokens"| X["❌"]
    Tree -.->|"18K tokens"| Y["✅ 29× less"]
```

---

## Results

**2.54× faster** | **96.6% less VRAM** | **L2 cache exploitation**

### Speedup

<p align="center">
  <img src="assets/speedup.png" alt="Speedup Chart" width="700">
</p>

### Memory Bandwidth

<p align="center">
  <img src="assets/bandwidth.png" alt="Bandwidth Chart" width="700">
</p>

> Effective bandwidth exceeds HBM limit (900 GB/s) because shared prefix blocks hit L2 cache (~5 TB/s).

### VRAM Reduction

<p align="center">
  <img src="assets/vram.png" alt="VRAM Chart" width="700">
</p>

### Benchmark Table

| Batch | Tree | Linear | Speedup | VRAM Reduction |
|------:|-----:|-------:|--------:|---------------:|
| 1 | 0.089 ms | 0.091 ms | 1.02× | 3% |
| 16 | 0.184 ms | 0.301 ms | 1.64× | 74% |
| 64 | 0.483 ms | 1.102 ms | 2.28× | 92% |
| 128 | 0.912 ms | 2.281 ms | 2.50× | 95% |
| **256** | **1.859 ms** | **4.729 ms** | **2.54×** | **96.6%** |

---

## Features

| Feature | Description |
|---------|-------------|
| **Physical Prefix Sharing** | Branches share KV blocks via reference counting |
| **Fused GQA Kernel** | K/V loaded once per KV-head group (4-8× traffic reduction) |
| **Online Softmax** | FlashAttention-style O(1) memory per query |
| **Triton Autotuning** | Automatic optimization for A100/H100/RTX |

---

## Installation

```bash
git clone https://github.com/alepot55/flash-reasoning.git
cd flash-reasoning
uv sync --all-extras
```

---

## Quick Start

```python
import torch
from flash_reasoning import PhysicalKVAllocator, tree_attention

# Initialize allocator
allocator = PhysicalKVAllocator(
    num_blocks=1024, block_size=16, num_kv_heads=8, head_dim=128, device="cuda"
)

# Allocate shared prefix
root = allocator.alloc_branch(num_tokens=2048)

# Fork into 256 branches (all share prefix)
branches = [
    allocator.alloc_branch(2112, parent_branch_id=root.branch_id, fork_position=2048)
    for _ in range(256)
]

# Compute attention
q = torch.randn(256, 32, 128, device="cuda", dtype=torch.float16)
output = tree_attention(q, allocator, [b.branch_id for b in branches])
```

---

## Architecture

```mermaid
graph TB
    subgraph API["Public API"]
        TA["tree_attention()"]
    end
    
    subgraph Ops["ops/attention.py"]
        W["PyTorch Wrapper"]
    end
    
    subgraph Kernels["kernels/tree_attention.py"]
        K1["tree_decode_kernel"]
        K2["tree_decode_kernel_fused_gqa"]
    end
    
    subgraph Core["core/memory.py"]
        A["PhysicalKVAllocator"]
        BT["Block Tables"]
        RC["Reference Counting"]
    end
    
    TA --> W --> K2
    W --> A
    A --> BT
    A --> RC
    K2 -.->|"Loads K/V"| BT
```

### Memory Layout

```mermaid
block-beta
    columns 4
    
    block:cache["KV Cache Tensor"]
        columns 4
        B["Block"] S["Seq"] H["Heads"] D["Dim"]
    end
    
    block:table["Block Table"]
        columns 2
        L["Logical"] P["Physical"]
    end
```

---

## Benchmarks

```bash
uv run python benchmarks/benchmark_throughput.py --batch-sizes 64 128 256
```

---

## Tests

```bash
uv run pytest tests/ -v
# 9 passed ✓
```

---

## Citation

```bibtex
@software{flash_reasoning_2025,
  title = {Flash-Reasoning: Tree-Aware KV-Cache Attention},
  author = {Potente, Alessandro},
  year = {2025},
  url = {https://github.com/alepot55/flash-reasoning}
}
```

---

## Related Work

- [FlashAttention](https://github.com/Dao-AILab/flash-attention) — IO-aware attention
- [vLLM](https://github.com/vllm-project/vllm) — PagedAttention
- [SGLang](https://github.com/sgl-project/sglang) — RadixAttention

---

<p align="center">
  <sub>MIT License • Built with Triton</sub>
</p>
