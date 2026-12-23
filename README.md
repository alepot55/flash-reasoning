# flash-reasoning

flash-reasoning computes attention, the step in which a language model looks back at the text so far, for many continuations of one prompt. Every continuation, or branch, reads the same copy of the prompt. The GPU code is in [Triton](https://triton-lang.org/), a language inside Python.

<p><picture>
  <source media="(min-width: 1100px) and (prefers-color-scheme: dark)" srcset=".github/readme/memory-wide-dark.svg">
  <source media="(prefers-color-scheme: dark)" srcset=".github/readme/memory-narrow-dark.svg">
  <source media="(min-width: 1100px)" srcset=".github/readme/memory-wide-light.svg">
  <img src=".github/readme/memory-narrow-light.svg" width="100%" alt="The cache of 256 branches drawn to scale, one row for each branch: 2,048 tokens of prompt and 64 of its own. The 255 copies of the prompt that sharing saves cover almost all of it. A copy each takes 2,112 MB, one shared copy 72 MB.">
</picture></p>

What one layer of a model keeps in memory for 256 branches, to scale: a key and a value for each token, the numbers that attention reads. Green is what sharing the prompt saves, 2,040 MB of 2,112. The sizes are calculated.

## Try it without a GPU

```bash
git clone https://github.com/alepot55/flash-reasoning
cd flash-reasoning
uv sync --all-extras
```

It needs Linux, the only system Triton has packages for, with [uv](https://docs.astral.sh/uv/) and Python 3.10 or later. It takes more than 5 GB of disk, because PyTorch comes with CUDA. Save this as `share.py`:

```python
from flash_reasoning import PhysicalKVAllocator

cache = PhysicalKVAllocator(
    num_blocks=1152, block_size=16,
    num_kv_heads=8, head_dim=128, device="cpu",
)
prompt = cache.alloc_branch(2048)
for _ in range(256):
    cache.alloc_branch(2112, prompt.branch_id, fork_position=2048)

print(cache.memory_stats()["used_bytes"] / 2**20, "MB")
```

`uv run python share.py` prints `72.0 MB`.

## Attention, on an NVIDIA GPU

Random numbers stand in for the model here. The function that runs on the GPU, the kernel, needs Triton 3.5 or later.

```python
import torch
from flash_reasoning import PhysicalKVAllocator, tree_attention


def random(*shape):
    return torch.randn(*shape, dtype=torch.float16, device="cuda")


cache = PhysicalKVAllocator(
    num_blocks=1152, block_size=16,
    num_kv_heads=8, head_dim=128, device="cuda",
)

# the prompt, written once
prompt = cache.alloc_branch(2048)
cache.write_kv(prompt.branch_id, torch.arange(2048),
               keys=random(2048, 8, 128), values=random(2048, 8, 128))

# 256 branches, each with 64 tokens of its own
branches = []
for _ in range(256):
    branch = cache.alloc_branch(2112, prompt.branch_id, fork_position=2048)
    cache.write_kv(branch.branch_id, torch.arange(2048, 2112),
                   keys=random(64, 8, 128), values=random(64, 8, 128))
    branches.append(branch.branch_id)

# one new token for each branch, 32 query heads
out = tree_attention(random(256, 32, 128), cache, branches)
print(out.shape)  # torch.Size([256, 32, 128])
```

## How it works

- **A branch is a list of blocks** of 16 tokens. A fork starts its list with the blocks of its parent, and gets new ones for its own tokens.
- **Each block counts the branches that use it.** `release_branch` takes one off, and at zero the block is free again.
- **The kernel follows the list of each branch.** Attention compares the query of the new token with every key, in several heads side by side. In the example 32 query heads share 8 heads of keys and values ([GQA](https://arxiv.org/abs/2305.13245)), so each block is loaded once for four of them.
- **The softmax is updated block by block**, as in [FlashAttention](https://arxiv.org/abs/2205.14135). It turns the comparisons into weights for the values.

## 2.54 times as fast at 256 branches, level at 1

<p><picture>
  <source media="(min-width: 1100px) and (prefers-color-scheme: dark)" srcset=".github/readme/time-wide-dark.svg">
  <source media="(prefers-color-scheme: dark)" srcset=".github/readme/time-narrow-dark.svg">
  <source media="(min-width: 1100px)" srcset=".github/readme/time-wide-light.svg">
  <img src=".github/readme/time-narrow-light.svg" width="100%" alt="Milliseconds for one attention step, with a copy for each branch and with one shared copy. 1 branch: 0.091 and 0.089, 1.02 times. 16 branches: 0.301 and 0.184, 1.64 times. 64: 1.102 and 0.483, 2.28 times. 128: 2.281 and 0.912, 2.50 times. 256: 4.729 and 1.859, 2.54 times.">
</picture></p>

One step is one new token for each branch, in one layer. Both bars are the same kernel over the same number of tokens. For the green one the prompt is in a single place, for the other each branch has its own. The likely reason for the gap is the L2 cache of the GPU, since one prompt is 8 MB and 256 are 2,048. Cache hits were not measured. The ratios depend on the GPU. To time it on yours:

```bash
uv run python benchmarks/benchmark_throughput.py
```

## Limits

- **The GPU of these times was not recorded, and there is no log.** They are written in [generate_charts.py](scripts/generate_charts.py). A comment there says RTX 4090, but the 900 GB/s next to it is what the benchmark assumes for a GPU it does not know.
- **The times below 256 branches are less certain.** The bandwidths in the same file agree with them only at 256. Its memory sizes for the shared copy are also wrong below that, and are not used here.
- **It was not compared with the engines that serve models.** [vLLM](https://arxiv.org/abs/2309.06180) and [SGLang](https://arxiv.org/abs/2312.07104) share prompts too.
- **It is one attention step**, with no model and no server around it. Your code says where each branch leaves its parent: equal prompts are not found for you.
- **Fork at a multiple of `block_size`.** A fork inside a block shares that block, and the branches write over each other.
- **Pass `seq_lens` if a length is not a multiple of `block_size`.** Without it the empty end of the last block counts as tokens, and the result is wrong.
- **`write_kv` copies one token at a time**, in a Python loop.

## Reference

<details>
<summary>The cache and the attention call</summary>
<br>

`PhysicalKVAllocator(num_blocks, block_size, num_kv_heads, head_dim, dtype=torch.float16, device="cuda")` reserves all its memory at once. `block_size` and `head_dim` are powers of two.

- `alloc_branch` takes `num_tokens`, the shared ones included, and for a fork `parent_branch_id` and `fork_position`. It returns a path with `branch_id`, `block_indices` and `seq_len`.
- `extend_branch` takes `branch_id` and `additional_tokens`. It adds the room after the last block, even if that block is not full.
- `release_branch` drops a branch, and frees the blocks that no other uses.
- `write_kv` takes `branch_id`, `token_positions`, and `keys` and `values` of shape `[tokens, num_kv_heads, head_dim]`. A write to the prompt changes it for every branch.
- `get_block_table` returns the blocks of each branch, one row each, filled up with `-1`.
- `memory_stats` returns the blocks, branches and bytes in use.
- `reset` frees everything.

With too few free blocks `alloc_branch` and `extend_branch` raise `RuntimeError`. The blocks they had already taken come back only with `reset()`.

`tree_attention(q, allocator, branch_ids, seq_lens=None, scale=None)` takes queries of shape `[branches, query_heads, head_dim]` and returns the same shape. `scale` is `1 / sqrt(head_dim)` if left out. A branch that does not exist gives zeros and no error.

The number of query heads for each head of keys and values must be a power of two. From two up, `block_size` must be at least 16 with Triton 3.5, and at least 8 with 3.8 and 3.9. `tree_decode_attention` in `flash_reasoning.kernels.tree_attention` takes the tensors directly, and with `use_fused_gqa=False` it runs one program for each query head.

</details>

<details>
<summary>The memory for other numbers of branches</summary>
<br>

A token takes 4,096 bytes in each layer: 8 heads of 128 numbers, 2 bytes each, for the key and for the value. The table is in MB of 2<sup>20</sup> bytes.

| Branches | A copy each | One for all | Saved |
| ---: | ---: | ---: | ---: |
| 1 | 8.25 | 8.25 | 0% |
| 16 | 132 | 12 | 90.9% |
| 64 | 528 | 24 | 95.5% |
| 128 | 1,056 | 40 | 96.2% |
| 256 | 2,112 | 72 | 96.6% |

</details>

<details>
<summary>The benchmark and its options</summary>
<br>

It needs an NVIDIA GPU. It runs in float16, on keys and values that are all zeros. The sizes of the recorded run were not noted: the defaults here give its bandwidths at 256 branches.

| Option | Default |
| --- | --- |
| `--batch-sizes`, the numbers of branches | 1 16 64 128 256 |
| `--prefix-length`, tokens of prompt | 2048 |
| `--suffix-length`, tokens of each branch | 64 |
| `--num-q-heads`, `--num-kv-heads`, `--head-dim` | 32, 8, 128 |
| `--warmup`, `--reps`, milliseconds of warm-up and of timing | 25, 100 |

At the first call Triton times the kernel in 12 configurations and keeps the fastest for the rest of the run. The number of branches does not count as a new case, so the first number of the list decides for all.

Only the latency is measured. `L2 Hit` and `Eff. BW` are calculated from the sizes and the latency, and bytes that several branches share are counted once for each. `vs HBM` divides by a memory bandwidth written in the script, which is 900 GB/s for a GPU it does not know.

</details>

<details>
<summary>Tests, figures, contributing</summary>
<br>

```bash
uv run pytest tests/ -v
```

There are 9 tests. Four compare the kernel with PyTorch's `scaled_dot_product_attention` in float16, within 0.01 plus 1 percent, and five check the allocator. Without an NVIDIA GPU all 9 are skipped.

[draw.py](.github/readme/draw.py) draws both figures. See [CONTRIBUTING.md](CONTRIBUTING.md) for changes to the code.

</details>

<details>
<summary>Citation</summary>
<br>

```bibtex
@software{flash_reasoning_2026,
  title = {Flash-Reasoning: Tree-Aware KV-Cache Attention},
  author = {Potenza, Alessandro},
  year = {2026},
  url = {https://github.com/alepot55/flash-reasoning}
}
```

</details>

[MIT licence](LICENSE). Written by [Alessandro Potenza](https://alepot55.github.io/alepot55/projects/flash-reasoning/).
