# flash-reasoning

flash-reasoning computes attention, the step in which a language model looks back at the text so far, for many continuations of one prompt. Every continuation, or branch, reads the same copy of the prompt, and the GPU loads it once for up to 32 of them. The GPU code is in [Triton](https://triton-lang.org/), a language inside Python.

<p><picture>
  <source media="(min-width: 1100px) and (prefers-color-scheme: dark)" srcset=".github/readme/memory-wide-dark.svg">
  <source media="(prefers-color-scheme: dark)" srcset=".github/readme/memory-narrow-dark.svg">
  <source media="(min-width: 1100px)" srcset=".github/readme/memory-wide-light.svg">
  <img src=".github/readme/memory-narrow-light.svg" width="100%" alt="The cache of 256 branches drawn to scale, one row for each branch: 2,048 tokens of prompt and 64 of its own. The 255 copies of the prompt that sharing saves cover almost all of it. A copy each takes 2,112 MB, one shared copy 72 MB.">
</picture></p>

What one layer of a model keeps in memory for 256 branches, to scale: a key and a value for each token, the numbers that attention reads. Green is what sharing the prompt saves, 2,040 MB of 2,112. PyTorch reports the same on a GPU: 2,112 MB for the copies, and 74 for the shared cache with the queries and the lists of blocks.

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

Random numbers stand in for the model here. The functions that run on the GPU, the kernels, need Triton 3.5 or later. [sample_many.py](examples/sample_many.py) does it with a real model: 256 answers of 128 tokens to one prompt from Qwen3-0.6B, in 7 seconds on an A10, compiling included.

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

- **A branch is a list of blocks** of 16 tokens. A fork starts its list with the full blocks of its parent, and gets new ones for its own tokens. If it leaves its parent inside a block, the tokens of that block are copied.
- **The tree is found from the lists.** Sorted, branches with the same beginning are neighbours, and the blocks they have in common are the shared runs. This plan is made on the CPU, and stays valid while the branches grow.
- **A shared run is one matrix product.** Attention compares the query of each new token with every key. One kernel takes the queries of up to 32 branches together, so it loads the run once for all of them. It leaves a partial result for each branch.
- **A second kernel finishes each branch**, from its partial results and the blocks that it alone reads.
- **Long runs are cut by what the GPU runs at once.** One program more than that costs a whole round, so the plan counts the rounds of each way to cut.

## Faster than FastTree on all six trees, on three GPUs

<p><picture>
  <source media="(min-width: 1100px) and (prefers-color-scheme: dark)" srcset=".github/readme/time-wide-dark.svg">
  <source media="(prefers-color-scheme: dark)" srcset=".github/readme/time-narrow-dark.svg">
  <source media="(min-width: 1100px)" srcset=".github/readme/time-wide-light.svg">
  <img src=".github/readme/time-narrow-light.svg" width="100%" alt="Microseconds for one attention step on an H100. 256 branches with 2,048 shared tokens and 64 of their own: flash-reasoning 79, FastTree 93, FlashInfer cascade 106, FlashInfer paged 275. 64 branches with 8,192 shared tokens and 256 of their own: 79, 97, 89 and 254.">
</picture></p>

Microseconds on an H100 for one step: one new token for each branch, in one layer. [FastTree](https://github.com/PanZaifeng/FastTree-Artifact) (MLSys 2025) is the other kernel for trees in Triton, and flash-reasoning is 1.13 to 2.08 times as fast. [FlashInfer](https://github.com/flashinfer-ai/flashinfer) is the CUDA library that vLLM and SGLang can use. Its cascade shares the prompt too, its paged attention does not.

On the H100, in microseconds. `1 × 2048 + 256 × 64` is one prompt of 2,048 tokens and 256 branches with 64 of their own. Bold is the fastest, and what is within 3 percent of it.

| Tree | flash-reasoning | FastTree | FlashInfer, cascade | FlashInfer, paged | FlashInfer, paged, tensor cores | version 0.1 | 0.1, a copy each |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 × 2048 + 1 × 64 | 33 | 43 | 85 | **28** | 31 | 209 | 208 |
| 1 × 2048 + 16 × 64 | 33 | 45 | 81 | 54 | **31** | 213 | 213 |
| 1 × 2048 + 64 × 64 | **34** | 70 | 82 | 199 | 76 | 222 | 271 |
| 1 × 2048 + 256 × 64 | **79** | 93 | 106 | 726 | 275 | 689 | 919 |
| 1 × 8192 + 64 × 256 | **79** | 97 | 89 | 757 | 254 | 854 | 1,047 |
| 1 × 1024 + 8 × 512 + 128 × 128 | **60** | 85 | 130 | 301 | 121 | 349 | 448 |
| 64 × 2048 | **180** |  | 190 | 202 | 186 | 264 | 263 |

Every contender reads the same random numbers, and its answer is checked against PyTorch in float32. Times include starting the kernels from Python, which is most of the first two rows.

<details>
<summary>The same on an A100 and an A10, and with 64 query heads</summary>
<br>

A100, 40 GB:

| Tree | flash-reasoning | FastTree | FlashInfer, cascade | FlashInfer, paged | FlashInfer, paged, tensor cores | version 0.1 | 0.1, a copy each |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 × 2048 + 1 × 64 | **50** | 72 | 164 | 55 | 61 | 267 | 266 |
| 1 × 2048 + 16 × 64 | **52** | 62 | 167 | 97 | 66 | 268 | 293 |
| 1 × 2048 + 64 × 64 | **73** | 98 | 172 | 319 | 178 | 327 | 444 |
| 1 × 2048 + 256 × 64 | **159** | 212 | 217 | 1,074 | 556 | 1,136 | 1,728 |
| 1 × 8192 + 64 × 256 | **178** | 206 | **176** | 1,235 | 698 | 1,263 | 1,699 |
| 1 × 1024 + 8 × 512 + 128 × 128 | **141** | 168 | 263 | 475 | 264 | 488 | 699 |
| 64 × 2048 | **379** |  | 401 | 402 | 396 | 424 | 427 |

A10:

| Tree | flash-reasoning | FastTree | FlashInfer, cascade | FlashInfer, paged | FlashInfer, paged, tensor cores | version 0.1 | 0.1, a copy each |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 × 2048 + 1 × 64 | **40** | 50 | 123 | **40** | 45 | 207 | 208 |
| 1 × 2048 + 16 × 64 | **49** | 56 | 124 | 169 | 107 | 227 | 313 |
| 1 × 2048 + 64 × 64 | **107** | 184 | 129 | 607 | 382 | 598 | 1,309 |
| 1 × 2048 + 256 × 64 | **328** | 417 | 384 | 2,217 | 1,503 | 1,981 | 4,622 |
| 1 × 8192 + 64 × 256 | **318** | 415 | **322** | 2,502 | 1,542 | 2,440 | 5,224 |
| 1 × 1024 + 8 × 512 + 128 × 128 | **271** | 355 | 333 | 954 | 657 | 882 | 1,901 |
| 64 × 2048 | **1,073** |  | **1,092** | **1,084** | **1,086** | 1,269 | 1,268 |

With 64 query heads for 8 heads of keys and values, on the H100 and then on the A100. The benchmark of FastTree has no setting for this.

| Tree | flash-reasoning | FlashInfer, cascade | FlashInfer, paged | FlashInfer, paged, tensor cores | version 0.1 | 0.1, a copy each |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 × 2048 + 1 × 64 | 33 | 85 | **29** | 32 | 210 | 210 |
| 1 × 2048 + 16 × 64 | **34** | 86 | 95 | **33** | 208 | 215 |
| 1 × 2048 + 64 × 64 | **37** | 89 | 352 | 76 | 224 | 272 |
| 1 × 2048 + 256 × 64 | **102** | 113 | 1,313 | 278 | 703 | 923 |
| 1 × 8192 + 64 × 256 | **105** | 119 | 1,353 | 255 | 864 | 1,049 |
| 1 × 1024 + 8 × 512 + 128 × 128 | **80** | 132 | 538 | 122 | 351 | 452 |
| 64 × 2048 | **180** | 192 | 348 | 187 | 264 | 264 |

| Tree | flash-reasoning | FlashInfer, cascade | FlashInfer, paged | FlashInfer, paged, tensor cores | version 0.1 | 0.1, a copy each |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 × 2048 + 1 × 64 | **51** | 162 | 54 | 60 | 265 | 264 |
| 1 × 2048 + 16 × 64 | **53** | 165 | 157 | 66 | 267 | 291 |
| 1 × 2048 + 64 × 64 | **77** | 170 | 546 | 178 | 326 | 445 |
| 1 × 2048 + 256 × 64 | **239** | 276 | 1,912 | 555 | 1,129 | 1,735 |
| 1 × 8192 + 64 × 256 | 264 | **224** | 2,143 | 694 | 1,256 | 1,702 |
| 1 × 1024 + 8 × 512 + 128 × 128 | **137** | 256 | 826 | 266 | 491 | 704 |
| 64 × 2048 | **382** | 404 | 539 | 397 | 426 | 431 |

</details>

## Limits

- **With one branch, or 16, FlashInfer is as fast or faster** on the H100. Sharing pays from more branches.
- **With 64 query heads on the A100, the cascade of FlashInfer is 1.18 times as fast** on the prompt of 8,192 tokens.
- **The fastest kernels for this are in CUDA, and were not measured.** They are [PAT](https://arxiv.org/abs/2511.22333) and [FoldAttention](https://arxiv.org/abs/2609.33410), which reports 1.61 times the speed of FastTree on its own trees.
- **The sizes of the tiles were chosen on these same trees**, on the A100 and the H100. On the A10 nothing was tuned. FastTree ran with settings from its own benchmark.
- **It is one attention step for one new token**, with no server around it. Reading the prompt the first time is left to the model.
- **The kernels run on a GPU by hand, not at each change.** The automatic tests compile them, and check the plan and the cache on the CPU.

## Reference

<details>
<summary>The cache and the attention call</summary>
<br>

`PhysicalKVAllocator(num_blocks, block_size, num_kv_heads, head_dim, dtype=torch.float16, device="cuda")` reserves all its memory at once. `block_size` and `head_dim` are powers of two.

- `alloc_branch` takes `num_tokens`, the shared ones included, and for a fork `parent_branch_id` and `fork_position`. It returns a path with `branch_id`, `block_indices` and `seq_len`.
- `extend_branch` takes `branch_id` and `additional_tokens`. The new tokens fill the last block first.
- `release_branch` drops a branch, and frees the blocks that no other uses.
- `write_kv` takes `branch_id`, `token_positions`, and `keys` and `values` of shape `[tokens, num_kv_heads, head_dim]`. A write to a full block of the prompt changes it for every branch that shares it.
- `get_block_table` returns the blocks of each branch, one row each, filled up with `-1`.
- `memory_stats` returns the blocks, branches and bytes in use.
- `reset` frees everything.

With too few free blocks `alloc_branch` and `extend_branch` raise `RuntimeError`. They take no block in that case.

`tree_attention(q, allocator, branch_ids, seq_lens=None, scale=None, layer=0, tiling=None)` takes queries of shape `[branches, query_heads, head_dim]` and returns the same shape. `seq_lens` is the length of each branch and `scale` is `1 / sqrt(head_dim)` if left out. A branch that does not exist raises `ValueError`.

For a model and its generation loop:

- `num_layers` in `PhysicalKVAllocator` keeps all the layers on one tree, and `layer(i)` returns the keys and values of one.
- `fork` takes a branch and a count, and returns the new branches.
- `extend_branches` adds tokens to many branches at once, all or none.
- `view` returns the block table, the lengths and the plan for a set of branches, and keeps them between steps. `write_last` writes the newest token of each.
- `plan_tree` makes a plan from any block table, and `shared_prefix_attention` in `flash_reasoning.kernels.shared_prefix` follows it, for a cache that is not this one.
- `Tiling` holds the sizes of the tiles. `Tiling.for_cache` gives the defaults for a GPU, and `benchmarks/tune.py` looks for better ones.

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
<summary>The comparison and how to run it</summary>
<br>

```bash
git clone https://github.com/PanZaifeng/FastTree-Artifact ../FastTree-Artifact
uv pip install flashinfer-python
uv run --no-sync python benchmarks/compare.py --fasttree ../FastTree-Artifact \
  --rivals ours,v1,copies,flashinfer,flashinfer_tc,cascade,fasttree
```

`--heads`, `--dim`, `--dtype`, `--layers` and `--trees` change the case. The recorded runs are of 1 January 2027, in bfloat16, with 32 query heads, 8 of keys and values, and 128 numbers a head. They used PyTorch 2.16.0, Triton 3.9.0 and FlashInfer 0.7.8.post1. The files in [results](benchmarks/results) also have the largest error of each contender, the memory, and the time to plan.

The step goes over eight layers, each with its own cache, and the time is the median for one layer. Planning is apart: about 1 millisecond for 256 branches, once for all the layers, and again when the branches change or have grown by an eighth. The first plan of each run is slower.

`benchmarks/table.py` prints the tables above from those files, and a test compares them with this page.

</details>

<details>
<summary>Tests, figures, contributing</summary>
<br>

```bash
uv run pytest tests/ -v
```

101 tests need no GPU. They check the plan, the cache and the loop against PyTorch, and compile the kernels for three generations of GPU. 42 more compare them with PyTorch on an NVIDIA GPU. The 38 in `test_gpu.py`, for the kernels of this version, passed on an A10. On an H100 the first 37 passed, before the last was written.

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
