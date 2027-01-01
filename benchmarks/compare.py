#!/usr/bin/env python3
"""One decode step of attention, against the kernels that others use for it.

    python benchmarks/compare.py --out results.json
    python benchmarks/compare.py --rivals flashinfer,fasttree --fasttree ../FastTree-Artifact

Every contender gets the same random keys, values and queries, and its answer is
checked against PyTorch in float32. One whose error is over the limit is reported as
wrong, with no time.

The step runs over several layers, each with its own cache, as in a model. So a layer
finds nothing of its own in the L2 cache of the GPU from the step before. The time is
for one layer: the median of the repetitions, with the host waiting for the GPU
once a step. Planning is timed apart, on the host.

Contenders:
    ours         tree_attention
    flat         the same kernels, with every branch reading all its blocks
    v1           the kernel of flash-reasoning 0.1, on the shared blocks
    copies       the same, with a copy of the prompt for each branch
    flashinfer   BatchDecodeWithPagedKVCacheWrapper, on the shared blocks
    flashinfer_tc  the same, with its kernels for tensor cores
    cascade      MultiLevelCascadeAttentionWrapper of FlashInfer
    fasttree     FastTree (MLSys 2025), from a clone of github.com/PanZaifeng/FastTree-Artifact
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import io
import json
import platform
import statistics
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import metadata

import torch

from flash_reasoning import PhysicalKVAllocator, Tiling, plan_tree
from flash_reasoning.kernels.shared_prefix import shared_prefix_attention
from flash_reasoning.kernels.tree_attention import tree_decode_attention

BLOCK = 16
RIVALS = ("ours", "flat", "v1", "copies", "flashinfer", "flashinfer_tc", "cascade", "fasttree")
# Nodes at each level of the tree, and tokens in each node.
TREES = {
    "1 x 2048 + 1 x 64": ((1, 1), (2048, 64)),
    "1 x 2048 + 16 x 64": ((1, 16), (2048, 64)),
    "1 x 2048 + 64 x 64": ((1, 64), (2048, 64)),
    "1 x 2048 + 256 x 64": ((1, 256), (2048, 64)),
    "1 x 8192 + 64 x 256": ((1, 64), (8192, 256)),
    "1 x 1024 + 8 x 512 + 128 x 128": ((1, 8, 128), (1024, 512, 128)),
    "64 x 2048": ((64,), (2048,)),
}


@dataclass
class Case:
    """A tree with its keys, values and queries for each layer."""

    counts: tuple[int, ...]
    lengths: tuple[int, ...]
    q_heads: int
    kv_heads: int
    dim: int
    caches: list[PhysicalKVAllocator]
    queries: list[torch.Tensor]
    ids: list[int]
    table: torch.Tensor
    lens: torch.Tensor

    @property
    def batch(self) -> int:
        return self.counts[-1]


def make_case(counts, lengths, q_heads, kv_heads, dim, layers, dtype) -> Case:
    blocks = sum(n * length for n, length in zip(counts, lengths)) // BLOCK
    caches, queries = [], []
    for _ in range(layers):
        cache = PhysicalKVAllocator(blocks, BLOCK, kv_heads, dim, dtype=dtype, device="cuda")
        cache.kv_cache.normal_()
        level: list[int] = []
        end = 0
        for n, length in zip(counts, lengths):
            above, start, end = level, end, end + length
            level = [
                cache.alloc_branch(end, above[i * len(above) // n] if above else None,
                                   start if above else None).branch_id
                for i in range(n)
            ]
        caches.append(cache)
        queries.append(torch.randn(counts[-1], q_heads, dim, dtype=dtype, device="cuda"))
    return Case(counts, lengths, q_heads, kv_heads, dim, caches, queries, level,
                caches[0].get_block_table(level), caches[0].get_seq_lens(level))


def answer(case: Case, layer: int) -> torch.Tensor:
    """PyTorch in float32, one branch at a time."""
    keys, values = case.caches[layer].layer(0)
    group = case.q_heads // case.kv_heads
    out = []
    for i in range(case.batch):
        k, v = (
            c[case.table[i].long()].flatten(0, 1).transpose(0, 1).float().repeat_interleave(group, 0)
            for c in (keys, values)
        )
        q = case.queries[layer][i].float()[:, None]
        out.append(((q @ k.transpose(1, 2) / case.dim**0.5).softmax(-1) @ v)[:, 0])
    return torch.stack(out)


# Each of these returns a function from a layer to its output, and the planning time in ms.


def ours(case: Case, tiling: Tiling | None = None, share: bool = True):
    tiling = tiling or Tiling.for_cache(case.queries[0].shape[-1], case.queries[0].dtype, "cuda")
    start = time.perf_counter()
    plan = plan_tree(case.table.cpu(), case.lens.cpu(), BLOCK, case.q_heads, case.kv_heads,
                     tiling, share).to("cuda")
    ms = (time.perf_counter() - start) * 1e3

    def step(layer):
        return shared_prefix_attention(
            case.queries[layer], *case.caches[layer].layer(0), case.table, case.lens, plan
        )

    return step, ms


def flat(case: Case):
    return ours(case, share=False)


def v1(case: Case):
    def step(layer):
        return tree_decode_attention(
            case.queries[layer], *case.caches[layer].layer(0), case.table, case.lens
        )

    return step, 0.0


def copies(case: Case):
    width = case.table.shape[1]
    table = torch.arange(case.batch * width, dtype=torch.int32, device="cuda").view(-1, width)
    kv = [
        [c[case.table.flatten().long()] for c in cache.layer(0)] for cache in case.caches
    ]

    def step(layer):
        return tree_decode_attention(case.queries[layer], *kv[layer], table, case.lens)

    return step, 0.0


def flashinfer(case: Case, tensor_cores: bool = False):
    from flashinfer import BatchDecodeWithPagedKVCacheWrapper

    width = case.table.shape[1]
    work = torch.zeros(128 << 20, dtype=torch.uint8, device="cuda")
    wrapper = BatchDecodeWithPagedKVCacheWrapper(work, "NHD", use_tensor_cores=tensor_cores)
    indptr = torch.arange(case.batch + 1, dtype=torch.int32) * width
    last = torch.full((case.batch,), BLOCK, dtype=torch.int32)

    def plan():
        wrapper.plan(
            indptr, case.table.flatten(), last, case.q_heads, case.kv_heads, case.dim, BLOCK,
            q_data_type=case.queries[0].dtype, kv_data_type=case.queries[0].dtype,
        )  # fmt: skip

    plan()  # The first call compiles.
    start = time.perf_counter()
    plan()
    ms = (time.perf_counter() - start) * 1e3
    return lambda layer: wrapper.run(case.queries[layer], case.caches[layer].kv_cache), ms


def flashinfer_tc(case: Case):
    return flashinfer(case, tensor_cores=True)


def cascade(case: Case):
    from flashinfer import MultiLevelCascadeAttentionWrapper

    work = torch.zeros(512 << 20, dtype=torch.uint8, device="cuda")
    wrapper = MultiLevelCascadeAttentionWrapper(len(case.counts), work, "NHD")
    queries, pages, indices, last = [], [], [], []
    begin = 0
    for n, length in zip(case.counts, case.lengths):
        each, width = case.batch // n, length // BLOCK
        queries.append(torch.arange(n + 1, dtype=torch.int32, device="cuda") * each)
        pages.append(torch.arange(n + 1, dtype=torch.int32, device="cuda") * width)
        indices.append(case.table[::each, begin : begin + width].flatten())
        last.append(torch.full((n,), BLOCK, dtype=torch.int32, device="cuda"))
        begin += width

    def plan():
        wrapper.plan(
            queries, pages, indices, last, case.q_heads, case.kv_heads, case.dim, BLOCK,
            q_data_type=case.queries[0].dtype,
        )  # fmt: skip

    plan()
    start = time.perf_counter()
    plan()
    ms = (time.perf_counter() - start) * 1e3
    return lambda layer: wrapper.run(case.queries[layer], case.caches[layer].kv_cache), ms


def fasttree(case: Case):
    """With the settings that its own run_benchmark.sh passes for these heads."""
    import fasttree as ft
    from kv_tree_simple import KVTreeNode

    group = case.q_heads // case.kv_heads
    q_tiles = {1: [64, 16], 4: [16, 4], 16: [4, 1]}.get(group)
    if q_tiles is None or case.counts[0] != 1:
        raise NotImplementedError("its benchmark has no setting for this case")
    # It reads one entry for each token, so the blocks of each node go in the order of
    # the nodes, and the cache looks like a flat list of tokens.
    nodes, blocks, starts, above = [], [], [0], []
    begin = 0
    for n, length in zip(case.counts, case.lengths):
        each, width = case.batch // n, length // BLOCK
        level = []
        for i in range(n):
            node = KVTreeNode()
            node.id, node.seqlen = len(nodes), length
            node.requests = list(range(i * each, (i + 1) * each))
            if above:
                node.parent = above[i * len(above) // n]
                nodes[node.parent].num_children += 1
            blocks.append(case.table[i * each, begin : begin + width])
            starts.append(starts[-1] + length)
            level.append(node.id)
            nodes.append(node)
        above, begin = level, begin + width
    order = torch.cat(blocks).long()
    kv = [
        [c[order].flatten(0, 1).contiguous() for c in cache.layer(0)] for cache in case.caches
    ]

    def plan():
        params = ft.FastTreeParams()
        params.set_values(0.66, 0.33, 0.1)
        params.set_q_tile_sizes(q_tiles)
        params.set_kv_tile_sizes([32, 32])
        params.set_kv_group_num(group)
        with contextlib.redirect_stdout(io.StringIO()):
            return ft.fasttree_preparation(
                nodes, starts, case.batch, case.q_heads, case.kv_heads, case.dim,
                [1024, 128], [132, 528], [132, 132], params,
            )[0], params  # fmt: skip

    start = time.perf_counter()
    aux, params = plan()
    ms = (time.perf_counter() - start) * 1e3
    out = torch.empty_like(case.queries[0])

    def step(layer):
        ft.fasttree_decode(
            case.queries[layer], *kv[layer], out, *aux, params.TSQs, params.TSKs, case.dim**-0.5
        )
        return out

    return step, ms


def measure(step, layers: int, seconds: float) -> float:
    """Median time of one layer, in ms."""
    for _ in range(3):
        for layer in range(layers):
            step(layer)
    torch.cuda.synchronize()
    times: list[float] = []
    stop = time.perf_counter() + seconds
    while len(times) < 5 or (time.perf_counter() < stop and len(times) < 200):
        start = time.perf_counter()
        for layer in range(layers):
            step(layer)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1e3 / layers)
    return statistics.median(times)


def version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--rivals", default="ours,flat,v1,copies")
    parser.add_argument("--trees", default="", help="names separated by ;")
    parser.add_argument("--heads", default="32/8", help="query/key-value, separated by commas")
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--seconds", type=float, default=1.0, help="for each measurement")
    parser.add_argument("--limit", type=float, default=0.02, help="largest error allowed")
    parser.add_argument("--fasttree", help="path of the clone of FastTree-Artifact")
    parser.add_argument("--out")
    args = parser.parse_args()
    if args.fasttree:
        sys.path.append(f"{args.fasttree}/kernel_bench")

    gpu = torch.cuda.get_device_properties(0)
    report = {
        "gpu": gpu.name, "gpu_memory_gib": round(gpu.total_memory / 2**30, 1),
        "sm": gpu.multi_processor_count,
        "driver": torch.cuda.driver_version() if hasattr(torch.cuda, "driver_version") else None,
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(), "cuda": torch.version.cuda,
        "versions": {n: version(n) for n in ("torch", "triton", "flashinfer-python", "flash-reasoning")},
        "dtype": args.dtype, "dim": args.dim, "layers": args.layers, "block": BLOCK, "rows": [],
    }  # fmt: skip
    print(report["gpu"], report["versions"], flush=True)
    names = args.trees.split(";") if args.trees else list(TREES)
    for heads in args.heads.split(","):
        q_heads, kv_heads = map(int, heads.split("/"))
        for name in names:
            torch.manual_seed(0)
            empty = torch.cuda.memory_allocated()
            case = make_case(*TREES[name], q_heads, kv_heads, args.dim, args.layers,
                             getattr(torch, args.dtype))
            # Memory in MiB for one layer: the shared cache, and a copy for each branch.
            shared = torch.cuda.memory_allocated() - empty
            want = answer(case, 0)
            row = {"heads": heads, "tree": name, "branches": case.batch, "ms": {}, "plan_ms": {},
                   "max_error": {}, "failed": {},
                   "mib": {"ours": shared / args.layers / 2**20}}
            for rival in args.rivals.split(","):
                step = None
                before = torch.cuda.memory_allocated()
                try:
                    step, plan_ms = globals()[rival](case)
                    if rival == "copies":
                        copied = torch.cuda.memory_allocated() - before
                        row["mib"][rival] = copied / args.layers / 2**20
                    error = (step(0).float() - want).abs().max().item()
                    row["max_error"][rival] = error
                    if not error <= args.limit:
                        raise ArithmeticError(f"wrong answer, error {error:.3g}")
                    row["ms"][rival] = measure(step, args.layers, args.seconds)
                    row["plan_ms"][rival] = plan_ms
                except Exception as problem:  # A rival that fails is a result too.
                    row["failed"][rival] = f"{type(problem).__name__}: {problem}"[:300]
                del step
                gc.collect()
                torch.cuda.empty_cache()
            report["rows"].append(row)
            print(heads, name, {k: round(v, 4) for k, v in row["ms"].items()}, {k: round(v, 1) for k, v in row["mib"].items()}, row["failed"] or "", flush=True)
            if args.out:
                with open(args.out, "w") as file:
                    json.dump(report, file, indent=1)
            del case, want


if __name__ == "__main__":
    assert set(TREES) and set(RIVALS) <= set(globals())
    main()
