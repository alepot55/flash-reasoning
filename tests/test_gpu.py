"""The kernels on an NVIDIA GPU, against PyTorch in float32 on every branch alone."""

from __future__ import annotations

import pytest
import torch

from flash_reasoning import PhysicalKVAllocator, Tiling, plan_tree, tree_attention
from flash_reasoning.kernels.shared_prefix import shared_prefix_attention
from flash_reasoning.ops.attention import reference_attention

if not torch.cuda.is_available():
    pytest.skip("needs an NVIDIA GPU", allow_module_level=True)

HALF = [torch.float16] + ([torch.bfloat16] if torch.cuda.is_bf16_supported(False) else [])
# Largest error against float32. The keys, values and queries are standard normal.
LIMIT = {torch.float16: 0.01, torch.bfloat16: 0.03, torch.float32: 1e-4}


def filled(cache: PhysicalKVAllocator) -> PhysicalKVAllocator:
    torch.manual_seed(0)
    cache.kv_cache.normal_()
    return cache


def expected(cache: PhysicalKVAllocator, ids: list[int], q: torch.Tensor) -> torch.Tensor:
    out = []
    for i, branch in enumerate(ids):
        length = int(cache.get_seq_lens([branch])[0])
        blocks = cache.get_block_table([branch])[0].long()
        k, v = (c[blocks].flatten(0, 1)[:length].transpose(0, 1)[None].float()
                for c in (cache.keys, cache.values))
        out.append(reference_attention(q[i : i + 1].float(), k, v)[0] if length else torch.zeros_like(q[i]).float())
    return torch.stack(out)


def check(cache: PhysicalKVAllocator, ids: list[int], q_heads: int, tiling: Tiling | None = None) -> None:
    q = torch.randn(len(ids), q_heads, cache.head_dim, dtype=cache.dtype, device="cuda")
    out = tree_attention(q, cache, ids, tiling=tiling)
    assert out.dtype == q.dtype and out.shape == q.shape
    error = (out.float() - expected(cache, ids, q)).abs().max().item()
    assert error <= LIMIT[cache.dtype], error


def a_tree(cache: PhysicalKVAllocator) -> list[int]:
    """Two prompts, forks at and inside blocks, forks of forks, and branches of 0 and 1 token."""
    first = cache.alloc_branch(1000).branch_id
    second = cache.alloc_branch(333).branch_id
    ids = [first, second]
    for i in range(40):
        ids.append(cache.alloc_branch(1000 + 7 * i, first, 960).branch_id)
    for i in range(9):
        ids.append(cache.alloc_branch(500 + i, ids[5], 480 + i).branch_id)
    ids += cache.fork(second, 5)
    ids += [cache.alloc_branch(0).branch_id, cache.alloc_branch(1).branch_id]
    return ids[::-1]


@pytest.mark.parametrize("dtype", [*HALF, torch.float32], ids=str)
@pytest.mark.parametrize(("q_heads", "kv_heads"), [(32, 8), (8, 8), (16, 2), (32, 2)])
@pytest.mark.parametrize("dim", [64, 128])
def test_a_tree(dtype, q_heads, kv_heads, dim) -> None:
    cache = filled(PhysicalKVAllocator(1024, 16, kv_heads, dim, dtype=dtype))
    check(cache, a_tree(cache), q_heads)


@pytest.mark.parametrize("dtype", [HALF[-1], torch.float32], ids=str)
def test_large_heads(dtype) -> None:
    cache = filled(PhysicalKVAllocator(1024, 16, 2, 256, dtype=dtype))
    check(cache, a_tree(cache), 8)


@pytest.mark.parametrize("tiling", [
    Tiling(query_rows=16, tile_tokens=16, leaf_tokens=16, min_piece=16, min_gain=0),
    Tiling(query_rows=128, tile_tokens=64, leaf_tokens=64, programs=4096, num_warps=8),
    Tiling(num_stages=2, leaf_stages=2, leaf_warps=2, programs=1),
], ids=["small", "large", "few"])  # fmt: skip
def test_the_tiling_does_not_change_the_answer(tiling) -> None:
    cache = filled(PhysicalKVAllocator(1024, 16, 8, 128, dtype=HALF[-1]))
    check(cache, a_tree(cache), 32, tiling)


@pytest.mark.parametrize("block_size", [8, 32, 64])
def test_block_sizes(block_size) -> None:
    cache = filled(PhysicalKVAllocator(16384 // block_size, block_size, 8, 128, dtype=HALF[-1]))
    check(cache, a_tree(cache), 32)


def test_decoding_step_by_step() -> None:
    cache = filled(PhysicalKVAllocator(1024, 16, 8, 128, dtype=HALF[-1]))
    ids = cache.fork(cache.alloc_branch(1030).branch_id, 20)
    for step in range(40):
        cache.extend_branches(ids)
        view = cache.view(ids, 32)
        cache.write_last(view, *torch.randn(2, 20, 8, 128, device="cuda"))
        if step % 13 == 0:
            check(cache, ids, 32)


def test_scores_that_overflow_without_a_running_maximum() -> None:
    cache = PhysicalKVAllocator(256, 16, 8, 64, dtype=torch.float16)
    cache.kv_cache.normal_()
    cache.kv_cache[:, 0] *= 30
    ids = cache.fork(cache.alloc_branch(512).branch_id, 8)
    cache.extend_branches(ids, 20)
    q = 10 * torch.randn(8, 32, 64, dtype=torch.float16, device="cuda")
    out = tree_attention(q, cache, ids)
    assert out.isfinite().all()
    assert (out.float() - expected(cache, ids, q)).abs().max() < 0.05


def test_a_pool_over_4_gib() -> None:
    """Its last blocks are past 2^31 numbers, where 32-bit offsets go round."""
    blocks = (9 << 30) // (2 * 2 * 16 * 8 * 128) // 2
    if torch.cuda.mem_get_info()[0] < 7 << 30:
        pytest.skip("needs 7 GiB free")
    cache = PhysicalKVAllocator(blocks, 16, 8, 128, dtype=torch.float16)
    assert cache.kv_cache.numel() > 2**31
    cache.alloc_branch((blocks - 200) * 16)
    prompt = cache.alloc_branch(2048)
    ids = cache.fork(prompt.branch_id, 8)
    cache.extend_branches(ids, 64)
    used = cache.get_block_table(ids).unique().long()
    assert int(used.min()) * cache.kv_cache[0].numel() > 2**31
    cache.kv_cache[used] = torch.randn_like(cache.kv_cache[used])
    check(cache, ids, 32)


def test_sharing_is_the_same_as_not_sharing() -> None:
    cache = filled(PhysicalKVAllocator(1024, 16, 8, 128, dtype=torch.float32))
    ids = a_tree(cache)
    q = torch.randn(len(ids), 32, 128, device="cuda")
    table, lens = cache.get_block_table(ids), cache.get_seq_lens(ids)
    tiling = Tiling.for_cache(128, torch.float32)
    outs = [
        shared_prefix_attention(q, *cache.layer(0), table, lens,
                                plan_tree(table, lens, 16, 32, 8, tiling, share).to("cuda"))
        for share in (True, False)
    ]
    torch.testing.assert_close(*outs, rtol=1e-3, atol=1e-4)


def test_later_steps_start_the_right_kernels() -> None:
    """The first step prepares the launches that the next ones use, for other tensors too."""
    caches = [filled(PhysicalKVAllocator(1024, 16, 8, 128, dtype=HALF[-1])) for _ in range(2)]
    caches[1].kv_cache.mul_(0.5)
    ids = a_tree(caches[0])
    view = caches[0].view(ids, 32)
    wants = []
    for cache in (caches[0], caches[1], caches[0]):
        q = torch.randn(len(ids), 32, 128, dtype=cache.dtype, device="cuda")
        got = shared_prefix_attention(q, *cache.layer(0), view.block_table, view.seq_lens, view.plan)
        assert len(view.plan.steps) == 1
        # A new plan gives the answer of a first step.
        fresh = view.plan.to("cuda")
        want = shared_prefix_attention(q, *cache.layer(0), view.block_table, view.seq_lens, fresh)
        torch.testing.assert_close(got, want, rtol=0, atol=0)
        wants.append(want)
    assert not torch.equal(wants[0], wants[1])


def test_growing_branches_do_not_keep_old_memory() -> None:
    cache = filled(PhysicalKVAllocator(1024, 16, 8, 128, dtype=HALF[-1]))
    ids = [cache.alloc_branch(1024).branch_id]
    ids += cache.fork(ids[0], 15)
    plan = cache.view(ids, 32).plan
    for _ in range(6):
        cache.extend_branches(ids, 16)
        check(cache, ids, 32)
        assert len(plan.steps) <= 2
    assert cache.view(ids, 32).plan is plan
