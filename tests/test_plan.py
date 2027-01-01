"""The plan, on the CPU: what is shared, and that following it gives the right answer."""

from __future__ import annotations

import random

import pytest
import torch

from flash_reasoning import PhysicalKVAllocator, Tiling, plan_tree
from flash_reasoning.core.plan import COUNT, FIRST, MEMBERS
from flash_reasoning.kernels.shared_prefix import shared_prefix_attention
from flash_reasoning.ops.attention import reference_attention

BLOCK, KV_HEADS, HEADS, DIM = 4, 2, 4, 8
SMALL = Tiling(query_rows=8, tile_tokens=8, leaf_tokens=8, programs=8, min_piece=8, min_gain=0.0)


def grow_tree(seed: int, branches: int) -> tuple[PhysicalKVAllocator, list[int]]:
    """Fork at random places, inside a block too, and keep parents next to children."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    cache = PhysicalKVAllocator(4096, BLOCK, KV_HEADS, DIM, dtype=torch.float32, device="cpu")
    ids: list[int] = []
    for _ in range(branches):
        parent = rng.choice(ids) if ids and rng.random() < 0.85 else None
        old = int(cache.get_seq_lens([parent])[0]) if parent is not None else 0
        fork = rng.randint(0, old)
        length = fork + rng.randint(0, 40)
        branch = cache.alloc_branch(length, parent, fork if parent is not None else None)
        ids.append(branch.branch_id)
        new = length - fork
        if new:
            cache.write_kv(
                branch.branch_id, torch.arange(fork, length),
                torch.randn(new, KV_HEADS, DIM), torch.randn(new, KV_HEADS, DIM),
            )
    rng.shuffle(ids)
    return cache, ids


def expected(cache: PhysicalKVAllocator, ids: list[int], q: torch.Tensor) -> torch.Tensor:
    """Every branch by itself, with PyTorch."""
    out = torch.zeros_like(q)
    for i, branch in enumerate(ids):
        length = int(cache.get_seq_lens([branch])[0])
        if length:
            blocks = cache.get_block_table([branch])[0].long()
            k, v = (
                c[blocks].flatten(0, 1)[:length].transpose(0, 1)[None]
                for c in (cache.keys, cache.values)
            )
            out[i] = reference_attention(q[i : i + 1], k, v)[0]
    return out


@pytest.mark.parametrize("seed", range(25))
@pytest.mark.parametrize("tiling", [SMALL, Tiling(min_piece=16, programs=4)])
def test_random_trees_match_each_branch_alone(seed: int, tiling: Tiling) -> None:
    cache, ids = grow_tree(seed, branches=1 + seed)
    q = torch.randn(len(ids), HEADS, DIM)
    table, lens = cache.get_block_table(ids), cache.get_seq_lens(ids)
    plan = plan_tree(table, lens, BLOCK, HEADS, KV_HEADS, tiling)
    out = shared_prefix_attention(q, cache.keys, cache.values, table, lens, plan)
    torch.testing.assert_close(out, expected(cache, ids, q), rtol=1e-4, atol=1e-5)
    assert plan.blocks_flat == sum(-(-int(n) // BLOCK) for n in lens)


def test_a_plan_outlives_growth() -> None:
    cache, ids = grow_tree(3, branches=12)
    plan = plan_tree(cache.get_block_table(ids), cache.get_seq_lens(ids), BLOCK, HEADS, KV_HEADS, SMALL)
    for branch in ids:
        old = int(cache.get_seq_lens([branch])[0])
        cache.extend_branch(branch, 9)
        cache.write_kv(branch, torch.arange(old, old + 9),
                       torch.randn(9, KV_HEADS, DIM), torch.randn(9, KV_HEADS, DIM))
    q = torch.randn(len(ids), HEADS, DIM)
    table, lens = cache.get_block_table(ids), cache.get_seq_lens(ids)
    out = shared_prefix_attention(q, cache.keys, cache.values, table, lens, plan)
    torch.testing.assert_close(out, expected(cache, ids, q), rtol=1e-4, atol=1e-5)


def table_of(branches: int, prefix: int, own: int) -> tuple[torch.Tensor, torch.Tensor]:
    """`branches` rows with `prefix` blocks in common and `own` of their own."""
    shared = torch.arange(prefix).expand(branches, -1)
    rest = prefix + torch.arange(branches * own).reshape(branches, own)
    return torch.cat([shared, rest], 1).int(), torch.full((branches,), (prefix + own) * 16)


def test_one_prompt_is_read_once_for_each_tile() -> None:
    table, lens = table_of(256, prefix=128, own=4)
    plan = plan_tree(table, lens, 16, 32, 8)
    # 128 rows of 4 query heads hold 32 branches: 8 tiles, not 256 readers.
    assert plan.blocks_read == 8 * 128 + 256 * 4
    assert plan.blocks_flat == 256 * 132
    assert (plan.leaf_start == 128).all()
    assert plan.jobs[:, COUNT].sum() == 16 * 128


def test_nothing_shared_leaves_every_branch_alone() -> None:
    table = torch.arange(64).reshape(8, 8)
    plan = plan_tree(table, torch.full((8,), 128), 16, 32, 8)
    assert plan.jobs.shape[0] == 0
    assert plan.blocks_read == plan.blocks_flat == 64


def test_a_long_branch_alone_is_cut_in_pieces() -> None:
    plan = plan_tree(torch.arange(2048)[None], torch.tensor([2048 * 16 - 3]), 16, 32, 8)
    assert plan.jobs.shape[0] > 1
    assert (plan.jobs[:, MEMBERS] == 1).all()
    ends = plan.jobs[:, FIRST] + plan.jobs[:, COUNT]
    assert ends.max() == plan.leaf_start[0]
    assert plan.blocks_read == 2048


def test_a_block_that_a_branch_only_half_fills_is_not_shared() -> None:
    table = torch.arange(8).expand(4, -1)
    plan = plan_tree(table, torch.tensor([128, 128, 128, 120]), 16, 32, 8, Tiling(min_gain=0))
    assert plan.leaf_start.tolist() == [8, 8, 8, 7]


def test_a_shared_run_too_short_to_pay_is_not_shared() -> None:
    table, lens = table_of(2, prefix=1, own=1)
    assert plan_tree(table, lens, 16, 32, 8).jobs.shape[0] == 0
    assert plan_tree(table, lens, 16, 32, 8, Tiling(min_gain=0)).jobs.shape[0] > 0


def test_bad_tables_are_refused() -> None:
    with pytest.raises(ValueError, match="missing"):
        plan_tree(torch.tensor([[0, -1, 2]]), torch.tensor([48]), 16, 32, 8)
    with pytest.raises(ValueError, match="needs 4 blocks"):
        plan_tree(torch.tensor([[0, 1, 2]]), torch.tensor([49]), 16, 32, 8)


def test_no_branches_and_empty_branches() -> None:
    empty = plan_tree(torch.empty(0, 0), torch.empty(0), 16, 32, 8)
    assert empty.jobs.shape == (0, 6)
    plan = plan_tree(torch.empty(3, 0), torch.zeros(3), 16, 32, 8)
    assert plan.blocks_read == 0


def test_a_job_gets_the_smallest_tile_that_holds_it() -> None:
    prompts = [table_of(n, prefix=64, own=1)[0] + 1000 * n for n in (40, 12, 3)]
    table = torch.cat([torch.as_tensor(p) for p in prompts])
    plan = plan_tree(table, torch.full((len(table),), 65 * 16), 16, 32, 8)
    # 128, 64 and 16 rows of 4 query heads. 40 branches fill one tile of 32 and part of one of 16.
    members = plan.jobs[:, 4].tolist()
    sizes = [size for size, jobs in plan.tiles for _ in range(jobs)]
    assert [size for size, _ in plan.tiles] == [32, 16, 4]
    assert all(m <= size for m, size in zip(members, sizes, strict=True))
    assert set(zip(members, sizes)) == {(32, 32), (8, 16), (12, 16), (3, 4)}
