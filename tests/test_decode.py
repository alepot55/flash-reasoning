"""Decoding token by token on the CPU, the way a model does: grow, write, attend."""

from __future__ import annotations

import pytest
import torch

from flash_reasoning import PhysicalKVAllocator, Tiling, tree_attention
from flash_reasoning.ops.attention import reference_attention

LAYERS, BLOCK, KV_HEADS, HEADS, DIM = 2, 4, 2, 4, 8
TILING = Tiling(query_rows=8, tile_tokens=8, leaf_tokens=8, programs=8, min_piece=8, min_gain=0.0)


@pytest.fixture
def cache() -> PhysicalKVAllocator:
    torch.manual_seed(0)
    return PhysicalKVAllocator(
        num_blocks=512, block_size=BLOCK, num_kv_heads=KV_HEADS, head_dim=DIM,
        dtype=torch.float32, device="cpu", num_layers=LAYERS,
    )


@pytest.mark.parametrize("prompt_len", [16, 18])
def test_every_step_matches_a_copy_for_each_branch(cache, prompt_len):
    branches = 6
    prompt = cache.alloc_branch(prompt_len).branch_id
    # What each branch should see in each layer: [batch, tokens, heads, dim].
    seen = []
    for layer in range(LAYERS):
        k, v = torch.randn(2, prompt_len, KV_HEADS, DIM)
        cache.write_kv(prompt, torch.arange(prompt_len), k, v, layer=layer)
        seen.append([x.expand(branches, -1, -1, -1) for x in (k, v)])
    ids = cache.fork(prompt, branches)
    for _ in range(11):
        cache.extend_branches(ids)
        view = cache.view(ids, HEADS, TILING)
        for layer in range(LAYERS):
            k, v = torch.randn(2, branches, KV_HEADS, DIM)
            cache.write_last(view, k, v, layer=layer)
            seen[layer] = [torch.cat([a, b[:, None]], 1) for a, b in zip(seen[layer], (k, v))]
            q = torch.randn(branches, HEADS, DIM)
            out = tree_attention(q, cache, ids, layer=layer, tiling=TILING)
            want = reference_attention(q, *(x.transpose(1, 2) for x in seen[layer]))
            torch.testing.assert_close(out, want, rtol=1e-4, atol=1e-5)


def test_the_plan_is_kept_between_steps(cache):
    ids = cache.fork(cache.alloc_branch(64).branch_id, 4)
    cache.extend_branches(ids)
    first = cache.view(ids, HEADS)
    assert cache.view(ids, HEADS) is first
    cache.extend_branches(ids)
    second = cache.view(ids, HEADS)
    assert second.plan is first.plan and second.block_table is first.block_table
    assert second.seq_lens.tolist() == [66] * 4
    # A new block for each: another table, the same plan.
    cache.extend_branches(ids, 3)
    third = cache.view(ids, HEADS)
    assert third.block_table.shape == (4, 18) and third.plan is first.plan
    # After much growth it is made again, and an old view of other branches is no trouble.
    cache.extend_branches(ids, 40)
    assert cache.view(ids, HEADS).plan is not first.plan


def test_growth_is_all_or_nothing(cache):
    ids = [cache.alloc_branch(BLOCK).branch_id for _ in range(3)]
    cache.alloc_branch((cache.num_free_blocks - 2) * BLOCK)
    with pytest.raises(RuntimeError, match="Insufficient blocks"):
        cache.extend_branches(ids)
    assert cache.get_seq_lens(ids).tolist() == [BLOCK] * 3
    assert cache.num_free_blocks == 2
    with pytest.raises(ValueError, match="twice"):
        cache.extend_branches([ids[0], ids[0]])


def test_forks_without_room_make_no_branch(cache):
    prompt = cache.alloc_branch(BLOCK + 1).branch_id
    cache.alloc_branch((cache.num_free_blocks - 2) * BLOCK)
    with pytest.raises(RuntimeError, match="Insufficient blocks"):
        cache.fork(prompt, 3)
    assert cache.memory_stats()["num_branches"] == 2
    assert len(cache.fork(prompt, 2)) == 2


def test_shorter_lengths_can_be_asked_for(cache):
    prompt = cache.alloc_branch(16).branch_id
    k, v = torch.randn(2, 16, KV_HEADS, DIM)
    cache.write_kv(prompt, torch.arange(16), k, v)
    ids = cache.fork(prompt, 2)
    q = torch.randn(2, HEADS, DIM)
    out = tree_attention(q, cache, ids, seq_lens=torch.tensor([7, 13]), tiling=TILING)
    for i, n in enumerate((7, 13)):
        want = reference_attention(q[i : i + 1], k[None, :n].transpose(1, 2), v[None, :n].transpose(1, 2))
        torch.testing.assert_close(out[i : i + 1], want, rtol=1e-4, atol=1e-5)


def test_unknown_branches_and_wrong_shapes_are_refused(cache):
    ids = [cache.alloc_branch(BLOCK).branch_id]
    with pytest.raises(ValueError, match="Invalid branch_id"):
        tree_attention(torch.randn(1, HEADS, DIM), cache, [99])
    with pytest.raises(ValueError, match="queries for"):
        tree_attention(torch.randn(2, HEADS, DIM), cache, ids)
    with pytest.raises(ValueError, match="numbers a head"):
        tree_attention(torch.randn(1, HEADS, 2 * DIM), cache, ids)
