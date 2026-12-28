"""The allocator on the CPU: forks inside a block, lengths, and running out of room."""

from __future__ import annotations

import pytest
import torch

from flash_reasoning import PhysicalKVAllocator, tree_attention

HEADS, DIM, BLOCK = 2, 4, 8


@pytest.fixture
def cache() -> PhysicalKVAllocator:
    return PhysicalKVAllocator(
        num_blocks=16, block_size=BLOCK, num_kv_heads=HEADS, head_dim=DIM,
        dtype=torch.float32, device="cpu",
    )


def tokens(first: int, last: int, tag: float = 0.0) -> torch.Tensor:
    """One [HEADS, DIM] slice for each token, filled with its position plus `tag`."""
    return (torch.arange(first, last, dtype=torch.float32) + tag)[:, None, None].expand(-1, HEADS, DIM)


def write(cache: PhysicalKVAllocator, branch: int, first: int, last: int, tag: float = 0.0) -> None:
    keys = tokens(first, last, tag)
    cache.write_kv(branch, torch.arange(first, last), keys, -keys)


def read(cache: PhysicalKVAllocator, branch: int) -> tuple[list[float], list[float]]:
    length = int(cache.get_seq_lens([branch])[0])
    blocks = cache.get_block_table([branch])[0]
    keys = cache.keys[blocks].reshape(-1, HEADS, DIM)[:length, 0, 0]
    values = cache.values[blocks].reshape(-1, HEADS, DIM)[:length, 0, 0]
    return keys.tolist(), values.tolist()


def test_fork_inside_a_block_keeps_the_branches_apart(cache):
    prompt = cache.alloc_branch(12).branch_id
    write(cache, prompt, 0, 12)
    a = cache.alloc_branch(16, prompt, fork_position=12).branch_id
    b = cache.alloc_branch(16, prompt, fork_position=12).branch_id
    write(cache, a, 12, 16, tag=100)
    write(cache, b, 12, 16, tag=200)
    cache.extend_branch(prompt, 2)
    write(cache, prompt, 12, 14, tag=300)

    shared = [float(i) for i in range(12)]
    assert read(cache, a)[0] == shared + [112.0, 113.0, 114.0, 115.0]
    assert read(cache, b)[0] == shared + [212.0, 213.0, 214.0, 215.0]
    assert read(cache, prompt)[0] == shared + [312.0, 313.0]
    assert read(cache, a)[1] == [-k for k in read(cache, a)[0]]
    # One full block for all three, and one more each.
    assert cache.num_used_blocks == 4


def test_fork_at_a_block_boundary_copies_nothing(cache):
    prompt = cache.alloc_branch(16)
    fork = cache.alloc_branch(16, prompt.branch_id, fork_position=16)
    assert fork.block_indices.tolist() == prompt.block_indices.tolist()
    assert cache.num_used_blocks == 2


def test_fork_shorter_than_the_fork_position(cache):
    prompt = cache.alloc_branch(16).branch_id
    write(cache, prompt, 0, 16)
    fork = cache.alloc_branch(5, prompt, fork_position=16).branch_id
    assert read(cache, fork)[0] == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_fork_past_the_end_of_the_parent(cache):
    prompt = cache.alloc_branch(12).branch_id
    with pytest.raises(ValueError, match="fork_position"):
        cache.alloc_branch(16, prompt, fork_position=13)


def test_length_is_the_number_of_tokens(cache):
    branch = cache.alloc_branch(5).branch_id
    assert cache.get_seq_lens([branch, 99]).tolist() == [5, 0]
    assert cache.extend_branch(branch, 3).seq_len == 8
    assert cache.num_used_blocks == 1
    assert cache.extend_branch(branch, 1).seq_len == 9
    assert cache.num_used_blocks == 2


def test_no_block_is_lost_when_there_is_no_room(cache):
    prompt = cache.alloc_branch(8 * BLOCK).branch_id
    for ask in (
        lambda: cache.alloc_branch(9 * BLOCK),
        lambda: cache.alloc_branch(17 * BLOCK, prompt, 8 * BLOCK),
        lambda: cache.extend_branch(prompt, 9 * BLOCK),
    ):
        with pytest.raises(RuntimeError, match="Insufficient blocks"):
            ask()
        assert cache.num_free_blocks == 8
    cache.release_branch(prompt)
    assert cache.num_free_blocks == 16
    assert int(cache._ref_counts.sum()) == 0


def test_write_in_any_order_and_nothing_on_a_bad_position(cache):
    branch = cache.alloc_branch(10).branch_id
    order = torch.randperm(10)
    keys = order.float()[:, None, None].expand(-1, HEADS, DIM)
    cache.write_kv(branch, order, keys.half(), -keys.half())
    assert read(cache, branch)[0] == [float(i) for i in range(10)]
    with pytest.raises(ValueError, match="out of range"):
        write(cache, branch, 8, 11, tag=50)
    assert read(cache, branch)[0] == [float(i) for i in range(10)]


def test_attention_refuses_an_unknown_branch(cache):
    with pytest.raises(ValueError, match="Invalid branch_id: 7"):
        tree_attention(torch.zeros(1, HEADS, DIM), cache, [7])
