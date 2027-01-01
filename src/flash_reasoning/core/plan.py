"""Which blocks are read once for many branches, and which by one branch alone.

The plan is worked out on the CPU from the block table, with no help from the
caller: sorting the rows of the table puts branches with the same beginning next
to each other, and the blocks that neighbours have in common are the tree.

A plan holds *jobs* and *leaves*.

- A job is a run of blocks and the branches that all read it. The kernel loads
  the run once for as many branches as fit in one tile, and leaves a partial
  result for each: the softmax over that run alone, and the log of its weight.
- A leaf is what a branch reads by itself, from block `leaf_start` to its end.
  The kernel starts from the partial results of the jobs and goes on from there.

The end of a leaf is not in the plan. The kernel takes it from the length of the
branch, so a plan stays right while branches grow, and has to be made again only
when they fork, end, or change order.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace

import numpy as np
import torch

# Columns of `TreePlan.jobs`.
ROW, FIRST, COUNT, MEMBER, MEMBERS, SLOT = range(6)


@dataclass(frozen=True)
class Tiling:
    """How the work is cut for the GPU. The answer does not depend on it.

    Attributes:
        query_rows: Query heads in one tile of a shared run, over all its branches.
        tile_tokens: Tokens loaded at each step of the loop in a shared run.
        leaf_tokens: The same, where a branch reads by itself.
        programs: Programs to aim for. Long runs are cut in pieces to reach it.
        min_piece: Shortest piece, in tokens, that a cut may leave.
        min_gain: A run is shared if that saves this many times the bytes of the
            partial results it costs. Larger values share less.
        num_warps, num_stages: Triton options for shared runs.
        leaf_warps, leaf_stages: Triton options for leaves.
    """

    query_rows: int = 128
    tile_tokens: int = 32
    leaf_tokens: int = 32
    programs: int = 512
    min_piece: int = 256
    min_gain: float = 2.0
    num_warps: int = 4
    num_stages: int = 3
    leaf_warps: int = 2
    leaf_stages: int = 3


@dataclass(frozen=True)
class TreePlan:
    """A plan for one set of branches. See the top of this file.

    Attributes:
        jobs: [num_jobs, 6]. Each row is the row of the block table to follow, the
            first block, the number of blocks, the first member, the number of
            members, and the slot for the partial results. Jobs for larger tiles come first.
        tiles: For each size of tile in use, the branches it holds and its number of jobs.
        order: [batch]. The branches, sorted so that the members of a job are
            neighbours.
        leaf_start: [batch]. First block that each branch reads by itself.
        num_states: [batch]. Partial results that each branch starts from.
        max_states: The largest of them.
        num_heads: Query heads and key-value heads the plan was made for.
        block_size: Tokens in a block.
        tiling: How the work was cut.
        blocks_read: Blocks that the programs of one head load.
        blocks_flat: The same if every branch read all its own.
    """

    jobs: torch.Tensor
    tiles: tuple[tuple[int, int], ...]
    order: torch.Tensor
    leaf_start: torch.Tensor
    num_states: torch.Tensor
    max_states: int
    num_heads: tuple[int, int]
    block_size: int
    tiling: Tiling
    blocks_read: int
    blocks_flat: int
    # What `shared_prefix_attention` keeps between calls: kernels that are ready to start.
    launches: dict = field(default_factory=dict, repr=False, compare=False)

    def to(self, device: torch.device | str) -> TreePlan:
        return replace(
            self,
            launches={},
            **{
                name: getattr(self, name).to(device)
                for name in ("jobs", "order", "leaf_start", "num_states")
            },
        )


def query_tiles(group: int, tiling: Tiling) -> list[int]:
    """Branches in each size of tile, largest first, for `group` query heads per key head.

    A tile costs the same when it is half empty, and each size costs a launch.
    """
    sizes = [max(1, tiling.query_rows // group)]
    for rows in (64, 16):
        if 1 <= rows // group < sizes[-1]:
            sizes.append(rows // group)
    return sizes


def plan_tree(
    block_table: torch.Tensor | np.ndarray,
    seq_lens: torch.Tensor | np.ndarray,
    block_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    tiling: Tiling | None = None,
    share: bool = True,
) -> TreePlan:
    """Find the shared runs of blocks and cut the work into programs.

    Args:
        block_table: [batch, max_blocks], the blocks of each branch in order.
        seq_lens: [batch], the tokens of each branch.
        block_size: Tokens in a block.
        num_q_heads, num_kv_heads: Heads of the queries, and of keys and values.
        tiling: How to cut. The defaults if left out.
        share: With False every branch reads all its blocks. For comparisons.

    Returns:
        A `TreePlan` on the CPU.

    Raises:
        ValueError: If a branch is longer than its row, or its row has a hole.
    """
    tiling = tiling or Tiling()
    table = _host(block_table)
    lens = _host(seq_lens)
    batch, width = table.shape
    group = num_q_heads // num_kv_heads
    sizes = query_tiles(group, tiling)
    wide = sizes[0]

    ends = -(-lens // block_size)
    if batch and ends.max(initial=0) > width:
        raise ValueError(f"A branch needs {ends.max()} blocks and the table has {width}")
    columns = np.arange(width)
    if ((table < 0) & (columns < ends[:, None])).any():
        raise ValueError("A block is missing from the table before the end of its branch")

    # Only full blocks are shared, so what comes after them does not count.
    full = lens // block_size
    rows = np.where(columns < full[:, None], table, -1)
    if share and batch > 1:
        # As big-endian bytes the rows sort like lists of numbers, in one call.
        keys = np.ascontiguousarray(rows + 1).astype(">u4")
        order = np.argsort(keys.view(f"V{4 * width}").ravel(), kind="stable") if width else columns
        if not width:
            order = np.arange(batch)
        near = rows[order]
        differ = (near[1:] != near[:-1]) | (near[1:] < 0)
        common = np.where(differ.any(1), differ.argmax(1), width) if width else np.zeros(batch - 1, int)
    else:
        order = np.arange(batch)
        common = np.zeros(max(batch - 1, 0), dtype=np.int64)

    # Walk the tree from the root. A run: first member, last, first block, last, run above.
    runs: list[tuple[int, int, int, int, int]] = []
    leaves: list[tuple[int, int, int]] = []  # member, first block, run above
    stack = [(0, batch, 0, -1)] if batch else []
    while stack:
        low, high, begin, above = stack.pop()
        members = high - low
        if members == 1:
            leaves.append((low, begin, above))
            continue
        inside = common[low : high - 1]
        depth = int(inside.min())
        length = (depth - begin) * block_size
        # Saved: a key and a value of `length` tokens for all members but one, 4 bytes for
        # each number of a head. Spent: a float32 written and read, 8 bytes, for each query.
        if length > 0 and (members - 1) * length * 4 >= tiling.min_gain * 8 * members * group:
            runs.append((low, high, begin, depth, above))
            begin, above = depth, len(runs) - 1
        cuts = (np.flatnonzero(inside == depth) + low + 1).tolist()
        if len(cuts) == members - 1:
            leaves.extend((member, begin, above) for member in range(low, high))
        else:
            edges = [low, *cuts, high]
            stack.extend((a, b, begin, above) for a, b in zip(edges, edges[1:]))

    # Cut the long runs, so that the work is even and there is some for the whole GPU.
    tiles = [-(-(high - low) // wide) for low, high, *_ in runs]
    work = sum(n * (last - first) for n, (_, _, first, last, _) in zip(tiles, runs))
    work += sum(int(ends[order[member]]) - begin for member, begin, _ in leaves)
    piece = max(
        -(-tiling.min_piece // block_size),
        -(-work * num_kv_heads // max(1, tiling.programs)),
    )
    step = max(1, tiling.tile_tokens // block_size)
    piece = -(-piece // step) * step

    jobs: list[tuple[int, int, int, int, int, int]] = []
    after: list[int] = []  # first free slot under each run

    def cut(low: int, high: int, first: int, last: int, slot: int) -> int:
        size = -(-(last - first) // -(-(last - first) // piece))
        size = -(-size // step) * step
        for start in range(first, last, size):
            for member in range(low, high, wide):
                jobs.append(
                    (int(order[low]), start, min(size, last - start),
                     member, min(wide, high - member), slot)
                )  # fmt: skip
            slot += 1
        return slot

    for low, high, first, last, above in runs:
        after.append(cut(low, high, first, last, after[above] if above >= 0 else 0))

    leaf_start = np.zeros(batch, dtype=np.int32)
    num_states = np.zeros(batch, dtype=np.int32)
    leaf_blocks = 0
    for member, begin, above in leaves:
        branch = order[member]
        slot = after[above] if above >= 0 else 0
        own = int(full[branch]) - begin
        if own > piece:
            # The branch keeps the end of its run, and other programs take the rest.
            keep = own - (-(-own // piece) - 1) * piece
            slot = cut(member, member + 1, begin, begin + own - keep, slot)
            begin += own - keep
        leaf_start[branch], num_states[branch] = begin, slot
        leaf_blocks += int(ends[branch]) - begin

    def tile(job: tuple[int, ...]) -> int:
        return min(size for size in sizes if size >= job[MEMBERS])

    jobs.sort(key=lambda job: (-tile(job), -job[COUNT]))
    return TreePlan(
        jobs=torch.tensor(jobs, dtype=torch.int32).reshape(-1, 6),
        tiles=tuple(Counter(map(tile, jobs)).items()),
        order=torch.from_numpy(order.astype(np.int32)),
        leaf_start=torch.from_numpy(leaf_start),
        num_states=torch.from_numpy(num_states),
        max_states=int(num_states.max(initial=0)),
        num_heads=(num_q_heads, num_kv_heads),
        block_size=block_size,
        tiling=tiling,
        blocks_read=sum(job[COUNT] for job in jobs) + leaf_blocks,
        blocks_flat=int(ends.sum()),
    )


def _host(array: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(array, torch.Tensor):
        array = array.cpu().numpy()
    return array.astype(np.int64)
