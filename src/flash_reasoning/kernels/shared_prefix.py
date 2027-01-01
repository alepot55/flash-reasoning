"""Attention that reads a shared run of blocks once for many branches.

Two kernels follow a `TreePlan`.

`shared_run_kernel` multiplies the queries of many branches by one run of blocks,
as one matrix product. It leaves, for each branch and query head, the softmax over
that run alone (`state`) and the log of the sum of its weights (`log_weight`).

`leaf_kernel` finishes each branch. A partial result is worth one token whose value
is `state` and whose score is `log_weight`, so it takes those first, then the blocks
that only this branch reads.

Products of float32 tensors do not use TF32, which would keep 10 bits of 23. It
makes no difference to caches in 16 bits.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import triton
import triton.language as tl

from flash_reasoning.core.plan import TreePlan, query_tiles


@triton.jit
def shared_run_kernel(
    Q,
    K,
    V,
    State,
    LogWeight,
    block_table,
    jobs,
    order,
    first_job,
    scale,
    stride_qb,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_sb,
    stride_ss,
    stride_wb,
    stride_ws,
    stride_t,
    BLOCK_SIZE: tl.constexpr,
    BLOCKS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    GROUP: tl.constexpr,
    BRANCHES: tl.constexpr,
):
    """One program for each job and key-value head."""
    TOKENS: tl.constexpr = BLOCKS * BLOCK_SIZE
    ROWS: tl.constexpr = BRANCHES * GROUP
    kv_head = tl.program_id(1)
    job = jobs + (tl.program_id(0) + first_job) * 6
    row = tl.load(job)
    first = tl.load(job + 1)
    count = tl.load(job + 2)
    member = tl.load(job + 3)
    members = tl.load(job + 4)
    slot = tl.load(job + 5)

    offs_d = tl.arange(0, HEAD_DIM)
    offs_m = tl.arange(0, BRANCHES)
    branch = tl.load(order + member + offs_m, mask=offs_m < members, other=0).to(tl.int64)
    # One row for each branch and head. As below, products come after reshapes.
    present = tl.reshape(
        tl.broadcast_to((offs_m < members)[:, None], [BRANCHES, GROUP]), [ROWS]
    )
    branch = tl.reshape(tl.broadcast_to(branch[:, None], [BRANCHES, GROUP]), [ROWS])
    heads = kv_head * GROUP + tl.arange(0, ROWS) % GROUP
    offs_q = branch * stride_qb + heads * stride_qh
    q = tl.load(Q + offs_q[:, None] + offs_d[None, :], mask=present[:, None], other=0.0)

    top = tl.full([ROWS], float("-inf"), dtype=tl.float32)
    total = tl.zeros([ROWS], dtype=tl.float32)
    acc = tl.zeros([ROWS, HEAD_DIM], dtype=tl.float32)

    offs_b = tl.arange(0, BLOCKS)
    offs_t = tl.arange(0, TOKENS) % BLOCK_SIZE
    for start in tl.range(0, count, BLOCKS):
        inside = start + offs_b < count
        # A pool of 4 GiB in 16 bits has 2^31 numbers: the offsets need 64 bits.
        block = tl.load(
            block_table + row * stride_t + first + start + offs_b, mask=inside, other=0
        ).to(tl.int64)
        # The product comes after the reshape: Triton 3.5 forgets in a reshape that a number
        # is a multiple of 16, and would load two bytes at a time.
        block = tl.reshape(tl.broadcast_to(block[:, None], [BLOCKS, BLOCK_SIZE]), [TOKENS])
        offs_k = block * stride_kb + offs_t * stride_ks + kv_head * stride_kh
        valid = tl.reshape(
            tl.broadcast_to(inside[:, None], [BLOCKS, BLOCK_SIZE]), [TOKENS]
        )

        k = tl.load(K + offs_k[None, :] + offs_d[:, None], mask=valid[None, :], other=0.0)
        score = tl.dot(q, k, out_dtype=tl.float32, allow_tf32=False) * scale
        score = tl.where(valid[None, :], score, float("-inf"))

        new_top = tl.maximum(top, tl.max(score, axis=1))
        fade = tl.exp(top - new_top)
        weight = tl.exp(score - new_top[:, None]).to(V.dtype.element_ty)
        total = total * fade + tl.sum(weight.to(tl.float32), axis=1)
        v = tl.load(V + offs_k[:, None] + offs_d[None, :], mask=valid[:, None], other=0.0)
        acc = acc * fade[:, None]
        acc += tl.dot(weight, v, out_dtype=tl.float32, allow_tf32=False)
        top = new_top

    offs_s = branch * stride_sb + heads * HEAD_DIM
    offs_w = branch * stride_wb + heads
    tl.store(
        State + slot * stride_ss + offs_s[:, None] + offs_d[None, :],
        (acc / total[:, None]).to(State.dtype.element_ty),
        mask=present[:, None],
    )
    tl.store(LogWeight + slot * stride_ws + offs_w, top + tl.log(total), mask=present)


@triton.jit
def leaf_kernel(
    Q,
    K,
    V,
    State,
    LogWeight,
    Out,
    block_table,
    seq_lens,
    leaf_start,
    num_states,
    scale,
    stride_qb,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_sb,
    stride_ss,
    stride_wb,
    stride_ws,
    stride_ob,
    stride_oh,
    stride_t,
    BLOCK_SIZE: tl.constexpr,
    BLOCKS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    GROUP: tl.constexpr,
    HAS_STATES: tl.constexpr,
):
    """One program for each branch and key-value head."""
    TOKENS: tl.constexpr = BLOCKS * BLOCK_SIZE
    branch = tl.program_id(0).to(tl.int64)
    kv_head = tl.program_id(1)
    seq_len = tl.load(seq_lens + branch)
    end = (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE

    offs_d = tl.arange(0, HEAD_DIM)
    heads = kv_head * GROUP + tl.arange(0, GROUP)
    q = tl.load(
        Q + branch * stride_qb + heads[:, None] * stride_qh + offs_d[None, :]
    )

    top = tl.full([GROUP], float("-inf"), dtype=tl.float32)
    total = tl.zeros([GROUP], dtype=tl.float32)
    acc = tl.zeros([GROUP, HEAD_DIM], dtype=tl.float32)

    if HAS_STATES:
        for slot in tl.range(0, tl.load(num_states + branch)):
            score = tl.load(LogWeight + branch * stride_wb + slot * stride_ws + heads)
            state = tl.load(
                State + branch * stride_sb + slot * stride_ss
                + heads[:, None] * HEAD_DIM + offs_d[None, :]
            ).to(tl.float32)  # fmt: skip
            new_top = tl.maximum(top, score)
            fade = tl.exp(top - new_top)
            weight = tl.exp(score - new_top)
            total = total * fade + weight
            acc = acc * fade[:, None] + state * weight[:, None]
            top = new_top

    offs_b = tl.arange(0, BLOCKS)
    offs_t = tl.arange(0, TOKENS) % BLOCK_SIZE
    for start in tl.range(tl.load(leaf_start + branch), end, BLOCKS):
        block = tl.load(
            block_table + branch * stride_t + start + offs_b, mask=start + offs_b < end, other=0
        ).to(tl.int64)
        # The product comes after the reshape: Triton 3.5 forgets in a reshape that a number
        # is a multiple of 16, and would load two bytes at a time.
        block = tl.reshape(tl.broadcast_to(block[:, None], [BLOCKS, BLOCK_SIZE]), [TOKENS])
        offs_k = block * stride_kb + offs_t * stride_ks + kv_head * stride_kh
        valid = start * BLOCK_SIZE + tl.arange(0, TOKENS) < seq_len

        k = tl.load(K + offs_k[None, :] + offs_d[:, None], mask=valid[None, :], other=0.0)
        score = tl.dot(q, k, out_dtype=tl.float32, allow_tf32=False) * scale
        score = tl.where(valid[None, :], score, float("-inf"))

        new_top = tl.maximum(top, tl.max(score, axis=1))
        fade = tl.exp(top - new_top)
        weight = tl.exp(score - new_top[:, None]).to(V.dtype.element_ty)
        total = total * fade + tl.sum(weight.to(tl.float32), axis=1)
        v = tl.load(V + offs_k[:, None] + offs_d[None, :], mask=valid[:, None], other=0.0)
        acc = acc * fade[:, None]
        acc += tl.dot(weight, v, out_dtype=tl.float32, allow_tf32=False)
        top = new_top

    # A branch without tokens gives zeros.
    out = tl.where(total[:, None] > 0, acc / total[:, None], 0.0)
    tl.store(
        Out + branch * stride_ob + heads[:, None] * stride_oh + offs_d[None, :],
        out.to(Out.dtype.element_ty),
    )


def shared_prefix_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    plan: TreePlan,
    scale: float | None = None,
) -> torch.Tensor:
    """Attention for one new token in each branch, following `plan`.

    On the GPU it runs the two kernels. Tensors on the CPU follow the same plan
    with PyTorch, slowly: that is for tests, and for trying it out.

    Args:
        q: [batch, num_q_heads, head_dim].
        k_cache, v_cache: [num_blocks, block_size, num_kv_heads, head_dim], with the
            same strides. The last dimension is contiguous.
        block_table: [batch, max_blocks].
        seq_lens: [batch]. No branch is shorter than when the plan was made.
        plan: From `plan_tree`, on the same device.
        scale: 1 / sqrt(head_dim) if left out.

    Returns:
        [batch, num_q_heads, head_dim].
    """
    # What was checked and chosen for one step holds for the next ones that look the same.
    look = (
        q.shape, q.stride(), q.dtype, q.device, scale,
        k_cache.shape, k_cache.stride(), k_cache.dtype,
        v_cache.shape, v_cache.stride(), v_cache.dtype,
        block_table.shape, block_table.stride(), seq_lens.shape,
    )  # fmt: skip
    step = plan.steps.get(look)
    if step is None:
        _check(q, k_cache, v_cache, block_table, seq_lens, plan)
        if q.shape[0] == 0:
            return torch.empty_like(q)
        if scale is None:
            scale = 1.0 / math.sqrt(q.shape[2])
        if q.device.type == "cpu":
            return _follow_on_cpu(q, k_cache, v_cache, block_table, seq_lens, plan, scale)
        # The table widens as branches grow, and each width is a new look. Each step holds
        # memory for its partial results, so only the last two stay.
        while len(plan.steps) > 1:
            del plan.steps[next(iter(plan.steps))]
        step = plan.steps[look] = _Step(q, k_cache, block_table, plan, scale)
    return step(q, k_cache, v_cache, block_table, seq_lens)


def _check(q, k_cache, v_cache, block_table, seq_lens, plan) -> None:
    batch, num_q_heads, head_dim = q.shape
    _, block_size, num_kv_heads, cache_dim = k_cache.shape
    if cache_dim != head_dim:
        raise ValueError(f"The queries have {head_dim} numbers a head, the cache {cache_dim}")
    if v_cache.shape != k_cache.shape or v_cache.stride() != k_cache.stride():
        raise ValueError("Keys and values must have the same shape and strides")
    if not q.dtype == k_cache.dtype == v_cache.dtype:
        raise ValueError(f"Mixed dtypes: {q.dtype}, {k_cache.dtype}, {v_cache.dtype}")
    if plan.num_heads != (num_q_heads, num_kv_heads) or plan.block_size != block_size:
        raise ValueError("The plan was made for other heads or another block size")
    if not batch == plan.order.shape[0] == block_table.shape[0] == seq_lens.shape[0]:
        raise ValueError("The queries, the table, the lengths and the plan differ in branches")
    if q.device.type != "cpu" and k_cache.stride(3) != 1:
        raise ValueError("The last dimension of the cache must be contiguous")


class _Step:
    """The kernels of one step on the GPU, ready to start again for other tensors.

    Triton looks at every argument of every call to choose what to compile, and that takes
    longer than a small kernel. Between the steps of a plan only the pointers change, so the
    choice is made once. It also depends on the pointers being multiples of 16: where one is
    not, Triton is asked every time.
    """

    def __init__(self, q, k_cache, block_table, plan, scale) -> None:
        self.kernels = _kernels(q, k_cache, block_table, plan, scale)
        self.ready: list[Callable] | None = None
        self.contiguous = q.is_contiguous()
        self.slots = max(plan.max_states, 1)
        self.partial: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def __call__(self, q, k_cache, v_cache, block_table, seq_lens) -> torch.Tensor:
        if not self.contiguous:
            q = q.contiguous()
        out = torch.empty_like(q)
        # Work on one stream runs in order, so its steps can use the same memory.
        stream = torch.cuda.current_stream(q.device).cuda_stream
        if stream not in self.partial:
            # In 16 bits for a cache in 16 bits: partial results are read as often as they are
            # written, and the answer is rounded to 16 bits anyway. Slots are outermost, so
            # the results of one run are next to each other.
            self.partial[stream] = (
                torch.empty((self.slots, *q.shape), dtype=q.dtype, device=q.device),
                torch.empty((self.slots, *q.shape[:2]), dtype=torch.float32, device=q.device),
            )
        tensors = (q, k_cache, v_cache, *self.partial[stream], out, block_table, seq_lens)
        for tensor in tensors:
            if tensor.data_ptr() % 16:
                for kernel in self.kernels:
                    kernel(*tensors)
                return out
        if self.ready is None:
            self.ready = [kernel(*tensors) for kernel in self.kernels]
        else:
            for start in self.ready:
                start(*tensors)
        return out


def _kernels(q, k_cache, block_table, plan, scale) -> list[Callable]:
    """The launches of one step. Each starts its kernel and returns a faster way to do it again."""
    batch, num_q_heads, head_dim = q.shape
    _, block_size, num_kv_heads, _ = k_cache.shape
    tiling = plan.tiling
    group = num_q_heads // num_kv_heads
    strides = (
        num_q_heads * head_dim, head_dim,
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        num_q_heads * head_dim, batch * num_q_heads * head_dim,
        num_q_heads, batch * num_q_heads,
    )  # fmt: skip

    def shared(first: int, jobs: int, branches: int) -> Callable:
        grid = (jobs, num_kv_heads, 1)
        rest = (plan.jobs, plan.order, first, scale, *strides, block_table.stride(0),
                block_size, max(1, tiling.tile_tokens // block_size), head_dim, group,
                branches)  # fmt: skip

        def launch(q, k, v, state, log_weight, out, table, lens):
            kernel = shared_run_kernel[grid](
                q, k, v, state, log_weight, table, *rest,
                num_warps=tiling.num_warps, num_stages=tiling.num_stages,
            )  # fmt: skip
            run = kernel[grid]

            def again(q, k, v, state, log_weight, out, table, lens):
                run(q, k, v, state, log_weight, table, *rest)

            return again

        return launch

    def leaves() -> Callable:
        grid = (batch, num_kv_heads, 1)
        rest = (plan.leaf_start, plan.num_states, scale, *strides,
                num_q_heads * head_dim, head_dim, block_table.stride(0),
                block_size, max(1, tiling.leaf_tokens // block_size), head_dim, group,
                plan.max_states > 0)  # fmt: skip

        def launch(q, k, v, state, log_weight, out, table, lens):
            kernel = leaf_kernel[grid](
                q, k, v, state, log_weight, out, table, lens, *rest,
                num_warps=tiling.leaf_warps, num_stages=tiling.leaf_stages,
            )  # fmt: skip
            run = kernel[grid]

            def again(q, k, v, state, log_weight, out, table, lens):
                run(q, k, v, state, log_weight, out, table, lens, *rest)

            return again

        return launch

    steps, first = [], 0
    for branches, jobs in plan.tiles:
        steps.append(shared(first, jobs, branches))
        first += jobs
    return [*steps, leaves()]


def _follow_on_cpu(q, k_cache, v_cache, block_table, seq_lens, plan, scale):
    """The two kernels in PyTorch, one job at a time and then one branch at a time."""
    batch, num_q_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[2]
    group = num_q_heads // num_kv_heads
    state = torch.full((max(plan.max_states, 1), batch, num_q_heads, head_dim), float("nan"))
    log_weight = torch.full(state.shape[:3], float("nan"))
    order = plan.order.tolist()

    def tokens(cache, row, first, last):
        blocks = block_table[row, first:last].long()
        flat = cache[blocks].flatten(0, 1).float()  # [tokens, kv heads, dim]
        return flat.repeat_interleave(group, dim=1).transpose(0, 1)  # [heads, tokens, dim]

    for row, first, count, member, members, slot in plan.jobs.tolist():
        who = order[member : member + members]
        k = tokens(k_cache, row, first, first + count)
        v = tokens(v_cache, row, first, first + count)
        score = q[who].float().transpose(0, 1) @ k.transpose(1, 2) * scale  # [heads, who, tokens]
        state[slot, who] = (score.softmax(-1) @ v).transpose(0, 1)
        log_weight[slot, who] = score.logsumexp(-1).transpose(0, 1)

    out = torch.zeros_like(q)
    for branch, (start, states, length) in enumerate(
        zip(plan.leaf_start.tolist(), plan.num_states.tolist(), seq_lens.tolist())
    ):
        if length == 0:
            continue
        own = length - start * plan.block_size
        end = -(-length // plan.block_size)
        k = tokens(k_cache, branch, start, end)[:, :own]
        v = tokens(v_cache, branch, start, end)[:, :own]
        score = (k @ q[branch].float()[:, :, None]).squeeze(-1) * scale  # [heads, tokens]
        score = torch.cat([log_weight[:states, branch].T, score], dim=1)
        v = torch.cat([state[:states, branch].transpose(0, 1), v], dim=1)
        out[branch] = (score.softmax(-1)[:, None] @ v).squeeze(1).to(q.dtype)
    return out
