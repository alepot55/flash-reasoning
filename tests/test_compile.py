"""Both kernels compile to PTX. Triton does this without a GPU."""

from __future__ import annotations

import pytest
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from flash_reasoning.kernels import tree_attention as kernels

STRIDES = [
    "stride_qb", "stride_qh", "stride_qd",
    "stride_kb", "stride_ks", "stride_kh", "stride_kd",
    "stride_vb", "stride_vs", "stride_vh", "stride_vd",
    "stride_ob", "stride_oh", "stride_od",
    "stride_bt_b", "stride_bt_s",
]  # fmt: skip


@pytest.mark.parametrize(
    ("name", "q_heads_per_kv"),
    [("tree_decode_kernel", 1), ("tree_decode_kernel_fused_gqa", 4)],
)
def test_compiles(name: str, q_heads_per_kv: int) -> None:
    constants = {
        "scale": 0.125,
        "BLOCK_SIZE": 16,
        "HEAD_DIM": 64,
        "NUM_KV_HEADS": 8,
        "NUM_Q_HEADS_PER_KV": q_heads_per_kv,
    }
    signature = {
        **dict.fromkeys(["Q", "K_cache", "V_cache", "Out"], "*fp16"),
        **dict.fromkeys(["block_table", "seq_lens"], "*i32"),
        **dict.fromkeys(STRIDES, "i64"),
        **dict.fromkeys(constants, "constexpr"),
    }
    source = ASTSource(fn=getattr(kernels, name).fn, signature=signature, constexprs=constants)
    binary = triton.compile(source, target=GPUTarget("cuda", 80, 32), options={"num_warps": 4})
    assert ".entry" in binary.asm["ptx"]
