"""The kernels compile to PTX. Triton does this without a GPU."""

from __future__ import annotations

import pytest
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from flash_reasoning.kernels import shared_prefix, tree_attention


def compile_for(kernel, types: dict[str, str], constants: dict, arch: int, **options) -> str:
    """PTX of `kernel`. Arguments in neither dict are 64-bit integers.

    As in a real call, pointers and strides are known to be multiples of 16.
    """
    names = [name for name in kernel.arg_names if name not in constants]
    signature = {name: types.get(name, "i64") for name in names}
    signature |= dict.fromkeys(constants, "constexpr")
    aligned = [name for name in names if name.startswith(("stride_", *types)) and name != "stride_t"]
    attrs = {
        (kernel.arg_names.index(name),): [["tt.divisibility", 16]]
        for name in aligned
        if signature[name] == "i64" or signature[name].startswith("*")
    }
    source = ASTSource(fn=kernel, signature=signature, constexprs=constants, attrs=attrs)
    return triton.compile(source, target=GPUTarget("cuda", arch, 32), options=options).asm["ptx"]


@pytest.mark.parametrize(
    ("name", "q_heads_per_kv"),
    [("tree_decode_kernel", 1), ("tree_decode_kernel_fused_gqa", 4)],
)
def test_flat_kernels(name: str, q_heads_per_kv: int) -> None:
    types = dict.fromkeys(["Q", "K_cache", "V_cache", "Out"], "*fp16")
    types |= dict.fromkeys(["block_table", "seq_lens"], "*i32")
    constants = {
        "scale": 0.125, "BLOCK_SIZE": 16, "HEAD_DIM": 64,
        "NUM_KV_HEADS": 8, "NUM_Q_HEADS_PER_KV": q_heads_per_kv,
    }  # fmt: skip
    kernel = getattr(tree_attention, name).fn
    assert ".entry" in compile_for(kernel, types, constants, 80, num_warps=4)


@pytest.mark.parametrize("arch", [75, 80, 90])
@pytest.mark.parametrize("group", [1, 4, 8])
def test_shared_run(arch: int, group: int) -> None:
    dtype = "bf16" if arch >= 80 else "fp16"
    types = dict.fromkeys(["Q", "K", "V"], f"*{dtype}")
    types |= {"State": f"*{dtype}", "LogWeight": "*fp32", "scale": "fp32", "first_job": "i32"}
    types |= dict.fromkeys(["block_table", "jobs", "order"], "*i32")
    constants = {
        "BLOCK_SIZE": 16, "BLOCKS": 2, "HEAD_DIM": 128, "GROUP": group, "BRANCHES": 64 // group,
    }  # fmt: skip
    ptx = compile_for(shared_prefix.shared_run_kernel, types, constants, arch,
                      num_warps=4, num_stages=3)
    # The point of a shared run is to be a matrix product.
    assert ("mma.sync" in ptx or "wgmma" in ptx) == (arch >= 80)
    # Keys and values come 16 bytes at a time or more, in the background where the GPU can.
    assert ("cp.async" in ptx) == (arch >= 80)
    assert "ld.global.b16" not in ptx


@pytest.mark.parametrize("arch", [75, 80, 90])
@pytest.mark.parametrize("group", [1, 4, 8])
def test_leaf(arch: int, group: int) -> None:
    dtype = "bf16" if arch >= 80 else "fp16"
    types = dict.fromkeys(["Q", "K", "V", "Out"], f"*{dtype}")
    types |= {"State": f"*{dtype}", "LogWeight": "*fp32", "scale": "fp32"}
    types |= dict.fromkeys(["block_table", "seq_lens", "leaf_start", "num_states"], "*i32")
    constants = {
        "BLOCK_SIZE": 16, "BLOCKS": 2, "HEAD_DIM": 128, "GROUP": group, "HAS_STATES": True,
    }  # fmt: skip
    ptx = compile_for(shared_prefix.leaf_kernel, types, constants, arch, num_warps=4, num_stages=3)
    assert ".entry" in ptx
