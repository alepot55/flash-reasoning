#!/usr/bin/env python3
"""Where the time of a step goes: the host, and each kernel on the GPU.

    python benchmarks/profile_step.py
"""

from __future__ import annotations

import time

import torch
from compare import TREES, make_case, ours


def main() -> None:
    layers = 4
    for name, tree in TREES.items():
        torch.manual_seed(0)
        case = make_case(*tree, 32, 8, 128, layers, torch.bfloat16)
        step, _ = ours(case)
        for _ in range(3):
            for layer in range(layers):
                step(layer)
        torch.cuda.synchronize()
        # The queue of the GPU is long enough for these launches: the host does not wait.
        start = time.perf_counter()
        for i in range(40):
            step(i % layers)
        host = (time.perf_counter() - start) / 40 * 1e6
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            for i in range(40):
                step(i % layers)
            torch.cuda.synchronize()
        kernels = {
            e.key[:24]: f"{e.device_time_total / 40:.1f} us in {e.count / 40:g}"
            for e in prof.key_averages() if "kernel" in e.key
        }
        print(f"{name:32} host {host:6.1f} us  {kernels}", flush=True)


if __name__ == "__main__":
    main()
