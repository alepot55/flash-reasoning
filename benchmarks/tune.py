#!/usr/bin/env python3
"""Look for a faster `Tiling` on this GPU, one setting at a time.

    python benchmarks/tune.py --out tiling.json

It goes through the settings in order and keeps a value when it lowers the
geometric mean of the times over the trees of `compare.py`. Two passes, because
one setting can change the best value of another. Every value tried is written to
the file, the losing ones too.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, replace

import torch
from compare import TREES, answer, make_case, measure, ours

from flash_reasoning import Tiling

CORES = torch.cuda.get_device_properties(0).multi_processor_count

VALUES = {
    "query_rows": [64, 128],
    "tile_tokens": [16, 32, 64],
    "num_warps": [4, 8],
    "num_stages": [2, 3, 4],
    "leaf_tokens": [16, 32],
    "leaf_warps": [1, 2, 4],
    "leaf_stages": [1, 2, 3, 4],
    "programs": [n * CORES for n in (1, 2, 3, 4)],
    "min_piece": [64, 128, 256],
    "min_gain": [0.5, 2.0, 8.0],
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--heads", default="32/8")
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--seconds", type=float, default=0.15, help="for each tree")
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--limit", type=float, default=0.02, help="largest error allowed")
    parser.add_argument("--out")
    args = parser.parse_args()
    q_heads, kv_heads = map(int, args.heads.split("/"))
    torch.manual_seed(0)
    cases = {
        name: make_case(*tree, q_heads, kv_heads, args.dim, args.layers, torch.bfloat16)
        for name, tree in TREES.items()
    }
    wants = {name: answer(case, 0) for name, case in cases.items()}
    tried: dict[Tiling, float] = {}
    log = []

    def score(tiling: Tiling) -> float:
        if tiling not in tried:
            times, note = {}, None
            try:
                for name, case in cases.items():
                    step, _ = ours(case, tiling)
                    if not (step(0).float() - wants[name]).abs().max() <= args.limit:
                        raise ArithmeticError(f"wrong answer on {name}")
                    times[name] = measure(step, args.layers, args.seconds)
                tried[tiling] = math.exp(sum(map(math.log, times.values())) / len(times))
            except Exception as problem:  # Some tiles do not fit in the GPU.
                note, tried[tiling] = f"{type(problem).__name__}: {problem}"[:200], math.inf
            log.append({"tiling": asdict(tiling), "ms": times, "mean": tried[tiling], "failed": note})
            if args.out:
                with open(args.out, "w") as file:
                    json.dump({"gpu": torch.cuda.get_device_name(), "heads": args.heads, "tried": log}, file, indent=1)
        return tried[tiling]

    best = Tiling.for_cache(args.dim, torch.bfloat16, "cuda")
    print(f"start {score(best):.4f} ms", flush=True)
    for _ in range(args.passes):
        before = best
        for name, values in VALUES.items():
            best = min((replace(best, **{name: value}) for value in values), key=score)
            print(f"{name:12} {getattr(best, name):<6} {score(best):.4f} ms", flush=True)
        if best == before:
            break
    print(best)


if __name__ == "__main__":
    main()
