#!/usr/bin/env python3
"""Many answers to one prompt from a Qwen3 model, with the prompt in memory once.

    pip install huggingface_hub safetensors "tokenizers>=1.0"
    python examples/sample_many.py --model Qwen/Qwen3-0.6B --branches 256 --tokens 128

The model is written out here, in one file, to show where the library goes: the
prompt fills the cache, `fork` makes the branches, and each step grows them by one
token, writes its key and value, and attends.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from flash_reasoning import PhysicalKVAllocator
from flash_reasoning.kernels.shared_prefix import shared_prefix_attention


@dataclass
class Config:
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    theta: float
    eps: float


def rotate(x: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
    """Rotary embedding. `x` is [tokens, heads, dim] and `positions` is [tokens]."""
    half = x.shape[-1] // 2
    freq = theta ** (-torch.arange(half, device=x.device, dtype=torch.float32) / half)
    angle = positions[:, None].float() * freq
    cos, sin = angle.cos()[:, None], angle.sin()[:, None]
    a, b = x.float().split(half, dim=-1)
    return torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1).to(x.dtype)


class Qwen3:
    """The decoder, over a dict of weights with the names of the published files."""

    def __init__(self, config: Config, weights: dict[str, torch.Tensor]) -> None:
        self.config, self.w = config, weights

    def norm(self, x: torch.Tensor, name: str) -> torch.Tensor:
        return F.rms_norm(x.float(), x.shape[-1:], eps=self.config.eps).to(x.dtype) * self.w[name]

    def run(self, tokens: torch.Tensor, positions: torch.Tensor, attend) -> torch.Tensor:
        """Hidden states of `tokens`. `attend(layer, q, k, v)` works on [tokens, heads, dim]."""
        c, w = self.config, self.w
        x = w["model.embed_tokens.weight"][tokens]
        for i in range(c.layers):
            at = f"model.layers.{i}."
            h = self.norm(x, at + "input_layernorm.weight")
            q, k, v = (
                F.linear(h, w[f"{at}self_attn.{p}_proj.weight"]).view(len(tokens), -1, c.head_dim)
                for p in "qkv"
            )
            q = rotate(self.norm(q, at + "self_attn.q_norm.weight"), positions, c.theta)
            k = rotate(self.norm(k, at + "self_attn.k_norm.weight"), positions, c.theta)
            x = x + F.linear(attend(i, q, k, v).flatten(1), w[at + "self_attn.o_proj.weight"])
            h = self.norm(x, at + "post_attention_layernorm.weight")
            gate, up = (F.linear(h, w[f"{at}mlp.{p}_proj.weight"]) for p in ("gate", "up"))
            x = x + F.linear(F.silu(gate) * up, w[at + "mlp.down_proj.weight"])
        return self.norm(x, "model.norm.weight")

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        head = self.w.get("lm_head.weight", self.w["model.embed_tokens.weight"])
        return F.linear(hidden, head).float()

    def read_prompt(self, tokens: torch.Tensor, cache: PhysicalKVAllocator) -> tuple[int, torch.Tensor]:
        """Put the prompt in the cache. Returns its branch and the logits after it."""
        branch = cache.alloc_branch(len(tokens)).branch_id
        positions = torch.arange(len(tokens), device=tokens.device)
        group = self.config.heads // self.config.kv_heads

        def attend(layer, q, k, v):
            cache.write_kv(branch, positions, k, v, layer=layer)
            q, k, v = (x.transpose(0, 1)[None] for x in (q, k, v))
            k, v = (x.repeat_interleave(group, dim=1) for x in (k, v))
            return F.scaled_dot_product_attention(q, k, v, is_causal=True)[0].transpose(0, 1)

        return branch, self.logits(self.run(tokens, positions, attend)[-1:])

    def step(self, tokens: torch.Tensor, cache: PhysicalKVAllocator, ids: list[int]) -> torch.Tensor:
        """Add one token to each branch. Returns the logits after it, one row a branch."""
        cache.extend_branches(ids)
        view = cache.view(ids, self.config.heads)

        def attend(layer, q, k, v):
            cache.write_last(view, k, v, layer=layer)
            return shared_prefix_attention(
                q, *cache.layer(layer), view.block_table, view.seq_lens, view.plan
            )

        return self.logits(self.run(tokens, view.seq_lens - 1, attend))


def sample(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature == 0:
        return logits.argmax(-1)
    return torch.multinomial((logits / temperature).softmax(-1), 1)[:, 0]


@torch.inference_mode()
def generate(
    model: Qwen3,
    prompt: torch.Tensor,
    branches: int,
    max_tokens: int,
    temperature: float = 1.0,
    stop: frozenset[int] = frozenset(),
    block_size: int = 16,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[list[list[int]], dict]:
    """`branches` answers of at most `max_tokens` tokens. A finished one gives its blocks back."""
    c = model.config
    own = -(-max_tokens // block_size) + 1
    cache = PhysicalKVAllocator(
        -(-len(prompt) // block_size) + branches * own, block_size, c.kv_heads, c.head_dim,
        dtype=dtype, device=prompt.device, num_layers=c.layers,
    )  # fmt: skip
    root, logits = model.read_prompt(prompt, cache)
    ids = cache.fork(root, branches)
    answers: list[list[int]] = [[] for _ in ids]
    alive = list(range(branches))
    tokens = sample(logits.expand(branches, -1), temperature)
    start, steps, peak = time.perf_counter(), 0, 0
    while True:
        values = tokens.tolist()
        for i, token in zip(alive, values):
            answers[i].append(token)
        keep = [j for j, token in enumerate(values)
                if token not in stop and len(answers[alive[j]]) < max_tokens]
        if not keep:
            break
        if len(keep) < len(alive):
            going = set(keep)
            for j, branch in enumerate(ids):
                if j not in going:
                    cache.release_branch(branch)
            ids, alive = [ids[j] for j in keep], [alive[j] for j in keep]
            tokens = tokens[torch.tensor(keep, device=tokens.device)]
        tokens = sample(model.step(tokens, cache, ids), temperature)
        steps += 1
        peak = max(peak, cache.memory_stats()["used_bytes"])
    seconds = time.perf_counter() - start
    return answers, {"seconds": seconds, "steps": steps, "peak_cache_bytes": peak}


def load(name: str, dtype: torch.dtype, device: str):
    """The model, its tokenizer and the tokens that end an answer."""
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from tokenizers import Tokenizer

    folder = Path(snapshot_download(name, allow_patterns=["*.json", "*.safetensors"]))
    raw = json.loads((folder / "config.json").read_text())
    if raw["model_type"] != "qwen3":
        raise SystemExit(f"This example reads Qwen3 models, not {raw['model_type']}")
    theta = raw.get("rope_theta") or raw["rope_parameters"]["rope_theta"]
    config = Config(raw["num_hidden_layers"], raw["num_attention_heads"],
                    raw["num_key_value_heads"], raw["head_dim"], theta, raw["rms_norm_eps"])
    weights = {}
    for file in sorted(folder.glob("*.safetensors")):
        weights |= {k: v.to(device, dtype) for k, v in load_file(file).items()}
    if raw.get("tie_word_embeddings"):
        weights.pop("lm_head.weight", None)
    end = raw["eos_token_id"]
    stop = frozenset(end if isinstance(end, list) else [end])
    return Qwen3(config, weights), Tokenizer.from_file(str(folder / "tokenizer.json")).compile(), stop


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--prompt", default="Prove that the square root of 2 is irrational.")
    parser.add_argument("--branches", type=int, default=64)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=1.0)
    args = parser.parse_args()
    model, tokenizer, stop = load(args.model, torch.bfloat16, "cuda")
    text = f"<|im_start|>user\n{args.prompt}<|im_end|>\n<|im_start|>assistant\n"
    prompt = torch.tensor(tokenizer.encode(text).ids, device="cuda")
    answers, stats = generate(model, prompt, args.branches, args.tokens, args.temperature, stop)
    print(tokenizer.decode_tokens(answers[0]))
    made = sum(map(len, answers))
    print(f"\n{args.branches} answers, {made} tokens in {stats['seconds']:.2f} s, "
          f"cache at most {stats['peak_cache_bytes'] / 2**20:.0f} MiB")


if __name__ == "__main__":
    main()
