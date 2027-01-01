"""The example model, small and with random weights, on the CPU."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from sample_many import Config, Qwen3, generate

VOCAB, WIDTH = 50, 24
CONFIG = Config(layers=2, heads=4, kv_heads=2, head_dim=8, theta=1e4, eps=1e-6)


@pytest.fixture
def model() -> Qwen3:
    torch.manual_seed(0)
    c = CONFIG
    w = {"model.embed_tokens.weight": torch.randn(VOCAB, WIDTH), "model.norm.weight": torch.ones(WIDTH),
         "lm_head.weight": torch.randn(VOCAB, WIDTH) / 4}
    for i in range(c.layers):
        at = f"model.layers.{i}."
        for p, heads in (("q", c.heads), ("k", c.kv_heads), ("v", c.kv_heads)):
            w[f"{at}self_attn.{p}_proj.weight"] = torch.randn(heads * c.head_dim, WIDTH) / 5
        w[at + "self_attn.o_proj.weight"] = torch.randn(WIDTH, c.heads * c.head_dim) / 5
        w[at + "self_attn.q_norm.weight"] = w[at + "self_attn.k_norm.weight"] = torch.ones(c.head_dim)
        w[at + "input_layernorm.weight"] = w[at + "post_attention_layernorm.weight"] = torch.ones(WIDTH)
        for p in ("gate", "up"):
            w[f"{at}mlp.{p}_proj.weight"] = torch.randn(48, WIDTH) / 5
        w[at + "mlp.down_proj.weight"] = torch.randn(WIDTH, 48) / 7
    return Qwen3(c, w)


def without_cache(model: Qwen3, tokens: list[int]) -> torch.Tensor:
    """Logits after every token, from the whole text at once."""

    def attend(layer, q, k, v):
        q, k, v = (x.transpose(0, 1)[None] for x in (q, k, v))
        k, v = (x.repeat_interleave(2, dim=1) for x in (k, v))
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)[0].transpose(0, 1)

    return model.logits(model.run(torch.tensor(tokens), torch.arange(len(tokens)), attend))


def test_every_branch_says_what_it_would_say_alone(model) -> None:
    prompt = torch.randint(VOCAB, (37,))
    seen = []
    step = model.step

    def spy(tokens, cache, ids):
        seen.append((list(ids), step(tokens, cache, ids)))
        return seen[-1][1]

    model.step = spy
    torch.manual_seed(1)
    # Two tokens end an answer, so the branches do not all live to the end.
    answers, stats = generate(model, prompt, 6, 24, stop=frozenset({3, 4}),
                              block_size=4, dtype=torch.float32)
    assert len({tuple(a) for a in answers}) == 6
    assert len(seen[-1][0]) < 6, "no branch stopped early: the test has lost its point"
    assert stats["steps"] == len(seen)
    first = seen[0][0]
    for number, (ids, logits) in enumerate(seen):
        for row, branch in enumerate(ids):
            text = prompt.tolist() + answers[first.index(branch)][: number + 1]
            torch.testing.assert_close(logits[row], without_cache(model, text)[-1], rtol=1e-3, atol=1e-3)
