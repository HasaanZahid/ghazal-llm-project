"""Pooling in fluency_metrics.fluency, with stand-in scorers so no model is downloaded."""
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eval.fluency_metrics import batches, fluency  # noqa: E402

COUPLETS = [
    ("دل ہی تو ہے نہ سنگ و خشت درد سے بھر نہ آئے کیوں", "روئیں گے ہم ہزار بار کوئی ہمیں ستائے کیوں"),
    ("ہزاروں خواہشیں ایسی کہ ہر خواہش پہ دم نکلے", "بہت نکلے مرے ارمان لیکن پھر بھی کم نکلے"),
]


class FakePerplexity:
    """Loss 2 per token on 10 tokens for the first couplet, loss 4 on 30 tokens for the second."""

    def losses(self, texts: list[str]) -> list[tuple[float, int]]:
        return [(20.0, 10) if "دل" in t else (120.0, 30) for t in texts]


class FakeLabse:
    """Misra 1 and misra 2 embeddings at 60 degrees for every couplet."""

    def embed(self, texts: list[str]) -> torch.Tensor:
        first = any(t == m1 for t in texts for m1, _ in COUPLETS)
        angle = 0.0 if first else math.pi / 3
        return torch.tensor([[math.cos(angle), math.sin(angle)]] * len(texts))


def test_perplexity_pools_tokens_and_median_uses_couplets():
    scores = fluency(COUPLETS, FakePerplexity(), FakeLabse())
    assert scores["perplexity"] == pytest.approx(math.exp(140 / 40))
    assert scores["perplexity_median"] == pytest.approx((math.exp(2) + math.exp(4)) / 2)


def test_labse_is_mean_cosine_of_the_two_misras():
    assert fluency(COUPLETS, FakePerplexity(), FakeLabse())["labse"] == pytest.approx(0.5)


def test_batches_keep_every_item_in_order():
    assert batches(list(range(5)), 2) == [[0, 1], [2, 3], [4]]
