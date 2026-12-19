"""Control-token rows start at the mean of the existing rows."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import train.embeddings as embeddings  # noqa: E402


class TinyModel(torch.nn.Module):
    """An embedding table with spare rows, like Qwen's padded vocabulary."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(6, 2)
        with torch.no_grad():
            self.embed.weight[:] = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0], [9, 9], [9, 9]])

    def get_input_embeddings(self) -> torch.nn.Embedding:
        return self.embed


def test_mean_is_the_same_in_chunks(monkeypatch):
    weight = torch.arange(20, dtype=torch.float16).reshape(10, 2)
    monkeypatch.setattr(embeddings, "MEAN_CHUNK_ROWS", 3)
    assert torch.allclose(embeddings.mean_of_rows(weight, 10), weight.float().mean(dim=0))


def test_new_rows_get_the_mean_of_the_rows_before_them():
    model = TinyModel()
    embeddings.add_token_rows(model, vocab_size=6, new_ids=[4, 5])
    expected = torch.tensor([4.0, 5.0])
    assert torch.equal(model.embed.weight[4], expected) and torch.equal(model.embed.weight[5], expected)
    assert torch.equal(model.embed.weight[0], torch.tensor([1.0, 2.0]))
