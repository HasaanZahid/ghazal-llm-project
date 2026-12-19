"""Tokens blocked while sampling: everything markup-shaped except our own control tokens."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from generate.generate_local import banned_token_ids  # noqa: E402


class FakeTokenizer:
    """A few entries of Gemma's vocabulary, with two reserved tokens holding <sep> and <end>."""

    vocab = {"<pad>": 0, "<bos>": 2, "<mask>": 4, "[multimodal]": 5, "<unused0>": 6, "<unused1>": 7,
             "<unused2>": 8, "▁غزل": 9, "▁[": 10, "<": 11, "▁دل": 12}
    all_special_ids = [0, 2, 4]

    def get_vocab(self) -> dict[str, int]:
        return self.vocab

    def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]:
        return [self.vocab[t] for t in tokens]


def test_blocks_special_reserved_and_unflagged_markup_but_not_our_tokens_or_words():
    mapping = {"<sep>": "<unused0>", "<end>": "<unused1>"}
    assert banned_token_ids(FakeTokenizer(), mapping) == [0, 2, 4, 5, 8]
