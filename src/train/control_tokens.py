"""Put the control tokens (<behr=M1>, <sep>, ...) on a model's spare reserved tokens when it has them.

Gemma's vocabulary is full (262,144 rows) but holds 6,229 unused reserved tokens (<unused0>...).
Giving each control token one of them avoids growing the embedding tables, which for Gemma 4 means
copying a 4.4 GiB per-layer table and would not fit next to the model in memory. Models without
reserved tokens (Qwen) keep the control tokens as added tokens, as before.

The text keeps our own names everywhere (data files, outputs, scorer); only the strings handed to
the tokenizer are swapped, and generated text is swapped back. The mapping is saved with the adapter.
"""
import json
from pathlib import Path

RESERVED = "<unused{}>"
MAP_FILE = "control_tokens.json"


def control_map(vocab: dict[str, int], special_tokens: list[str]) -> dict[str, str]:
    """Each control token -> the string the tokenizer sees (a reserved token if enough exist)."""
    reserved = [RESERVED.format(i) for i in range(len(special_tokens))]
    if all(token in vocab for token in reserved):
        return dict(zip(special_tokens, reserved))
    return {token: token for token in special_tokens}


def to_model_text(text: str, mapping: dict[str, str]) -> str:
    """Our control tokens -> the tokenizer's strings (longest first, so none replaces part of another)."""
    for ours in sorted(mapping, key=len, reverse=True):
        text = text.replace(ours, mapping[ours])
    return text


def from_model_text(text: str, mapping: dict[str, str]) -> str:
    """The tokenizer's strings -> our control tokens."""
    for ours, theirs in sorted(mapping.items(), key=lambda item: len(item[1]), reverse=True):
        text = text.replace(theirs, ours)
    return text


def save_map(mapping: dict[str, str], folder: Path) -> None:
    """Store the mapping next to the adapter."""
    (folder / MAP_FILE).write_text(json.dumps(mapping, ensure_ascii=False, indent=1), encoding="utf-8")


def load_map(folder: Path, special_tokens: list[str]) -> dict[str, str]:
    """The adapter's mapping; adapters trained before the mapping existed used the tokens as-is."""
    path = folder / MAP_FILE
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {token: token for token in special_tokens}
