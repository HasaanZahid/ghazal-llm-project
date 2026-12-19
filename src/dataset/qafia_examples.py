"""The qafia control value: rhyme words from other shers of the same ghazal.

A qafia is a sound each sher repeats with a new word (دیدار، بازار، خریدار), so the prompt gives the
model words that rhyme and it must write another. Examples come from other shers only, never the
couplet's own word, and only words that end in the ghazal's sound (src/preprocess/qafia_sound.py).
"""
import json
import random
from pathlib import Path

GHAZALS_PATH = Path("data/processed/ghazals_behr.jsonl")
SOUNDS_PATH = Path("data/processed/qafia_sounds.json")
N_EXAMPLES = 2


def load_ghazal_qafias(ghazal_ids: set[str]) -> dict[str, list[str | None]]:
    """Every sher's qafia word, for the given ghazals."""
    qafias = {}
    with GHAZALS_PATH.open(encoding="utf-8") as f:
        for line in f:
            g = json.loads(line)
            if g["id"] in ghazal_ids:
                qafias[g["id"]] = g["qafias"]
    return qafias


def load_sounds() -> dict[str, dict]:
    """{ghazal id: {"sound": ending, "read": per-sher transliteration}} from qafia_sound.py."""
    return json.loads(SOUNDS_PATH.read_text(encoding="utf-8"))


def fits_sound(sher: int, sound_info: dict | None) -> bool:
    """False only if this sher's qafia word was read and doesn't end in the ghazal's sound."""
    if sound_info is None:
        return True
    read = sound_info["read"][sher]
    return read is None or read.endswith(sound_info["sound"])


def pick_examples(ghazal_id: str, sher: int, qafias: list[str | None], sound_info: dict | None) -> list[str]:
    """Up to N_EXAMPLES rhyme words from the ghazal's other shers; none if it has no sound."""
    if sound_info is None:
        return []
    own = qafias[sher]
    candidates = []
    for i, (word, read) in enumerate(zip(qafias, sound_info["read"])):
        if i == sher or not word or word == own or word in candidates:
            continue
        if read and read.endswith(sound_info["sound"]):
            candidates.append(word)
    # Seeded per couplet, so every system and every rebuild gets the same examples.
    rng = random.Random(f"{ghazal_id}:{sher}")
    return rng.sample(candidates, min(N_EXAMPLES, len(candidates)))
