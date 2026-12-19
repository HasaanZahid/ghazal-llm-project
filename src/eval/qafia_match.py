"""Qafia match: the couplet's qafia word rhymes with the ghazal's qafia sound, and is a new word.

A word rhymes if any reading of it seen in our data ends in the ghazal's sound (تو counts as
"tū" as well as "to"), the same "any reading fits" rule the meter check uses. It must not be
one of the example words the prompt gave, or the model would be copying, not rhyming.
The sound and examples for each test couplet come from the formatted test set.
"""
import json
import os
from pathlib import Path

from preprocess.qafia_sound import normalize_sound
from scanner.lexicon import Transliterator, word_key

TARGETS_PATH = Path("data/processed/formatted/s2/test.jsonl")


def load_qafia_targets(path: Path = TARGETS_PATH) -> dict[tuple[str, int], dict]:
    """{(ghazal id, sher): {"sound", "examples"}} for every test couplet."""
    targets = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            targets[(row["ghazal_id"], row["sher"])] = {
                "sound": row["qafia_sound"], "examples": row["qafia_examples"].split()}
    return targets


def shared_letters(examples: list[str]) -> str:
    """The Urdu letters every example word ends with (پتیاں، بولیاں → یاں)."""
    keys = [word_key(e)[::-1] for e in examples]
    return os.path.commonprefix(keys)[::-1] if keys else ""


def rhymes(word: str, sound: str, examples: list[str], translit: Transliterator) -> bool:
    """True if some reading of the Urdu word ends in the sound.

    A word the dictionary can't read is judged by spelling: it must end with the letters the
    example words share. Only then, since script hides short vowels (دل and گل share only ل).
    """
    readings = translit.all_readings(word_key(word))
    if not readings:
        ending = shared_letters(examples)
        return bool(ending) and word_key(word).endswith(ending)
    return any(normalize_sound(r).endswith(sound) for r in readings)


def qafia_ok(word: str | None, target: dict, translit: Transliterator) -> bool | None:
    """Rhymes and isn't a prompt example; None if the ghazal has no qafia sound to check."""
    if not target["sound"]:
        return None
    if word is None:
        return False
    if word_key(word) in {word_key(e) for e in target["examples"]}:
        return False
    return rhymes(word, target["sound"], target["examples"], translit)
