"""Urdu word → transliteration dictionary, learned from our aligned misras.

It lets the transliteration-based scanner read Urdu-only text (such as generated
couplets): each Urdu word gets its most common spelling, and izafat that is spoken
but not written is restored from word pairs that carry it in the training data.
"""
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scanner.izafat import (  # noqa: E402
    HE_HAMZA, YE_HAMZA_BARREE, ZER, HAMZA_ABOVE, en_words, without_izafat,
)

DATASET_PATH = Path("data/processed/ghazals_rq.jsonl")
LEXICON_PATH = Path("data/processed/lexicon.json")
MIN_PAIR_COUNT = 2         # an izafat pair must be seen this often before it is restored
IZAFAT_PAIR_SHARE = 0.5    # ...and carry izafat in more than half of its uses
MIN_READING_COUNT = 2      # a word's other reading must be seen this often (one sighting may be a slip)
MIN_READING_SHARE = 0.02   # ...and in this share of its uses (تو read "zāhir" is a misalignment)


def is_urdu_char(ch: str) -> bool:
    """Arabic-script character: some transliterations leave a word in Urdu script."""
    return "؀" <= ch <= "ۿ"

INVISIBLE = {"\u200b", "\u200c", "\u200d", "\u200e", "\u200f", "\ufeff"}
SAME_LETTER = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ه": "ہ", "ۀ": "ۂ", "ة": "ہ",
                             "ۓ": "ئے"})
CONJUNCTION_UR, CONJUNCTION_EN = "و", "o"
IZAFAT_YE_HAMZA = "ئ"      # خوبئ: izafat after ی written as a bare hamza-ye (خوبیِ)

# Fallbacks for words the dictionary lacks, tried in order of confidence.
# Spelling variants Urdu writers use interchangeably (لکھیے/لکھئے, انھیں/انہیں, گذر/گزر).
SPELLING_SWAPS = [("یے", "ئے"), ("ئے", "یے"), ("ھ", "ہ"), ("ہ", "ھ"), ("ذ", "ز"),
                  ("و", "ؤ"), ("ؤ", "و"), ("ئی", "ی"), ("ی", "ئی")]
# Inflection endings added to a known stem that ends in a consonant (پیٹ → پیٹوں).
SUFFIXES = [("یاں", "iyāñ"), ("یوں", "iyoñ"), ("وں", "oñ"), ("یں", "eñ"), ("اں", "āñ"),
            ("ی", "ī"), ("ے", "e"), ("ا", "ā")]
EN_VOWELS = "aāiīuūeoñ"
MIN_PART = 2               # both halves of a split compound must have this many letters


def word_key(word: str) -> str:
    """Dictionary key: unified letters, no diacritics, punctuation or invisible marks."""
    word = unicodedata.normalize("NFC", word).translate(SAME_LETTER)
    kept = [ch for ch in word if ch not in INVISIBLE
            and not unicodedata.category(ch).startswith(("M", "P", "S"))]
    return "".join(kept)


def split_izafat(word: str, lexicon: dict) -> tuple[str, bool]:
    """(dictionary key, written izafat?) for an Urdu word as it appears in a misra."""
    word = unicodedata.normalize("NFC", word).translate(SAME_LETTER)
    if word.endswith(IZAFAT_YE_HAMZA):
        return word_key(word[:-1] + "ی"), True
    marked = word.endswith((ZER, HE_HAMZA, HAMZA_ABOVE)) or (
        word.endswith(YE_HAMZA_BARREE) and word_key(word) not in lexicon)  # جائے is a verb
    return word_key(without_izafat(word) if marked else word), marked


def build_lexicon() -> dict:
    """Count spellings per Urdu word and izafat per word pair over all aligned misras."""
    spellings: dict[str, Counter] = defaultdict(Counter)
    pairs: dict[str, Counter] = defaultdict(Counter)
    stats: Counter = Counter()
    with DATASET_PATH.open(encoding="utf-8") as f:
        for line in f:
            g = json.loads(line)
            for sher_ur, sher_en in zip(g["shers_ur"], g["shers_en"] or []):
                for ur, en in zip(sher_ur, sher_en):
                    stats["misras"] += 1
                    ur_words, en_tokens = ur.split(), en_words(en)
                    if len(ur_words) != len(en_tokens):
                        stats["skip_unaligned"] += 1
                        continue
                    stats["aligned"] += 1
                    keys = []
                    for ur_word, (en_word, izafat) in zip(ur_words, en_tokens):
                        key = word_key(without_izafat(ur_word) if izafat else ur_word)
                        spellings[key][en_word] += 1
                        keys.append((key, izafat))
                    for (k1, izafat), (k2, _) in zip(keys, keys[1:]):
                        pairs[f"{k1} {k2}"][izafat] += 1
    izafat_pairs = sorted(p for p, c in pairs.items()
                          if c[True] >= MIN_PAIR_COUNT and c[True] / sum(c.values()) > IZAFAT_PAIR_SHARE)
    words = {k: c.most_common(1)[0][0] for k, c in spellings.items() if k}
    # Other readings seen often enough to be real (پن: pan and pin), for the qafia check only.
    readings = {k: [en for en, n in c.most_common()
                    if n >= MIN_READING_COUNT and n >= MIN_READING_SHARE * sum(c.values())
                    and not any(is_urdu_char(ch) for ch in en)]
                for k, c in spellings.items() if k}
    readings = {k: r for k, r in readings.items() if len(r) > 1}
    stats["words"], stats["izafat_pairs"] = len(words), len(izafat_pairs)
    stats["words_with_other_readings"] = len(readings)
    return {"words": words, "readings": readings, "izafat_pairs": izafat_pairs, "stats": dict(stats)}


class Transliterator:
    """Turn an Urdu misra into a transliteration the scanner can read."""

    def __init__(self, lexicon: dict):
        """Index the dictionary and the izafat pairs."""
        self.words = lexicon["words"]
        self.readings = lexicon.get("readings", {})
        self.izafat_pairs = set(lexicon["izafat_pairs"])

    def all_readings(self, key: str) -> list[str]:
        """Every reading of a word seen in the data, most common first; [] if unknown."""
        if key in self.readings:
            return self.readings[key]
        parts = self.lookup(key)
        return ["".join(parts)] if parts else []

    def lookup(self, key: str) -> list[str] | None:
        """Transliteration of a word as one or more parts; None if no fallback finds it."""
        if key in self.words:
            return [self.words[key]]
        for old, new in SPELLING_SWAPS:
            variant = key.replace(old, new)
            if old in key and variant in self.words:
                return [self.words[variant]]
        for ending, en_ending in SUFFIXES:
            stem = key[: -len(ending)]
            stem_en = self.words.get(stem) if key.endswith(ending) else None
            if stem_en and stem_en[-1] not in EN_VOWELS:
                return [stem_en + en_ending]
        # A compound or two words written without a space (بدتر، ہوکر): longest first part wins.
        for cut in range(len(key) - MIN_PART, MIN_PART - 1, -1):
            first, second = key[:cut], key[cut:]
            if first in self.words and second in self.words:
                return [self.words[first], self.words[second]]
        return None

    def transliterate(self, misra: str) -> tuple[str | None, list[str]]:
        """(transliteration, unknown words); None if any word can't be transliterated."""
        parts = [split_izafat(w, self.words) for w in misra.split()]
        parts = [(k, izafat) for k, izafat in parts if k]
        found = [self.lookup(k) for k, _ in parts]
        unknown = [k for (k, _), en in zip(parts, found) if en is None]
        if unknown:
            return None, unknown
        tokens = []
        for i, ((key, izafat), en_parts) in enumerate(zip(parts, found)):
            following = parts[i + 1][0] if i + 1 < len(parts) else None
            if not izafat and following and f"{key} {following}" in self.izafat_pairs:
                izafat = True  # spoken izafat the Urdu leaves unwritten (دل ناداں)
            tokens += [(en, False) for en in en_parts[:-1]]
            tokens.append((en_parts[-1], izafat and following is not None))
        return join_tokens(tokens), []


def join_tokens(tokens: list[tuple[str, bool]]) -> str:
    """Join words, linking izafat (dil-e-nādāñ) and the conjunction o (dar-o-dīvār)."""
    out: list[str] = []
    link_next = False
    for en, izafat in tokens:
        if en == CONJUNCTION_EN and out:
            out[-1] += "-o"
            link_next = True
            continue
        if link_next:
            out[-1] += "-" + en
        else:
            out.append(en)
        link_next = izafat
        if izafat:
            out[-1] += "-e"
    text = " ".join(out)
    return re.sub(r"-(e|o)$", "", text)  # a trailing link has nothing to attach to


def load_transliterator() -> Transliterator:
    """Transliterator from the saved dictionary (run this module once to build it)."""
    return Transliterator(json.loads(LEXICON_PATH.read_text(encoding="utf-8")))


def main() -> None:
    """Build the dictionary from the dataset, save it and print a summary."""
    lexicon = build_lexicon()
    LEXICON_PATH.write_text(json.dumps(lexicon, ensure_ascii=False), encoding="utf-8")
    for key, value in lexicon["stats"].items():
        print(f"{key:16s} {value}")
    print(f"wrote {LEXICON_PATH}")


if __name__ == "__main__":
    main()
