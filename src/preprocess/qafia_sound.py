"""Label every ghazal with its qafia sound: the rhyme ending all its qafia words share.

Usage:  python src/preprocess/qafia_sound.py

The qafia is a sound repeated with a different word in each sher (bāzār, dīdār, ḳharīdār → "ār"),
so the control token should carry the sound, not one sher's word. Urdu script leaves short vowels
unwritten (ہمت، فرصت share only ت on paper), so the sound is read from the transliteration that our
dictionary gives each qafia word. The same dictionary reads generated couplets in form_metrics.py.

Sound = the longest ending, from a vowel on, shared by at least 80% of the ghazal's qafia words.
"""

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocess.extract_radif_qafia import extract, tokenize  # noqa: E402
from scanner.lexicon import Transliterator, load_transliterator, word_key  # noqa: E402

IN_PATH = Path("data/processed/ghazals_behr.jsonl")
OUT_PATH = Path("data/processed/qafia_sounds.json")
SAMPLE_PATH = Path("data/processed/sample_qafia_sounds.json")
SAMPLE_SIZE = 30

VOWELS = "aāiīuūeo"
# One odd word (an extraction slip, "class" among havās, kapās, gilās) must not erase the sound.
RHYME_MIN_SHARE = 0.8
# Spellings of one sound: the transliteration writes some long vowels doubled.
SAME_SOUND = [("aa", "ā"), ("ii", "ī"), ("uu", "ū")]
# A final ہ (nāla) rhymes with a final alif (jalā): both end in a spoken long a.
FINAL_A = "a"
# A final ؤ is transliterated two ways, which poets rhyme: jāo / ghāv, ḳhudāoñ / gāñv.
SAME_FINAL_SOUND = [("āñv", "āoñ"), ("āv", "āo")]
KEEP_CHARS =set("abcdefghijklmnopqrstuvwxyzāīūñḍṛṭḳġẓṣḥ")


def normalize_sound(en: str) -> str:
    """Lowercase letters only, one spelling per vowel, final a read as ā."""
    text = "".join(c for c in en.lower() if c in KEEP_CHARS)
    for old, new in SAME_SOUND:
        text = text.replace(old, new)
    if text.endswith(FINAL_A) and not text.endswith("ā"):
        text = text[:-1] + "ā"
    for old, new in SAME_FINAL_SOUND:
        if text.endswith(old):
            return text[: -len(old)] + new
    return text


def word_sound(transliterator: Transliterator, word: str) -> str | None:
    """Normalised transliteration of one Urdu word; None if the dictionary can't read it."""
    parts = transliterator.lookup(word_key(word))
    return normalize_sound("".join(parts)) if parts else None


def en_qafias(ghazal: dict) -> list[str] | None:
    """Qafia words as the dataset's transliteration reads them in context; None if it can't be aligned.

    The dictionary gives a word its most common reading, which is wrong for a rhyme: in its ghazal
    پن is pin (not pan), کھل is khil, and رو is rū. The radif is found again in the transliteration,
    and trusted only if it has as many words as the Urdu radif.
    """
    shers_en = ghazal.get("shers_en")
    if not shers_en or len(shers_en) != len(ghazal["shers_ur"]):
        return None
    second = [[w for w in (normalize_sound(t) for t in sher[1].split()) if w] for sher in shers_en]
    if any(len(s) == 0 for s in second):
        return None
    radif, qafias = extract(second)
    if len(radif) != len(tokenize(ghazal["radif"] or "")) or None in qafias:
        return None
    return qafias


def vowel_endings(word: str) -> set[str]:
    """Every ending of the word that starts at a vowel: ḳhanjar → {"anjar", "ar"}."""
    return {word[i:] for i, c in enumerate(word) if c in VOWELS}


def rhyme_ending(words: list[str]) -> str:
    """Longest vowel-initial ending shared by RHYME_MIN_SHARE of the words; "" if none is."""
    counts = Counter(e for w in words for e in vowel_endings(w))
    shared = [e for e, n in counts.items() if n >= RHYME_MIN_SHARE * len(words)]
    # Longest first; between equal lengths, the one more words share.
    return max(shared, key=lambda e: (len(e), counts[e]), default="")


def main() -> None:
    """Read labelled ghazals, write {ghazal id: {sound, per-sher reading}}, a sample and stats."""
    sys.stdout.reconfigure(encoding="utf-8")
    transliterator = load_transliterator()
    sounds: dict[str, dict] = {}
    sample, stats, endings = [], Counter(), Counter()
    with IN_PATH.open(encoding="utf-8") as f:
        for line in f:
            g = json.loads(line)
            if not g.get("behr_labelled") or not g["qafias"]:
                continue
            stats["ghazals"] += 1
            qafias = [q for q in g["qafias"] if q]
            read = en_qafias(g)   # one per sher, in sher order
            if read is not None:
                stats["read_from_transliteration"] += 1
            else:
                read = [word_sound(transliterator, q) if q else None for q in g["qafias"]]
            known = [r for r in read if r]
            stats["qafia_words"] += len(qafias)
            stats["qafia_words_unread"] += len(qafias) - len(known)
            if len(known) < 2:
                stats["no_sound_too_few_words"] += 1
                continue
            sound = rhyme_ending(known)
            if not sound:
                stats["no_sound_no_shared_vowel"] += 1
                continue
            sounds[g["id"]] = {"sound": sound, "read": read}
            endings[sound] += 1
            stats["qafia_words_off_sound"] += sum(not r.endswith(sound) for r in known)
            if len(sample) < SAMPLE_SIZE:
                sample.append({"qafias": qafias, "read_as": read, "sound": sound})

    OUT_PATH.write_text(json.dumps(sounds, ensure_ascii=False), encoding="utf-8")
    SAMPLE_PATH.write_text(json.dumps(sample, ensure_ascii=False, indent=1), encoding="utf-8")
    n = stats["ghazals"]
    print(f"behr-labelled ghazals: {n}")
    print(f"  qafia words read from the transliteration: {stats['read_from_transliteration']} ghazals, "
          f"the rest from the dictionary")
    print(f"  with a qafia sound:        {len(sounds)} ({len(sounds) / n:.1%})")
    print(f"  no shared vowel ending:    {stats['no_sound_no_shared_vowel']}")
    print(f"  fewer than 2 words read:   {stats['no_sound_too_few_words']}")
    print(f"  qafia words the dictionary can't read: {stats['qafia_words_unread']} of {stats['qafia_words']}")
    print(f"  qafia words not ending in their ghazal's sound: {stats['qafia_words_off_sound']}")
    print(f"  distinct sounds: {len(endings)}; most common: "
          + ", ".join(f"{s} {c}" for s, c in endings.most_common(12)))
    print(f"wrote {OUT_PATH} and {SAMPLE_PATH}")


if __name__ == "__main__":
    main()
