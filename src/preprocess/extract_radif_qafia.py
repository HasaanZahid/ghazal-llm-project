"""Label every ghazal with its radif (shared refrain) and one qafia (rhyme word) per sher."""
import json
import random
import unicodedata
from collections import Counter

IN_PATH = "data/processed/ghazals.jsonl"
OUT_PATH = "data/processed/ghazals_rq.jsonl"
SAMPLE_PATH = "data/processed/sample_radif_qafia.json"
SAMPLE_SIZE = 30
SEED = 42
MIN_SHERS = 2            # a radif can't be inferred from a single second misra
NEAR_RADIF_SHARE = 0.8   # diagnostic only: "almost" shared final word
TOP_RADIFS = 15

# Invisible characters that differ between otherwise identical words.
INVISIBLE = {"‌", "‍", "‎", "‏"}


def normalize_word(word: str) -> str:
    """Comparison key for a word: drop punctuation, diacritics and invisible marks."""
    kept = []
    for ch in unicodedata.normalize("NFC", word):
        cat = unicodedata.category(ch)
        # Diacritics (zer, zabar, ...) are written inconsistently, so they must not block a match.
        if ch in INVISIBLE or cat.startswith("P") or cat in ("Mn", "Sm", "So"):
            continue
        kept.append(ch)
    return "".join(kept)


def tokenize(misra: str) -> list[str]:
    """Split a misra into normalized words, dropping words that were only punctuation."""
    words = (normalize_word(w) for w in misra.split())
    return [w for w in words if w]


def common_suffix(token_lists: list[list[str]]) -> list[str]:
    """Longest run of final words shared by every list."""
    suffix: list[str] = []
    shortest = min(len(t) for t in token_lists)
    for i in range(1, shortest + 1):
        word = token_lists[0][-i]
        if any(t[-i] != word for t in token_lists):
            break
        suffix.insert(0, word)
    return suffix


def extract(second_misras: list[list[str]]) -> tuple[list[str], list[str | None]]:
    """Return (radif words, qafia per sher); qafia is None if the radif fills the misra."""
    radif = common_suffix(second_misras)
    # Every sher needs a word left for the qafia, so the radif can't swallow a whole misra.
    while radif and any(len(t) <= len(radif) for t in second_misras):
        radif = radif[1:]
    n = len(radif)
    qafias = [t[-n - 1] if len(t) > n else None for t in second_misras]
    return radif, qafias


def has_near_radif(second_misras: list[list[str]]) -> bool:
    """True if most (but not all) second misras end in the same word."""
    last_words = Counter(t[-1] for t in second_misras if t)
    _, count = last_words.most_common(1)[0]
    return count >= NEAR_RADIF_SHARE * len(second_misras)


def main() -> None:
    """Read parsed ghazals, add radif/qafia fields, write output, sample and stats."""
    stats: Counter = Counter()
    radif_lengths: Counter = Counter()
    radif_counts: Counter = Counter()
    labelled = []

    with open(IN_PATH, encoding="utf-8") as f:
        ghazals = [json.loads(line) for line in f]

    for g in ghazals:
        stats["ghazals_in"] += 1
        second = [tokenize(sher[1]) for sher in g["shers_ur"]]
        if len(second) < MIN_SHERS:
            stats["skip_too_few_shers"] += 1
            g["radif"], g["qafias"] = None, None
        else:
            radif_words, qafias = extract(second)
            g["radif"] = " ".join(radif_words)
            g["qafias"] = qafias
            radif_lengths[len(radif_words)] += 1
            if radif_words:
                stats["with_radif"] += 1
                radif_counts[g["radif"]] += 1
            else:
                stats["ghair_muraddaf"] += 1
                if has_near_radif(second):
                    stats["ghair_muraddaf_but_near_radif"] += 1
            stats["shers_missing_qafia"] += sum(q is None for q in qafias)
            stats["shers_labelled"] += len(qafias)
        labelled.append(g)

    with open(OUT_PATH, "w", encoding="utf-8") as out:
        for g in labelled:
            out.write(json.dumps(g, ensure_ascii=False) + "\n")

    # Urdu prints badly in the Windows terminal, so the hand-check sample goes to a file.
    random.seed(SEED)
    sample = random.sample([g for g in labelled if g["radif"] is not None], SAMPLE_SIZE)
    sample_out = [
        {"id": g["id"], "radif": g["radif"],
         "shers": [{"misra_2": s[1], "qafia": q} for s, q in zip(g["shers_ur"], g["qafias"])]}
        for g in sample
    ]
    top_out = [{"radif": r, "ghazals": n} for r, n in radif_counts.most_common(TOP_RADIFS)]
    with open(SAMPLE_PATH, "w", encoding="utf-8") as f:
        json.dump({"top_radifs": top_out, "sample": sample_out}, f, ensure_ascii=False, indent=1)

    for key, value in stats.items():
        print(f"{key:32s} {value}")
    print("radif length in words:", sorted(radif_lengths.items()))
    print("distinct radifs:", len(radif_counts))
    print(f"wrote {OUT_PATH} and {SAMPLE_PATH}")


if __name__ == "__main__":
    main()
