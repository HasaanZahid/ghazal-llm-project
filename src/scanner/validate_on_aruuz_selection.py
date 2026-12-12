"""Test scanners on aruuz.com's curated, meter-labelled poems.

Scanners scored against each poem's labelled meter (judged by our own meter groups):
  - dataset:  our scanner on the misra's Rekhta transliteration (only misras also in our data)
  - lexicon:  our scanner on a transliteration built by the Urdu → transliteration dictionary
  - nigar:    Aruuz Nigar, the offline port of aruuz.com's engine, reading the Urdu
  - either:   the metric's rule: in meter if the lexicon's readings or Aruuz Nigar fit

False pass: how often a misra fits a target meter (M1–M5) that is not its own, i.e. how
often the scanner would wrongly accept a line written in another meter.
"""
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scanner.aruuz_api import codes_to_syllables  # noqa: E402
from scanner.lexicon import load_transliterator  # noqa: E402
from scanner.syllabify import Syllable  # noqa: E402
from scanner.meters import (  # noqa: E402
    afail_to_feet, load_groups, load_meters, MeterMatcher, misra_groups, target_groups,
)

SELECTION_PATH = Path("data/processed/aruuz_selection.jsonl")
DATASET_PATH = Path("data/processed/ghazals_rq.jsonl")
NIGAR_CACHE_PATH = Path("data/processed/aruuz_nigar_cache.json")   # Aruuz Nigar is slow
ROWS_PATH = Path("data/processed/aruuz_selection_scores.jsonl")    # per misra, with text
OUT_PATH = Path("results/scanner_on_aruuz_selection.json")          # numbers only
EXCLUDED_TYPES = {"آزاد نظم", "رباعی"}  # free verse has no meter; rubai uses its own 24 meters
POEM_SHARE = 0.8                         # same ghazal-level vote as BEHR_MIN_SHARE
SCANNERS = ("dataset", "lexicon", "nigar", "either")

INVISIBLE = {"‌", "‍", "‎", "‏"}
SAME_LETTER = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ه": "ہ", "ۂ": "ہ", "ۀ": "ہ", "ة": "ہ"})


def normalize_urdu(text: str) -> str:
    """Comparison key: no diacritics, izafat marks, punctuation or spacing differences."""
    text = unicodedata.normalize("NFC", text).translate(SAME_LETTER).replace("ئے", "")
    kept = [ch for ch in text if ch not in INVISIBLE
            and not unicodedata.category(ch).startswith(("M", "P", "S"))]
    return re.sub(r"\s+", "", "".join(kept))


def dataset_transliterations() -> dict[str, str]:
    """Normalized Urdu misra → its transliteration, for every aligned misra in our dataset."""
    lookup = {}
    with DATASET_PATH.open(encoding="utf-8") as f:
        for line in f:
            g = json.loads(line)
            for sher_ur, sher_en in zip(g["shers_ur"], g["shers_en"] or []):
                for ur, en in zip(sher_ur, sher_en):
                    lookup[normalize_urdu(ur)] = en
    return lookup


def expected_groups(afail: str, groups) -> set[str] | None:
    """Our groups whose allowed patterns include the labelled afail; None if unmappable."""
    try:
        pattern = "".join(afail_to_feet(afail))
    except ValueError:
        return None  # a meter name instead of afail (e.g. بحرِ ہندی)
    return {g.id for g in groups if pattern in g.variants}


class NigarScanner:
    """Aruuz Nigar readings, cached on disk by misra text."""

    def __init__(self, matcher: MeterMatcher):
        """Load earlier results so only new misras are scanned."""
        self.matcher = matcher
        self.cache = (json.loads(NIGAR_CACHE_PATH.read_text(encoding="utf-8"))
                      if NIGAR_CACHE_PATH.exists() else {})
        self.recent: dict[str, list[list[Syllable]]] = {}   # readings, this run only

    def groups(self, misra: str) -> set[str]:
        """Groups that any of Aruuz Nigar's readings of the misra fit."""
        if misra not in self.cache:
            found: set[str] = set()
            for syllables in self.readings(misra):
                found |= self.matcher.matches(syllables)
            self.cache[misra] = sorted(found)
        return set(self.cache[misra])

    def readings(self, misra: str) -> list[list[Syllable]]:
        """Every scansion Aruuz Nigar offers for the misra, as our syllables.

        Kept in memory for the run (not on disk: readings are large), so scoring a misra's
        groups and then its similarity scans it once."""
        if misra not in self.recent:
            from aruuz.models import Lines
            from aruuz.scansion import Scansion
            scanner = Scansion()
            scanner.add_line(Lines(misra))
            self.recent[misra] = [codes_to_syllables(r.word_taqti) for r in scanner.scan_lines()]
        return self.recent[misra]

    def save(self) -> None:
        """Write the cache back."""
        NIGAR_CACHE_PATH.write_text(json.dumps(self.cache, ensure_ascii=False), encoding="utf-8")


def our_groups(matcher: MeterMatcher, en: str | None) -> set[str] | None:
    """Groups our scanner finds for a transliteration; None if there is none to scan."""
    return misra_groups(matcher, en) if en else None


def main() -> None:
    """Score every scanner per misra and per poem; write rows and a numbers-only summary."""
    sys.stdout.reconfigure(encoding="utf-8")  # skip reasons hold Urdu meter names
    groups = load_groups(load_meters())
    matcher = MeterMatcher(groups)
    dataset_en = dataset_transliterations()
    transliterator = load_transliterator()
    nigar = NigarScanner(matcher)
    targets = {g.id for g in target_groups(groups).values()}
    stats: Counter = Counter()
    per_meter: dict[str, Counter] = defaultdict(Counter)

    poems = [json.loads(line) for line in SELECTION_PATH.open(encoding="utf-8")]
    with ROWS_PATH.open("w", encoding="utf-8") as rows_out:
        for n, poem in enumerate(poems, 1):
            stats["poems"] += 1
            if poem["type"] in EXCLUDED_TYPES:
                stats[f"skip_type:{poem['type']}"] += 1
                continue
            expected = expected_groups(poem["afail"], groups)
            if expected is None or not expected:
                stats["skip_named_meter" if expected is None else "skip_not_in_catalogue"] += 1
                continue
            stats["poems_scored"] += 1
            votes: dict[str, list[bool]] = defaultdict(list)
            for misra in poem["misras"]:
                lexicon_en, unknown = transliterator.transliterate(misra)
                found = {"dataset": our_groups(matcher, dataset_en.get(normalize_urdu(misra))),
                         "lexicon": our_groups(matcher, lexicon_en),
                         "nigar": nigar.groups(misra)}
                found["either"] = (found["lexicon"] or set()) | found["nigar"]
                row = {"poem": poem["id"], "afail": poem["afail"], "misra": misra,
                       "lexicon_en": lexicon_en, "unknown_words": unknown}
                for scanner in SCANNERS:
                    if found[scanner] is None:
                        continue
                    hit = bool(found[scanner] & expected)
                    row[scanner] = hit
                    votes[scanner].append(hit)
                    stats[f"{scanner}:misras"] += 1
                    stats[f"{scanner}:correct"] += hit
                    wrong = targets - expected
                    stats[f"{scanner}:wrong_checks"] += len(wrong)
                    stats[f"{scanner}:false_pass"] += len(found[scanner] & wrong)
                    per_meter[poem["afail"]][f"{scanner}:misras"] += 1
                    per_meter[poem["afail"]][f"{scanner}:correct"] += hit
                stats["misras_scored"] += 1
                rows_out.write(json.dumps(row, ensure_ascii=False) + "\n")
            for scanner, hits in votes.items():
                stats[f"{scanner}:poems"] += 1
                stats[f"{scanner}:poems_correct"] += sum(hits) / len(hits) >= POEM_SHARE
            if n % 100 == 0:
                print(f"  {n}/{len(poems)} poems", flush=True)
                nigar.save()
    nigar.save()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps({"stats": stats, "per_meter": per_meter}, ensure_ascii=False,
                                   indent=1), encoding="utf-8")
    print({k: v for k, v in sorted(stats.items()) if ":" not in k or k.startswith("skip")})
    total = stats["misras_scored"]
    print(f"{'scanner':10s} {'covered':>16s} {'misras correct':>22s} {'poems correct':>20s} "
          f"{'false pass':>11s}")
    for s in SCANNERS:
        m, c = stats[f"{s}:misras"], stats[f"{s}:correct"]
        p, pc = stats[f"{s}:poems"], stats[f"{s}:poems_correct"]
        if m:
            fp = stats[f"{s}:false_pass"] / stats[f"{s}:wrong_checks"]
            print(f"{s:10s} {m:6d} ({m / total:5.1%}) {c:7d}/{m:<6d} = {c / m:5.1%} "
                  f"{pc:5d}/{p:<4d} = {pc / p:5.1%} {fp:10.2%}")
    print(f"wrote {OUT_PATH} (numbers) and {ROWS_PATH} (per misra)")


if __name__ == "__main__":
    main()
