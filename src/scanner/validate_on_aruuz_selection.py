"""Test scanners on aruuz.com's curated, meter-labelled poems.

Two scanners are scored against each poem's labelled meter:
  - ours: needs the transliteration, so only misras also found in our dataset are scored;
  - Aruuz Nigar (offline port of aruuz.com): reads the Urdu directly. It shares aruuz.com's
    rules, so its score is a consistency check, not an independent one.
"""
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scanner.aruuz_api import codes_to_syllables  # noqa: E402
from scanner.meters import afail_to_feet, load_groups, load_meters, MeterMatcher  # noqa: E402
from scanner.syllabify import scan_misra  # noqa: E402

SELECTION_PATH = Path("data/processed/aruuz_selection.jsonl")
DATASET_PATH = Path("data/processed/ghazals_rq.jsonl")
OUT_PATH = Path("results/scanner_on_aruuz_selection.json")
EXCLUDED_TYPES = {"آزاد نظم", "رباعی"}  # free verse has no meter; rubai uses its own 24 meters
POEM_SHARE = 0.8                         # same ghazal-level vote as BEHR_MIN_SHARE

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


def aruuz_nigar_groups(matcher: MeterMatcher, misra: str) -> set[str]:
    """Groups that any of Aruuz Nigar's readings of the misra fit."""
    from aruuz.models import Lines
    from aruuz.scansion import Scansion
    scanner = Scansion()
    scanner.add_line(Lines(misra))
    found: set[str] = set()
    for result in scanner.scan_lines():
        found |= matcher.matches(codes_to_syllables(result.word_taqti))
    return found


def main() -> None:
    """Score both scanners per misra and per poem; write results and print a summary."""
    groups = load_groups(load_meters())
    matcher = MeterMatcher(groups)
    transliteration = dataset_transliterations()
    stats: Counter = Counter()
    per_meter: dict[str, Counter] = defaultdict(Counter)
    rows = []

    poems = [json.loads(line) for line in SELECTION_PATH.open(encoding="utf-8")]
    for n, poem in enumerate(poems, 1):
        stats["poems"] += 1
        if poem["type"] in EXCLUDED_TYPES:
            stats[f"skip_type:{poem['type']}"] += 1
            continue
        expected = expected_groups(poem["afail"], groups)
        if expected is None:
            stats["skip_named_meter"] += 1
            continue
        if not expected:
            stats["skip_meter_not_in_catalogue"] += 1
            continue
        stats["poems_scored"] += 1
        votes = {"ours": [], "nigar": []}
        for misra in poem["misras"]:
            row = {"poem": poem["id"], "afail": poem["afail"], "misra": misra}
            en = transliteration.get(normalize_urdu(misra))
            if en is not None and (syllables := scan_misra(en)) is not None:
                row["ours"] = bool(matcher.matches(syllables) & expected)
                votes["ours"].append(row["ours"])
            row["nigar"] = bool(aruuz_nigar_groups(matcher, misra) & expected)
            votes["nigar"].append(row["nigar"])
            for scanner in ("ours", "nigar"):
                if scanner in row:
                    stats[f"{scanner}:misras"] += 1
                    stats[f"{scanner}:correct"] += row[scanner]
                    per_meter[poem["afail"]][f"{scanner}:misras"] += 1
                    per_meter[poem["afail"]][f"{scanner}:correct"] += row[scanner]
            rows.append(row)
        for scanner, hits in votes.items():
            if hits:
                stats[f"{scanner}:poems"] += 1
                stats[f"{scanner}:poems_correct"] += sum(hits) / len(hits) >= POEM_SHARE
        if n % 50 == 0:
            print(f"  {n}/{len(poems)} poems", flush=True)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps({"stats": stats, "per_meter": per_meter, "rows": rows},
                                   ensure_ascii=False, indent=1), encoding="utf-8")
    print({k: v for k, v in sorted(stats.items()) if ":" not in k or k.startswith("skip")})
    for scanner, label in (("ours", "our scanner (dataset matches only)"),
                           ("nigar", "Aruuz Nigar (all misras)")):
        m, c = stats[f"{scanner}:misras"], stats[f"{scanner}:correct"]
        p, pc = stats[f"{scanner}:poems"], stats[f"{scanner}:poems_correct"]
        if m:
            print(f"{label}: misras {c}/{m} = {c / m:.1%}   poems (>= {POEM_SHARE:.0%} of misras) "
                  f"{pc}/{p} = {pc / p:.1%}")
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
