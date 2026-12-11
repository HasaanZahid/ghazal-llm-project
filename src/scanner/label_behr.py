"""Label every ghazal with its meter group and mark which couplets fit it.

A ghazal gets the group most of its misras fit, if that share reaches BEHR_MIN_SHARE.
Couplets whose two misras both fit are kept for training (COUPLET_REQUIRE_MATCH).
Misras are scanned from Rekhta's transliteration; ghazals without one are read through
the Urdu → transliteration dictionary instead.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import BEHR_MIN_SHARE, COUPLET_REQUIRE_MATCH  # noqa: E402
from scanner.lexicon import Transliterator, load_transliterator  # noqa: E402
from scanner.meters import (  # noqa: E402
    MeterMatcher, load_groups, load_meters, misra_groups, target_groups,
)
from scanner.self_check import majority_group  # noqa: E402

IN_PATH = Path("data/processed/ghazals_rq.jsonl")
OUT_PATH = Path("data/processed/ghazals_behr.jsonl")
REPORT_PATH = Path("results/behr_label_counts.json")   # numbers only
THRESHOLDS = (0.7, 0.8, 0.9, 1.0)
TOP_OTHER_GROUPS = 10


def scan_sher_pairs(ghazal: dict, matcher: MeterMatcher,
                    translit: Transliterator) -> tuple[list[list[set[str] | None]], str]:
    """Groups for both misras of every sher, and which text they were scanned from."""
    if ghazal["shers_en"]:
        return [[misra_groups(matcher, en) for en in sher] for sher in ghazal["shers_en"]], "en"
    shers = []
    for sher in ghazal["shers_ur"]:
        pair = []
        for ur in sher:
            en, _ = translit.transliterate(ur)
            pair.append(misra_groups(matcher, en) if en else None)
        shers.append(pair)
    return shers, "lexicon"


def main() -> None:
    """Label all ghazals, write them with their labels, and report counts per meter."""
    groups = load_groups(load_meters())
    matcher, translit = MeterMatcher(groups), load_transliterator()
    target_of = {g.id: target for target, g in target_groups(groups).items()}
    stats: Counter = Counter()
    labelled = []

    with IN_PATH.open(encoding="utf-8") as f:
        ghazals = [json.loads(line) for line in f]
    with OUT_PATH.open("w", encoding="utf-8") as out:
        for ghazal in ghazals:
            shers, source = scan_sher_pairs(ghazal, matcher, translit)
            rows = [(None, found) for sher in shers for found in sher]
            group, share = majority_group(rows)
            stats[f"source:{source}"] += 1
            stats["misras_unscannable"] += sum(found is None for _, found in rows)
            if group is None:
                stats["ghazals_no_scannable_misra"] += 1
            fits = [all(found is not None and group in found for found in sher) for sher in shers]
            labelled.append((group, share, fits))
            ghazal.update({"behr_group": group, "behr_share": round(share, 3),
                           "behr_target": target_of.get(group),
                           "behr_labelled": group is not None and share >= BEHR_MIN_SHARE,
                           "couplet_fits": fits, "scanned_from": source})
            out.write(json.dumps(ghazal, ensure_ascii=False) + "\n")

    # Kept ghazals and couplets per target at each threshold, so the 80% choice can be revisited.
    by_threshold = {}
    for t in THRESHOLDS:
        counts: dict[str, Counter] = defaultdict(Counter)
        for group, share, fits in labelled:
            if group is None or share < t:
                continue
            name = target_of.get(group, "other")
            counts[name]["ghazals"] += 1
            counts[name]["couplets_all"] += len(fits)
            counts[name]["couplets_kept"] += sum(fits) if COUPLET_REQUIRE_MATCH else len(fits)
        by_threshold[str(t)] = {k: dict(v) for k, v in sorted(counts.items())}
    other = Counter(g for g, s, _ in labelled if g and s >= BEHR_MIN_SHARE and g not in target_of)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps({"stats": stats, "by_threshold": by_threshold,
                                       "top_other_groups": other.most_common(TOP_OTHER_GROUPS)},
                                      indent=1), encoding="utf-8")

    print(f"ghazals: {len(ghazals)}   scanned from: en {stats['source:en']}, "
          f"lexicon {stats['source:lexicon']}   unscannable misras: {stats['misras_unscannable']}")
    print("ghazals / couplets kept (both misras fit) per target, by ghazal threshold:")
    names = ["M1", "M2", "M3", "M4", "M5", "other"]
    print(f"  {'share':>5s} " + " ".join(f"{n:>13s}" for n in names))
    for t, counts in by_threshold.items():
        cells = " ".join(f"{counts.get(n, {}).get('ghazals', 0):5d}/{counts.get(n, {}).get('couplets_kept', 0):<7d}"
                         for n in names)
        print(f"  {float(t):5.0%} {cells}")
    chosen = by_threshold[str(BEHR_MIN_SHARE)]
    print(f"couplets dropped by the couplet filter at {BEHR_MIN_SHARE:.0%}:")
    for n in names[:-1]:
        c = chosen.get(n, Counter())
        lost = c.get("couplets_all", 0) - c.get("couplets_kept", 0)
        print(f"  {n}: {lost} of {c.get('couplets_all', 0)}")
    print(f"most common non-target groups at {BEHR_MIN_SHARE:.0%}: "
          + ", ".join(f"{g} {n}" for g, n in other.most_common(5)))
    print(f"wrote {OUT_PATH} and {REPORT_PATH}")


if __name__ == "__main__":
    main()
