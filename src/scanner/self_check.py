"""Find scanner errors without hand labels: every Rekhta ghazal is in meter, so a misra that
does not fit its own ghazal's meter is (almost always) a scanner error."""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scanner.meters import MeterMatcher, load_matcher, misra_groups  # noqa: E402
from scanner.syllabify import clean_word  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
GHAZALS_PATH = ROOT / "data" / "processed" / "ghazals_rq.jsonl"
FAILURES_PATH = ROOT / "data" / "processed" / "self_check_failures.jsonl"
REPORT_PATH = ROOT / "data" / "processed" / "sample_self_check_report.json"

# A ghazal's meter is trusted when this share of its misras agree on one group;
# below it we can't tell scanner errors from a meter we don't know.
MAJORITY_MIN_SHARE = 0.6
MIN_MISRAS = 6              # shorter ghazals give too weak a majority
MIN_WORD_COUNT = 30         # ignore rare words in the blame table
TOP_WORDS = 150
SAMPLE_FAILURES = 300


def scan_ghazal(ghazal: dict, matcher: MeterMatcher) -> list[tuple[str, set[str] | None]]:
    """(misra, matched groups) for every misra; None when the misra can't be scanned."""
    rows = []
    for sher in ghazal["shers_en"] or []:
        for misra in sher:
            rows.append((misra, misra_groups(matcher, misra)))
    return rows


def majority_group(rows: list[tuple[str, set[str] | None]]) -> tuple[str | None, float]:
    """The group most misras fit, and the share of scannable misras that fit it."""
    scanned = [groups for _, groups in rows if groups is not None]
    counts = Counter(g for groups in scanned for g in sorted(groups))
    if not counts:
        return None, 0.0
    group, n = counts.most_common(1)[0]
    return group, n / len(scanned)


def words_of(misra: str) -> set[str]:
    """Cleaned words of a misra, for the blame table."""
    return {clean_word(w) for w in misra.split()} - {""}


def main() -> None:
    """Score every misra against its ghazal's majority meter and blame the words in failures."""
    sys.stdout.reconfigure(encoding="utf-8")
    matcher = load_matcher()
    stats = Counter()
    per_group: dict[str, Counter] = {}
    word_total, word_fail = Counter(), Counter()
    failures = []
    with open(GHAZALS_PATH, encoding="utf-8") as f:
        ghazals = [json.loads(line) for line in f]
    for ghazal in ghazals:
        rows = scan_ghazal(ghazal, matcher)
        stats["ghazals"] += 1
        if len(rows) < MIN_MISRAS:
            stats["ghazals_too_short"] += 1
            continue
        group, share = majority_group(rows)
        if group is None or share < MAJORITY_MIN_SHARE:
            stats["ghazals_no_clear_meter"] += 1
            continue
        stats["ghazals_used"] += 1
        counts = per_group.setdefault(group, Counter())
        counts["ghazals"] += 1
        for misra, groups in rows:
            if groups is None:
                stats["misras_unscannable"] += 1
                continue
            ok = group in groups
            stats["misras_fit" if ok else "misras_miss"] += 1
            counts["fit" if ok else "miss"] += 1
            for word in words_of(misra):
                word_total[word] += 1
                word_fail[word] += not ok
            if not ok:
                failures.append({"ghazal": ghazal["id"], "group": group, "en": misra})

    scored = stats["misras_fit"] + stats["misras_miss"]
    base_rate = stats["misras_miss"] / scored
    # Words that show up in failures far more often than the base rate point at a rule we miss.
    blame = sorted(
        ((w, word_fail[w] / word_total[w], word_total[w]) for w in word_total
         if word_total[w] >= MIN_WORD_COUNT),
        key=lambda t: t[1] * t[2] ** 0.5, reverse=True)[:TOP_WORDS]

    with open(FAILURES_PATH, "w", encoding="utf-8") as f:
        for row in failures:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    per_group_out = {g: {**c, "miss_rate": round(c["miss"] / (c["fit"] + c["miss"]), 3)}
                     for g, c in sorted(per_group.items(), key=lambda kv: -kv[1]["ghazals"])}
    report = {
        "stats": dict(stats),
        "miss_rate": round(base_rate, 4),
        "per_group": per_group_out,
        "blamed_words": [{"word": w, "fail_rate": round(r, 3), "count": n} for w, r, n in blame],
        "sample_failures": failures[:: max(1, len(failures) // SAMPLE_FAILURES)][:SAMPLE_FAILURES],
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"ghazals: {stats['ghazals']}  used: {stats['ghazals_used']}  "
          f"too short: {stats['ghazals_too_short']}  no clear meter: {stats['ghazals_no_clear_meter']}")
    print(f"misras scored: {scored}  fit own meter: {stats['misras_fit']}  "
          f"miss: {stats['misras_miss']} ({base_rate:.1%})  unscannable: {stats['misras_unscannable']}")
    print("largest groups (ghazals, miss rate):")
    for g, c in list(per_group_out.items())[:12]:
        print(f"  {g:28s} {c['ghazals']:5d}  {c['miss_rate']:.1%}")
    print(f"wrote {FAILURES_PATH.name} and {REPORT_PATH.name}")


if __name__ == "__main__":
    main()
