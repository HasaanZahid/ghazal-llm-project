"""Score every scanner on the gold set once the review answers are in.

Truth per item: the reviewer's answer where the item was reviewed; otherwise the verdict
the metric and aruuz.com agree on. The spot-check shows how far that agreement can be
trusted: if the reviewer overturns agreed items, the unreviewed ones are suspect too.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

GOLD_DIR = Path("data/gold")
KEY_PATH = GOLD_DIR / "gold_key.json"
VERDICTS_PATH = GOLD_DIR / "gold_verdicts.json"
REVIEW_IDS_PATH = GOLD_DIR / "gold_review_ids.json"
ANSWERS_PATH = GOLD_DIR / "gold_answers.json"
OUT_PATH = Path("results/scanner_on_gold.json")
VERDICTS = ("ours_en", "ours_ur", "ours_plain", "aruuz")
TARGET_ACCURACY = 0.9   # CLAUDE.md: the scanner must reach this before it is a metric


def truth_labels(key: dict, verdicts: dict, reasons: dict, answers: dict,
                 stats: Counter) -> dict[str, bool]:
    """True answer per item; unsure or unanswered review items are left out."""
    truth = {}
    for item_id in key:
        if item_id in reasons:
            answer = answers.get(item_id, {}).get("answer")
            if answer not in ("yes", "no"):
                stats[f"excluded_{answer or 'unanswered'}"] += 1
                continue
            truth[item_id] = answer == "yes"
            if reasons[item_id] == "spot_check":
                stats["spot_checked"] += 1
                stats["spot_check_overturned"] += truth[item_id] != verdicts[item_id]["aruuz"]
        else:
            truth[item_id] = verdicts[item_id]["aruuz"]  # metric and aruuz.com agree here
    return truth


def main() -> None:
    """Compute accuracy per scanner, overall and per target meter, and save the numbers."""
    if not ANSWERS_PATH.exists():
        sys.exit(f"{ANSWERS_PATH} not found: review data/gold/gold_review.html and download it")
    key = json.loads(KEY_PATH.read_text(encoding="utf-8"))
    verdicts = json.loads(VERDICTS_PATH.read_text(encoding="utf-8"))
    reasons = json.loads(REVIEW_IDS_PATH.read_text(encoding="utf-8"))
    answers = json.loads(ANSWERS_PATH.read_text(encoding="utf-8"))["answers"]
    stats: Counter = Counter()
    truth = truth_labels(key, verdicts, reasons, answers, stats)

    per_target: dict[str, Counter] = defaultdict(Counter)
    for item_id, is_in_meter in truth.items():
        k = key[item_id]
        stats["scored"] += 1
        stats["decoy_judged_in_meter"] += k["kind"] == "decoy" and is_in_meter
        for name in VERDICTS:
            right = verdicts[item_id][name] == is_in_meter
            stats[f"{name}:correct"] += right
            per_target[k["target"]][f"{name}:correct"] += right
        per_target[k["target"]]["n"] += 1

    n = stats["scored"]
    accuracy = {name: stats[f"{name}:correct"] / n for name in VERDICTS}
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps({"stats": stats, "accuracy": accuracy,
                                    "per_target": per_target}, indent=1), encoding="utf-8")

    print(f"items scored: {n}   left out: "
          f"{ {k: v for k, v in stats.items() if k.startswith('excluded')} }")
    print(f"spot-check: {stats['spot_check_overturned']}/{stats['spot_checked']} agreed items "
          f"overturned by the reviewer   decoys judged in meter: {stats['decoy_judged_in_meter']}")
    print(f"{'scanner':11s} {'all':>7s} " + " ".join(f"{t:>6s}" for t in sorted(per_target)))
    for name in VERDICTS:
        cells = " ".join(f"{c[f'{name}:correct'] / c['n']:6.1%}"
                         for _, c in sorted(per_target.items()))
        flag = "  ok" if accuracy[name] >= TARGET_ACCURACY else "  below 90%"
        print(f"{name:11s} {accuracy[name]:7.1%} {cells}{flag}")
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
