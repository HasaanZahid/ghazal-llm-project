"""Pick 200 misras for the gold set (40 per target meter) and write them with a hidden key.

Per target: random misras from ghazals confidently in that meter (true answer almost
always "yes") and decoys from another target meter shown with this one ("no"). Items are
picked without looking at the misra's own scan, so the sample doesn't favour the scanner.
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import BEHR_MIN_SHARE  # noqa: E402
from scanner.meters import (  # noqa: E402
    MeterGroup, MeterMatcher, load_groups, load_meters, misra_groups, target_groups,
)
from scanner.izafat import add_izafat  # noqa: E402

IN_PATH = Path("data/processed/ghazals_rq.jsonl")
GOLD_DIR = Path("data/gold")
ITEMS_PATH = GOLD_DIR / "gold_items.json"
KEY_PATH = GOLD_DIR / "gold_key.json"        # which items are decoys: never shown in the page
SEED = 42

IN_METER_PER_GROUP = 32     # random misras from ghazals in the group
DECOYS_PER_GROUP = 8        # misras from another target's ghazals, shown with this group
DECOY_GHAZAL_SHARE = 1.0    # decoys come only from ghazals where every misra fits their group


def ghazal_majority(misra_matches: list[set[str]]) -> tuple[str | None, float]:
    """The group most misras of a ghazal fit, and the share of misras that fit it."""
    # Sorted, because set order changes between runs and would break ties differently.
    counts = Counter(g for found in misra_matches for g in sorted(found))
    if not counts:
        return None, 0.0
    group, n = counts.most_common(1)[0]
    return group, n / len(misra_matches)


def scan_ghazals(matcher: MeterMatcher) -> list[dict]:
    """Every misra with its matches, grouped by ghazal, with the ghazal's majority group."""
    ghazals = []
    with open(IN_PATH, encoding="utf-8") as f:
        for line in f:
            g = json.loads(line)
            if not g["shers_en"]:
                continue
            misras = []
            for sher_ur, sher_en in zip(g["shers_ur"], g["shers_en"]):
                for k in (0, 1):
                    matches = misra_groups(matcher, sher_en[k])
                    if matches is None:
                        continue
                    # Izafat is spoken but usually not written; show it so the misra reads right.
                    ur, izafat = add_izafat(sher_ur[k], sher_en[k])
                    other_ur, _ = add_izafat(sher_ur[1 - k], sher_en[1 - k])
                    misras.append({"ur": ur, "en": sher_en[k], "other_ur": other_ur,
                                   "plain_ur": sher_ur[k], "izafat": izafat, "matches": matches})
            if not misras:
                continue
            group, share = ghazal_majority([m["matches"] for m in misras])
            ghazals.append({"id": g["id"], "poet": g["poet"], "misras": misras,
                            "group": group, "share": share})
    return ghazals


def pick(candidates: list[tuple[dict, dict]], n: int, used: set[str]) -> list[tuple[dict, dict]]:
    """Up to n random (ghazal, misra) pairs, at most one per ghazal across the whole sample."""
    random.shuffle(candidates)
    chosen = []
    for ghazal, misra in candidates:
        if len(chosen) == n:
            break
        if ghazal["id"] not in used:
            used.add(ghazal["id"])
            chosen.append((ghazal, misra))
    return chosen


def describe(group: MeterGroup) -> dict:
    """What the page shows for a proposed meter: names and afail of its forms."""
    return {"bahr": group.members[0].bahr,
            "forms": [{"form": m.form, "afail": m.afail} for m in group.members]}


def main() -> None:
    """Sample gold items, write items and the hidden key, and print a summary."""
    random.seed(SEED)
    all_groups = load_groups(load_meters())
    groups = {g.id: g for g in all_groups}
    gold_groups = {target: g.id for target, g in target_groups(all_groups).items()}
    ghazals = scan_ghazals(MeterMatcher(all_groups))
    used: set[str] = set()
    picked: list[tuple[str, str, str, dict, dict]] = []  # (kind, target, shown group, ghazal, misra)
    stats: Counter = Counter()

    for target, gid in gold_groups.items():
        confident = [g for g in ghazals if g["group"] == gid and g["share"] >= BEHR_MIN_SHARE]
        pool = [(g, m) for g in confident for m in g["misras"]]
        chosen = pick(pool, IN_METER_PER_GROUP, used)
        picked += [("in_meter", target, gid, g, m) for g, m in chosen]
        stats[f"{target} in_meter"] = len(chosen)
        others = [g for g in ghazals if g["group"] in gold_groups.values() and g["group"] != gid
                  and g["share"] >= DECOY_GHAZAL_SHARE]
        chosen = pick([(g, m) for g in others for m in g["misras"]], DECOYS_PER_GROUP, used)
        picked += [("decoy", target, gid, g, m) for g, m in chosen]
        stats[f"{target} decoy"] = len(chosen)

    random.shuffle(picked)
    items, key = [], {}
    for n, (kind, target, gid, g, m) in enumerate(picked, 1):
        item_id = f"g{n:03d}"
        items.append({"id": item_id, "ur": m["ur"], "en": m["en"], "other_ur": m["other_ur"],
                      "proposed": describe(groups[gid])})
        key[item_id] = {"kind": kind, "target": target, "shown_group": gid,
                        "ghazal_group": g["group"], "ghazal_share": round(g["share"], 3),
                        "ghazal_id": g["id"], "poet": g["poet"], "plain_ur": m["plain_ur"],
                        "izafat": m["izafat"]}

    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    ITEMS_PATH.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    KEY_PATH.write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"ghazals scanned: {len(ghazals)}   items: {len(items)}")
    for k, v in stats.items():
        print(f"  {k:20s} {v}")
    print(f"wrote {ITEMS_PATH} and {KEY_PATH} (hidden key)")


if __name__ == "__main__":
    main()
