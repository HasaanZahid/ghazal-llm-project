"""Pick 200 misras for the hand-checked gold set and write the review page plus a hidden key."""
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import BEHR_MIN_SHARE  # noqa: E402
from scanner.meters import MeterGroup, load_groups, load_meters, MeterMatcher  # noqa: E402
from scanner.izafat import add_izafat  # noqa: E402
from scanner.syllabify import scan_misra  # noqa: E402

IN_PATH = Path("data/processed/ghazals_rq.jsonl")
GOLD_DIR = Path("data/gold")
ITEMS_PATH = GOLD_DIR / "gold_items.json"
KEY_PATH = GOLD_DIR / "gold_key.json"        # which items are decoys: never shown in the page
PAGE_PATH = GOLD_DIR / "gold_review.html"
TEMPLATE_PATH = Path(__file__).with_name("gold_review_template.html")
SEED = 42

# M1–M5 (M5 is now Ramal musamman makhboon) plus Mutaqarib, the meter M5 replaced.
GOLD_GROUPS = ["ramal_02", "hazaj_01", "khafif_mahzuf", "mujtath_musamman", "mutaqarib_03",
               "ramal_musamman_makhboon"]
SCANNER_YES_PER_GROUP = 20  # scanner says the misra is in the group: checks precision
SCANNER_NO_PER_GROUP = 8    # ghazal is in the group, misra not matched: checks recall
DECOYS = 32                 # confidently in another group, shown with a wrong group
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
                    syllables = scan_misra(sher_en[k])
                    if syllables is None:
                        continue
                    # Izafat is spoken but usually not written; show it so the misra reads right.
                    ur, izafat = add_izafat(sher_ur[k], sher_en[k])
                    other_ur, _ = add_izafat(sher_ur[1 - k], sher_en[1 - k])
                    misras.append({"ur": ur, "en": sher_en[k], "other_ur": other_ur,
                                   "izafat": izafat, "matches": matcher.matches(syllables)})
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
    """Sample gold items, write items, key and review page, and print a summary."""
    random.seed(SEED)
    groups = {g.id: g for g in load_groups(load_meters())}
    ghazals = scan_ghazals(MeterMatcher(list(groups.values())))
    used: set[str] = set()
    picked: list[tuple[str, str, dict, dict]] = []  # (kind, shown group, ghazal, misra)
    stats: Counter = Counter()

    for gid in GOLD_GROUPS:
        confident = [g for g in ghazals if g["group"] == gid and g["share"] >= BEHR_MIN_SHARE]
        yes = [(g, m) for g in confident for m in g["misras"] if gid in m["matches"]]
        no = [(g, m) for g in confident for m in g["misras"] if gid not in m["matches"]]
        for kind, pool, n in (("scanner_yes", yes, SCANNER_YES_PER_GROUP),
                              ("scanner_no", no, SCANNER_NO_PER_GROUP)):
            chosen = pick(pool, n, used)
            stats[f"{kind}:{gid}"] = len(chosen)
            picked += [(kind, gid, g, m) for g, m in chosen]

    # Decoys: a misra from a ghazal fully in group Y, shown with another gold group it can't fit.
    decoy_pool = [(g, m) for g in ghazals if g["group"] in GOLD_GROUPS
                  and g["share"] >= DECOY_GHAZAL_SHARE for m in g["misras"]]
    for g, m in pick(decoy_pool, DECOYS, used):
        wrong = [gid for gid in GOLD_GROUPS if gid != g["group"] and gid not in m["matches"]]
        picked.append(("decoy", random.choice(wrong), g, m))
        stats["decoy"] += 1

    random.shuffle(picked)
    items, key = [], {}
    for n, (kind, gid, g, m) in enumerate(picked, 1):
        item_id = f"g{n:03d}"
        items.append({"id": item_id, "ur": m["ur"], "en": m["en"], "other_ur": m["other_ur"],
                      "proposed": describe(groups[gid])})
        key[item_id] = {"kind": kind, "shown_group": gid, "ghazal_group": g["group"],
                        "ghazal_share": round(g["share"], 3), "scanner_matches": sorted(m["matches"]),
                        "ghazal_id": g["id"], "poet": g["poet"], "izafat": m["izafat"]}

    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    ITEMS_PATH.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    KEY_PATH.write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    # The page is opened from disk (file://), where fetch() is blocked, so the items are inlined.
    page = TEMPLATE_PATH.read_text(encoding="utf-8").replace(
        "__ITEMS_JSON__", json.dumps(items, ensure_ascii=False).replace("</", "<\\/"))
    PAGE_PATH.write_text(page, encoding="utf-8")

    print(f"ghazals scanned: {len(ghazals)}   items: {len(items)}")
    for k, v in sorted(stats.items()):
        print(f"  {k:36s} {v}")
    print(f"wrote {ITEMS_PATH}, {KEY_PATH} (hidden key), {PAGE_PATH}")


if __name__ == "__main__":
    main()
