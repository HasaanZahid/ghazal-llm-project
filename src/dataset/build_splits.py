"""Split the behr-labelled couplets into train/val/test by ghazal, balanced across M1–M5.

Whole ghazals go to one split, so a ghazal's radif and couplets never leak across splits.
Val and test get a fixed number of couplets per behr; train is balanced (or capped) per
behr in config. The Urdu gets its spoken izafat written, so the model learns to write it.
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import (  # noqa: E402
    COUPLET_REQUIRE_MATCH, SPLIT_SEED, TARGET_METERS, TEST_COUPLETS_PER_BEHR,
    TRAIN_COUPLETS_PER_BEHR, VAL_COUPLETS_PER_BEHR,
)
from scanner.izafat import add_izafat  # noqa: E402
from scanner.lexicon import word_key  # noqa: E402

IN_PATH = Path("data/processed/ghazals_behr.jsonl")
OUT_DIR = Path("data/processed/splits")
REPORT_PATH = Path("results/split_counts.json")   # numbers only
SAMPLE_PATH = Path("data/processed/sample_splits.json")
SAMPLE_SIZE = 10


def couplets_of(ghazal: dict, stats: Counter) -> list[dict]:
    """The ghazal's usable couplets as records, with izafat written into the Urdu."""
    if ghazal["qafias"] is None:
        stats["dropped_no_qafia"] += len(ghazal["shers_ur"])
        return []
    shers_en = ghazal["shers_en"] or [[None, None]] * len(ghazal["shers_ur"])
    records = []
    for i, (ur, en, qafia, fits) in enumerate(zip(ghazal["shers_ur"], shers_en,
                                                   ghazal["qafias"], ghazal["couplet_fits"])):
        if COUPLET_REQUIRE_MATCH and not fits:
            stats["dropped_couplet_filter"] += 1
            continue
        misras = []
        for ur_misra, en_misra in zip(ur, en):
            text, status = add_izafat(ur_misra, en_misra) if en_misra else (ur_misra, "no_en")
            stats[f"izafat:{status}"] += 1
            misras.append(text)
        records.append({"ghazal_id": ghazal["id"], "poet": ghazal["poet"], "sher": i,
                        "behr": ghazal["behr_target"], "behr_group": ghazal["behr_group"],
                        "radif": ghazal["radif"], "qafia": qafia,
                        "misra_1": misras[0], "misra_2": misras[1],
                        "misra_1_en": en[0], "misra_2_en": en[1]})
    return records


def couplet_key(record: dict) -> str:
    """Text key that ignores diacritics and izafat marks, to spot the same couplet twice."""
    return " | ".join(" ".join(word_key(w) for w in record[m].split()) for m in ("misra_1", "misra_2"))


def take_ghazals(ghazals: list[list[dict]], n: int) -> tuple[list[dict], list[list[dict]]]:
    """Whole ghazals until there are n couplets, sampled down to exactly n; and the rest."""
    taken: list[dict] = []
    while ghazals and len(taken) < n:
        taken += ghazals.pop()
    return random.sample(taken, min(n, len(taken))), ghazals


def main() -> None:
    """Build the three splits, drop couplets duplicated across them, write and report."""
    random.seed(SPLIT_SEED)
    stats: Counter = Counter()
    by_behr: dict[str, list[list[dict]]] = defaultdict(list)
    with IN_PATH.open(encoding="utf-8") as f:
        for line in f:
            ghazal = json.loads(line)
            if not ghazal["behr_labelled"]:
                stats["ghazals_unlabelled"] += 1
            elif not ghazal["behr_target"]:
                stats["ghazals_other_meter"] += 1
            else:
                stats["ghazals_target"] += 1
                couplets = couplets_of(ghazal, stats)
                if couplets:
                    by_behr[ghazal["behr_target"]].append(couplets)

    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    train_pool: dict[str, list[dict]] = {}
    for behr in TARGET_METERS:
        ghazals = sorted(by_behr[behr], key=lambda g: g[0]["ghazal_id"])  # fixed order, then shuffle
        random.shuffle(ghazals)
        test, ghazals = take_ghazals(ghazals, TEST_COUPLETS_PER_BEHR)
        val, ghazals = take_ghazals(ghazals, VAL_COUPLETS_PER_BEHR)
        splits["test"] += test
        splits["val"] += val
        train_pool[behr] = [c for g in ghazals for c in g]

    # The same couplet can sit in two Rekhta ghazals (reposts, variants): keep it out of train.
    held_out = {couplet_key(c) for c in splits["val"] + splits["test"]}
    for behr, pool in train_pool.items():
        kept = [c for c in pool if couplet_key(c) not in held_out]
        stats["dropped_train_duplicate_of_held_out"] += len(pool) - len(kept)
        train_pool[behr] = kept

    cap = TRAIN_COUPLETS_PER_BEHR or min(len(pool) for pool in train_pool.values())
    for behr, pool in train_pool.items():
        chosen = random.sample(pool, min(cap, len(pool)))
        stats["dropped_train_balance"] += len(pool) - len(chosen)
        splits["train"] += chosen

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name, records in splits.items():
        random.shuffle(records)
        with (OUT_DIR / f"{name}.jsonl").open("w", encoding="utf-8") as out:
            for r in records:
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
        counts[name] = dict(sorted(Counter(r["behr"] for r in records).items()))
        counts[name]["ghazals"] = len({r["ghazal_id"] for r in records})
    ids = {name: {r["ghazal_id"] for r in records} for name, records in splits.items()}
    overlap = len(ids["train"] & (ids["val"] | ids["test"])) + len(ids["val"] & ids["test"])
    assert overlap == 0, "a ghazal is in two splits"

    REPORT_PATH.write_text(json.dumps({"counts": counts, "train_cap": cap, "stats": stats},
                                      indent=1), encoding="utf-8")
    SAMPLE_PATH.write_text(json.dumps(splits["train"][:SAMPLE_SIZE], ensure_ascii=False, indent=1),
                           encoding="utf-8")
    print(f"ghazals: {stats['ghazals_target']} in M1–M5, {stats['ghazals_other_meter']} other "
          f"meter, {stats['ghazals_unlabelled']} unlabelled")
    print(f"train cap per behr: {cap}")
    for name, c in counts.items():
        print(f"  {name:5s} " + "  ".join(f"{k} {v}" for k, v in c.items()))
    print("dropped couplets: " + ", ".join(f"{k[8:]} {v}" for k, v in stats.items()
                                            if k.startswith("dropped")))
    print("izafat: " + ", ".join(f"{k[7:]} {v}" for k, v in stats.items() if k.startswith("izafat")))
    print(f"ghazals in two splits: {overlap}")
    print(f"wrote {OUT_DIR}/{{train,val,test}}.jsonl, {REPORT_PATH}, {SAMPLE_PATH}")


if __name__ == "__main__":
    main()
