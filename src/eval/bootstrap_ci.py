"""95% bootstrap intervals for the form metrics, and paired intervals for system differences.

Usage:  python src/eval/bootstrap_ci.py

Reads data/processed/generations/<system>_test_scored.jsonl (written by form_metrics.py). The
500 test prompts are resampled with replacement RESAMPLES times. Every system answered the same
prompts, so a difference is bootstrapped on the same draw for both systems (paired), which is much
tighter than comparing two separate intervals. A difference whose interval excludes 0 is reported
as significant at the 5% level.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.form_metrics import GENERATIONS_DIR, RESULTS_DIR  # noqa: E402

RESAMPLES = 10_000
SEED = 11
CONFIDENCE = 0.95
SYSTEMS = ["ref", "s0", "s1", "s2", "s3", "s2_no_behr", "s2_no_qafia",
           "s2_3b", "s2_05b_qlora", "s2_05b_qlora_emb", "s2_gemma", "s3_gemma"]
# (system, baseline): the comparisons the write-up makes.
COMPARISONS = [("s2", "s1"), ("s3", "s2"), ("s2_no_behr", "s2"), ("s2_no_qafia", "s2"),
               ("s2_3b", "s2"), ("s2_05b_qlora", "s2"), ("s2_05b_qlora_emb", "s2"),
               ("s2_05b_qlora_emb", "s2_05b_qlora"), ("s2_3b", "s2_05b_qlora"),
               ("s2_gemma", "s2"), ("s2_gemma", "s2_05b_qlora_emb"),
               ("s3_gemma", "s2_gemma"), ("s3_gemma", "s3")]
METRICS = ["meter_acc", "couplet_meter", "similarity", "radif", "qafia", "full_form"]


def couplet_values(row: dict) -> dict[str, float]:
    """Each metric for one couplet; averaging these over couplets gives form_metrics' numbers.

    Radif is NaN for prompts without one (ghair-muraddaf): as in form_metrics, an empty radif
    always "matches", so those prompts are left out of the radif rate.
    """
    return {
        "meter_acc": float(np.mean(row["in_meter"])),
        "couplet_meter": float(all(row["in_meter"])),
        "similarity": float(np.mean(row["similarity"])),
        "radif": float(row["radif_ok"]) if row["radif"] else float("nan"),
        # No qafia sound for the ghazal: left out, as in form_metrics.
        "qafia": float("nan") if row["qafia_ok"] is None else float(row["qafia_ok"]),
        "full_form": float(row["full_form"]),
    }


def load_system(system: str) -> dict[tuple, dict[str, float]]:
    """Per-couplet metric values keyed by (ghazal_id, sher)."""
    path = GENERATIONS_DIR / f"{system}_test_scored.jsonl"
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    return {(r["ghazal_id"], r["sher"]): couplet_values(r) for r in rows}


def interval(samples: np.ndarray) -> tuple[float, float]:
    """Percentile interval at CONFIDENCE."""
    tail = (1 - CONFIDENCE) / 2 * 100
    low, high = np.percentile(samples, [tail, 100 - tail])
    return float(low), float(high)


def main() -> None:
    """Bootstrap every system and comparison, write results/bootstrap_ci.json, print tables."""
    data = {s: load_system(s) for s in SYSTEMS}
    keys = sorted(set.intersection(*(set(d) for d in data.values())))
    dropped = {s: len(d) - len(keys) for s, d in data.items() if len(d) != len(keys)}
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(keys), size=(RESAMPLES, len(keys)))

    values = {s: {m: np.array([data[s][k][m] for k in keys]) for m in METRICS} for s in SYSTEMS}
    systems_out, comparisons_out = {}, {}
    for s in SYSTEMS:
        systems_out[s] = {}
        for m in METRICS:
            v = values[s][m]
            systems_out[s][m] = {"mean": float(np.nanmean(v)), "ci": interval(np.nanmean(v[draws], axis=1))}
    for system, base in COMPARISONS:
        name = f"{system} - {base}"
        comparisons_out[name] = {}
        for m in METRICS:
            diff = values[system][m] - values[base][m]
            low, high = interval(np.nanmean(diff[draws], axis=1))
            comparisons_out[name][m] = {"diff": float(np.nanmean(diff)), "ci": (low, high),
                                        "significant": low > 0 or high < 0}

    out = {"prompts": len(keys), "resamples": RESAMPLES, "confidence": CONFIDENCE,
           "systems": systems_out, "comparisons": comparisons_out}
    path = RESULTS_DIR / "bootstrap_ci.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")

    print(f"{len(keys)} prompts shared by all systems, {RESAMPLES:,} resamples, {CONFIDENCE:.0%} intervals")
    if dropped:
        print(f"  prompts not shared and left out: {dropped}")
    print(f"\n  {'system':18s}" + "".join(f"{m:>22s}" for m in ("meter_acc", "radif", "qafia", "full_form")))
    for s in SYSTEMS:
        cells = [f"{systems_out[s][m]['mean']:.3f} [{systems_out[s][m]['ci'][0]:.3f},"
                 f"{systems_out[s][m]['ci'][1]:.3f}]" for m in ("meter_acc", "radif", "qafia", "full_form")]
        print(f"  {s:18s}" + "".join(f"{c:>22s}" for c in cells))
    print(f"\n  {'difference':34s}" + "".join(f"{m:>24s}" for m in ("meter_acc", "full_form")))
    for name, row in comparisons_out.items():
        cells = [f"{row[m]['diff']:+.3f} [{row[m]['ci'][0]:+.3f},{row[m]['ci'][1]:+.3f}]"
                 f"{'*' if row[m]['significant'] else ' '}" for m in ("meter_acc", "full_form")]
        print(f"  {name:34s}" + "".join(f"{c:>24s}" for c in cells))
    print("  * the interval excludes 0 (significant at 5%)")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
