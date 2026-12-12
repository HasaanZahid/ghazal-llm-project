"""S3: score every sampled candidate with the form checker and keep the best one per prompt.

Usage:  python src/generate/rerank.py                 # s2's 8 samples → S3
        python src/generate/rerank.py --source s2 --name test_n8 --out s3

Ranking, best first: full form; misras in meter; radif and qafia matched; mean meter
similarity; then the earliest sample, so ties don't depend on scoring order.
The winners are written as the system's test generations, and scored like any other system:
        python src/eval/form_metrics.py s3 --file data/processed/generations/s3_test.jsonl
Note: S3 is chosen by the same checker that scores it, so its scanner false passes are
selected for more often than a single sample's would be; report the false-pass rate with it.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.form_metrics import GENERATIONS_DIR, MisraScorer, load_generations, score_row  # noqa: E402

SAVE_EVERY = 200   # write the Aruuz Nigar cache this often, so an interrupted run keeps its work


def rank_key(scored: dict, sample: int) -> tuple:
    """Sort key for one candidate: higher is better."""
    return (scored["full_form"], sum(scored["in_meter"]), scored["radif_ok"] + scored["qafia_ok"],
            sum(scored["similarity"]) / 2, -sample)


def main() -> None:
    """Score all candidates, keep each prompt's best, write the winners and per-candidate scores."""
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", default="s2", help="system whose samples are reranked")
    parser.add_argument("--name", default="test_n8", help="generations file name on the Hub")
    parser.add_argument("--out", default="s3", help="name of the reranked system")
    parser.add_argument("--file", type=Path, help="local candidates jsonl instead of the Hub")
    args = parser.parse_args()

    if args.file is None:
        from huggingface_hub import hf_hub_download
        from eval.form_metrics import REPO_ID
        args.file = Path(hf_hub_download(REPO_ID, f"generations/{args.source}/{args.name}.jsonl",
                                         repo_type="dataset"))
    candidates = load_generations(args.source, args.file)
    scorer = MisraScorer()
    by_prompt: dict[tuple, list[tuple[dict, dict]]] = defaultdict(list)
    scored_path = GENERATIONS_DIR / f"{args.source}_{args.name}_scored.jsonl"
    GENERATIONS_DIR.mkdir(parents=True, exist_ok=True)
    with scored_path.open("w", encoding="utf-8") as out:
        for n, row in enumerate(candidates, 1):
            scored = score_row(row, scorer) | {"sample": row["sample"]}
            by_prompt[(row["ghazal_id"], row["sher"])].append((row, scored))
            out.write(json.dumps(scored, ensure_ascii=False) + "\n")
            if n % SAVE_EVERY == 0:
                print(f"  {n}/{len(candidates)} candidates scored", flush=True)
                scorer.nigar.save()
    scorer.nigar.save()

    stats: Counter = Counter()
    winners_path = GENERATIONS_DIR / f"{args.out}_test.jsonl"
    with winners_path.open("w", encoding="utf-8") as out:
        for group in by_prompt.values():
            row, scored = max(group, key=lambda pair: rank_key(pair[1], pair[0]["sample"]))
            out.write(json.dumps(row | {"system": args.out, "chosen_sample": row["sample"]},
                                 ensure_ascii=False) + "\n")
            stats["prompts"] += 1
            stats["any_full_form"] += any(s["full_form"] for _, s in group)
            stats["any_couplet_in_meter"] += any(all(s["in_meter"]) for _, s in group)
            stats[f"chose_sample_{row['sample']}"] += 1

    n = stats["prompts"]
    per_prompt = len(candidates) / n
    print(f"\n{args.out}: {n} prompts, {len(candidates)} candidates ({per_prompt:.0f} per prompt)")
    print(f"  prompts with at least one full-form candidate:   {stats['any_full_form']} "
          f"({stats['any_full_form'] / n:.1%})")
    print(f"  prompts with at least one couplet in meter:      {stats['any_couplet_in_meter']} "
          f"({stats['any_couplet_in_meter'] / n:.1%})")
    print("  chosen sample index: " + ", ".join(
        f"{i}: {stats[f'chose_sample_{i}']}" for i in range(round(per_prompt))))
    print(f"wrote {winners_path} and {scored_path}")
    print(f"score with: python src/eval/form_metrics.py {args.out} --file {winners_path.as_posix()}")


if __name__ == "__main__":
    main()
