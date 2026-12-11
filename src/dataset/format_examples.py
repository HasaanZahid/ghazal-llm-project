"""Write every split as prompt/completion pairs, once per system in CLAUDE.md.

  s2:          <behr=M1> <radif>…</radif> <qafia>…</qafia> <theme>…</theme> <m1>
  s2_no_behr:  the same without the behr token (ablation)
  s2_no_qafia: the same without the qafia token (ablation)
  s1:          <m1> only, no control tokens (baseline)

The completion is always " misra 1 <sep> misra 2 <end>", so loss can be put on it alone.
Themes are counted on train only, so val/test don't shape which theme word wins.
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import TARGET_METERS  # noqa: E402
from dataset.themes import NO_THEME, pick_theme, theme_counts  # noqa: E402

SPLITS_DIR = Path("data/processed/splits")
OUT_DIR = Path("data/processed/formatted")
SPECIAL_TOKENS_PATH = OUT_DIR / "special_tokens.json"
SAMPLE_PATH = Path("data/processed/sample_formatted.json")
SPLITS = ("train", "val", "test")
START, SEP, END = "<m1>", "<sep>", "<end>"
FIELDS = ("radif", "qafia", "theme")
SYSTEMS = {                       # which control fields each system's prompt carries
    "s2": ("behr", "radif", "qafia", "theme"),
    "s2_no_behr": ("radif", "qafia", "theme"),
    "s2_no_qafia": ("behr", "radif", "theme"),
    "s1": (),
}


def special_tokens() -> list[str]:
    """Every token to add to the tokenizer: one per behr, the field tags, and the frame."""
    behr = [f"<behr={m}>" for m in TARGET_METERS]
    tags = [t for f in FIELDS for t in (f"<{f}>", f"</{f}>")]
    return behr + tags + [START, SEP, END]


def build_prompt(record: dict, fields: tuple[str, ...]) -> str:
    """Control prefix for one couplet, ending with the start-of-couplet token."""
    parts = []
    for field in fields:
        if field == "behr":
            parts.append(f"<behr={record['behr']}>")
        else:
            parts.append(f"<{field}>{record[field] or ''}</{field}>")
    return " ".join(parts + [START])


def build_completion(record: dict) -> str:
    """The couplet the model must write."""
    return f" {record['misra_1']} {SEP} {record['misra_2']} {END}"


def main() -> None:
    """Format all splits for all systems, write them with the token list and a sample."""
    records = {s: [json.loads(line) for line in (SPLITS_DIR / f"{s}.jsonl").open(encoding="utf-8")]
               for s in SPLITS}
    counts = theme_counts(records["train"])
    stats: Counter = Counter()
    for split, recs in records.items():
        for r in recs:
            r["theme"] = pick_theme(r, counts)
            stats[f"{split}:themed"] += r["theme"] != NO_THEME

    sample = {}
    for system, fields in SYSTEMS.items():
        (OUT_DIR / system).mkdir(parents=True, exist_ok=True)
        for split, recs in records.items():
            with (OUT_DIR / system / f"{split}.jsonl").open("w", encoding="utf-8") as out:
                for r in recs:
                    row = {"prompt": build_prompt(r, fields), "completion": build_completion(r),
                           "behr": r["behr"], "radif": r["radif"], "qafia": r["qafia"],
                           "theme": r["theme"], "ghazal_id": r["ghazal_id"], "sher": r["sher"]}
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
            stats[f"{system}:{split}"] = len(recs)
        sample[system] = row  # the last test row, to eyeball each format
    SPECIAL_TOKENS_PATH.write_text(json.dumps(special_tokens(), ensure_ascii=False, indent=1),
                                   encoding="utf-8")
    SAMPLE_PATH.write_text(json.dumps(sample, ensure_ascii=False, indent=1), encoding="utf-8")

    for split, recs in records.items():
        print(f"{split:5s} couplets {len(recs):6d}   with a theme {stats[f'{split}:themed']:6d} "
              f"({stats[f'{split}:themed'] / len(recs):.0%})")
    print(f"systems: {', '.join(SYSTEMS)}   distinct train themes: {len(counts)}   "
          f"special tokens: {len(special_tokens())}")
    print(f"wrote {OUT_DIR}/<system>/<split>.jsonl, {SPECIAL_TOKENS_PATH}, {SAMPLE_PATH}")


if __name__ == "__main__":
    main()
