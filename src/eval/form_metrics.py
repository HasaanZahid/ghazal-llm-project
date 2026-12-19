"""Score generated couplets for form: meter, radif and qafia (CLAUDE.md, Metrics → Form).

Usage:  python src/eval/form_metrics.py s0                 # downloads generations/s0/test.jsonl
        python src/eval/form_metrics.py ref --file X.jsonl  # score a local file instead

Definitions (a couplet whose reply can't be split into two misras fails every check):
  meter accuracy   share of misras the metric puts in the requested behr: the dictionary
                   scanner's readings or Aruuz Nigar fit it. The scanner's known false-pass
                   rate (from the aruuz.com validation) is printed next to it.
  meter similarity 1 − normalised edit distance from the closest reading to the behr (1 = fits)
  macro-F1         over M1–M5, per misra: predicted behr = the requested one if it fits,
                   else the first target it fits, else none
  radif match      misra 2 ends with the radif (couplets that have one)
  qafia match      the word just before the radif (or the last word) rhymes: some reading of it
                   ends in the ghazal's qafia sound, and it isn't one of the prompt's example
                   words (eval/qafia_match.py). Couplets whose ghazal has no sound are left out.
  qafia word       the old check, kept for comparison: that word is the original couplet's word
  full form        both misras in meter, radif and qafia match
Per-couplet rows (with text) go to data/processed/generations/; numbers only to results/.
"""
import argparse
from functools import cache
import json
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import RUKN_WEIGHTS, TARGET_METERS  # noqa: E402
from eval.qafia_match import load_qafia_targets, qafia_ok  # noqa: E402
from preprocess.extract_radif_qafia import tokenize  # noqa: E402
from scanner.gold_verdicts import metric_groups  # noqa: E402
from scanner.lexicon import Transliterator, load_transliterator  # noqa: E402
from scanner.meters import MeterMatcher, load_groups, load_meters, target_groups  # noqa: E402
from scanner.syllabify import scan_readings  # noqa: E402
from scanner.validate_on_aruuz_selection import SAME_LETTER, NigarScanner  # noqa: E402

REPO_ID = "hasaanzahid/ghazal-couplets"
GENERATIONS_DIR = Path("data/processed/generations")
RESULTS_DIR = Path("results")
VALIDATION_PATH = RESULTS_DIR / "scanner_on_aruuz_selection.json"
TARGETS = list(TARGET_METERS)
NONE = "none"
SEP, END = "<sep>", "<end>"
MAX_MISRA_WORDS = 14   # the longest misra in our data; longer lines can't fit M1–M5, and
                       # Aruuz Nigar's readings explode on them, so they aren't scanned


def is_urdu_letter(ch: str) -> bool:
    """Arabic-script letter (the Arabic block holds Urdu's letters)."""
    return "؀" <= ch <= "ۿ" and unicodedata.category(ch).startswith("L")


def clean_misra(text: str) -> str:
    """Keep Urdu letters, their marks (izafat zer) and spaces; drop numbering, quotes, Latin."""
    kept = [ch if ("؀" <= ch <= "ۿ" and unicodedata.category(ch)[0] in "LM")
            else " " for ch in unicodedata.normalize("NFC", text)]
    return " ".join("".join(kept).split())


@cache
def arkan_words() -> frozenset[str]:
    """Every foot name (مفاعیلن, فعِلن, …) as a comparison word."""
    return frozenset("".join(words(rukn)) for rukn in RUKN_WEIGHTS)


def is_arkan(line: str) -> bool:
    """A line of meter feet only: an echo of the prompt, which would otherwise count as a
    misra that fits the meter perfectly."""
    line_words = words(line)
    return bool(line_words) and all(w in arkan_words() for w in line_words)


def parse_couplet(output: str) -> tuple[str, str] | None:
    """The two misras of a reply: split on <sep> if present, else the first two Urdu lines
    that aren't an echo of the arkan."""
    output = output.split(END)[0]
    if SEP in output:
        parts = [clean_misra(p) for p in output.split(SEP)[:2]]
    else:
        lines = [clean_misra(line) for line in output.splitlines()]
        parts = [line for line in lines
                 if any(is_urdu_letter(ch) for ch in line) and not is_arkan(line)][:2]
    if len(parts) < 2 or not all(parts):
        return None
    return parts[0], parts[1]


def words(text: str) -> list[str]:
    """Comparison words: same-letter variants unified, diacritics and punctuation dropped."""
    return tokenize(text.translate(SAME_LETTER))


def rhyme_slot(misra_2: str, radif: str) -> tuple[bool, str | None]:
    """(radif match, the qafia word just before the radif) for the second misra."""
    tokens, radif_words = words(misra_2), words(radif)
    n = len(radif_words)
    radif_ok = tokens[len(tokens) - n:] == radif_words
    if not (radif_ok and len(tokens) > n):
        return radif_ok, None
    return radif_ok, tokens[len(tokens) - n - 1]


def same_word(word: str | None, qafia: str) -> bool:
    """The old qafia check: the qafia slot holds exactly the original couplet's word."""
    qafia_words = words(qafia)
    return word is not None and bool(qafia_words) and word == qafia_words[-1]


def predicted_behr(fits: set[str], requested: str) -> str:
    """The requested behr if the misra fits it, else the first target it fits, else none."""
    if requested in fits:
        return requested
    return next((t for t in TARGETS if t in fits), NONE)


def f1_per_behr(truth: list[str], predicted: list[str]) -> dict[str, float]:
    """F1 of each target behr over all misras (none is never a class of its own)."""
    scores = {}
    for label in TARGETS:
        tp = sum(t == p == label for t, p in zip(truth, predicted))
        fp = sum(p == label and t != label for t, p in zip(truth, predicted))
        fn = sum(t == label and p != label for t, p in zip(truth, predicted))
        scores[label] = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return scores


def macro_f1(truth: list[str], predicted: list[str]) -> float:
    """Mean F1 over the target behrs."""
    scores = f1_per_behr(truth, predicted)
    return sum(scores.values()) / len(scores)


class MisraScorer:
    """The metric's scanners, plus meter similarity to a target behr."""

    def __init__(self) -> None:
        """Load the matcher, the Urdu → transliteration dictionary and Aruuz Nigar."""
        self.matcher = MeterMatcher(load_groups(load_meters()))
        self.target_ids = {t: g.id for t, g in target_groups(list(self.matcher.groups.values())).items()}
        self.translit: Transliterator = load_transliterator()
        self.nigar = NigarScanner(self.matcher)
        self.qafia_targets = load_qafia_targets()

    def fits(self, misra: str) -> set[str]:
        """Target behrs the metric accepts for the misra."""
        if len(misra.split()) > MAX_MISRA_WORDS:
            return set()
        groups = metric_groups(misra, self.matcher, self.translit, self.nigar)
        return {t for t, gid in self.target_ids.items() if gid in groups}

    def similarity(self, misra: str, behr: str) -> float:
        """Best 1 − normalised edit distance over every reading from either scanner."""
        if len(misra.split()) > MAX_MISRA_WORDS:
            return 0.0
        en, _ = self.translit.transliterate(misra)
        readings = (scan_readings(en) or []) if en else []
        readings += self.nigar.readings(misra)
        gid = self.target_ids[behr]
        return max((self.matcher.similarity(r, gid) for r in readings), default=0.0)


def score_row(row: dict, scorer: MisraScorer) -> dict:
    """Every form check for one generated couplet."""
    behr = row["behr"]
    result = {k: row[k] for k in ("ghazal_id", "sher", "behr", "radif", "qafia")}
    couplet = parse_couplet(row["output"])
    result["parsed"] = couplet is not None
    target = scorer.qafia_targets[(row["ghazal_id"], row["sher"])]
    if couplet is None:
        return result | {"misras": None, "in_meter": [False, False], "similarity": [0.0, 0.0],
                         "predicted": [NONE, NONE], "radif_ok": False,
                         "qafia_ok": qafia_ok(None, target, scorer.translit), "qafia_word_ok": False,
                         "full_form": False}
    fits = [scorer.fits(m) for m in couplet]
    in_meter = [behr in f for f in fits]
    similarity = [1.0 if ok else scorer.similarity(m, behr) for m, ok in zip(couplet, in_meter)]
    radif_ok, word = rhyme_slot(couplet[1], row["radif"])
    rhyme_ok = qafia_ok(word, target, scorer.translit)
    return result | {"misras": list(couplet), "in_meter": in_meter, "similarity": similarity,
                     "predicted": [predicted_behr(f, behr) for f in fits],
                     "radif_ok": radif_ok, "qafia_slot": word, "qafia_ok": rhyme_ok,
                     "qafia_word_ok": same_word(word, row["qafia"]),
                     # A ghazal with no qafia sound (none in the test set) is judged on meter and radif.
                     "full_form": all(in_meter) and radif_ok and rhyme_ok is not False}


def misra_labels(rows: list[dict]) -> tuple[list[str], list[str]]:
    """(requested behr, predicted behr) for every misra."""
    truth = [r["behr"] for r in rows for _ in r["predicted"]]
    return truth, [p for r in rows for p in r["predicted"]]


def summarize(rows: list[dict]) -> dict:
    """The form metrics over a set of scored couplets (F1 is added by the caller)."""
    in_meter = [ok for r in rows for ok in r["in_meter"]]
    similarity = [sim for r in rows for sim in r["similarity"]]
    with_radif = [r for r in rows if r["radif"]]
    with_sound = [r for r in rows if r["qafia_ok"] is not None]
    return {
        "couplets": len(rows),
        "parsed": sum(r["parsed"] for r in rows) / len(rows),
        "meter_acc": sum(in_meter) / len(in_meter),
        "couplet_meter": sum(all(r["in_meter"]) for r in rows) / len(rows),
        "similarity": sum(similarity) / len(similarity),
        "radif": (sum(r["radif_ok"] for r in with_radif) / len(with_radif)) if with_radif else None,
        "qafia": (sum(r["qafia_ok"] for r in with_sound) / len(with_sound)) if with_sound else None,
        "qafia_word": sum(r["qafia_word_ok"] for r in rows) / len(rows),
        "full_form": sum(r["full_form"] for r in rows) / len(rows),
    }


def known_false_pass() -> float:
    """The metric's false-pass rate on aruuz.com's labelled misras."""
    stats = json.loads(VALIDATION_PATH.read_text(encoding="utf-8"))["stats"]
    return stats["either:false_pass"] / stats["either:wrong_checks"]


def load_generations(system: str, file: Path | None) -> list[dict]:
    """Rows from a local file, or from the system's generations on the Hub."""
    if file is None:
        from huggingface_hub import hf_hub_download
        file = Path(hf_hub_download(REPO_ID, f"generations/{system}/test.jsonl", repo_type="dataset"))
    return [json.loads(line) for line in file.open(encoding="utf-8")]


def main() -> None:
    """Score one system's generations, write per-couplet rows and a results table, print it."""
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("system", help="system name, e.g. s0, s1, s2")
    parser.add_argument("--file", type=Path, help="local generations jsonl instead of the Hub")
    args = parser.parse_args()

    rows = load_generations(args.system, args.file)
    scorer = MisraScorer()
    scored = []
    for n, row in enumerate(rows, 1):
        scored.append(score_row(row, scorer))
        if n % 100 == 0:
            print(f"  {n}/{len(rows)} scored", flush=True)
            scorer.nigar.save()
    scorer.nigar.save()

    by_behr = defaultdict(list)
    for r in scored:
        by_behr[r["behr"]].append(r)
    truth, predicted = misra_labels(scored)
    f1 = f1_per_behr(truth, predicted)
    overall = summarize(scored) | {"f1": macro_f1(truth, predicted)}   # macro-F1 over M1–M5
    per_behr = {b: summarize(by_behr[b]) | {"f1": f1[b]} for b in TARGETS if by_behr[b]}
    results = {"system": args.system, "overall": overall, "per_behr": per_behr,
               "metric_false_pass": known_false_pass()}

    GENERATIONS_DIR.mkdir(parents=True, exist_ok=True)
    rows_path = GENERATIONS_DIR / f"{args.system}_test_scored.jsonl"
    with rows_path.open("w", encoding="utf-8") as out:
        for r in scored:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
    results_path = RESULTS_DIR / f"form_metrics_{args.system}.json"
    results_path.write_text(json.dumps(results, indent=1), encoding="utf-8")

    keys = list(results["overall"])[1:]
    print(f"\n{args.system}: {len(scored)} couplets   "
          f"unparsed: {sum(not r['parsed'] for r in scored)}   "
          f"metric false-pass rate: {results['metric_false_pass']:.1%}")
    print(f"  {'':5s}" + "".join(f"{k:>14s}" for k in keys))
    for name, summary in [("all", results["overall"])] + list(results["per_behr"].items()):
        cells = [f"{'–':>14s}" if summary[k] is None else f"{summary[k]:14.3f}" for k in keys]
        print(f"  {name:5s}" + "".join(cells))
    print("  f1: macro-F1 over M1–M5 on the 'all' row, that behr's own F1 on the others")
    print(f"wrote {results_path} and {rows_path}")


if __name__ == "__main__":
    main()
