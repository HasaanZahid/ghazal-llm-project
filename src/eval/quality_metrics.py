"""Score generated couplets for diversity, novelty and fluency proxies (CLAUDE.md, Metrics → Quality).

Usage:  python src/eval/quality_metrics.py ref s0 s1 s2 s3

"ref" is the real test couplets, as a baseline for every number. Other systems are read from
data/processed/generations/<system>_test.jsonl if present (S3 is built locally), else the Hub.
All metrics use the same comparison words as the form metrics (diacritics and punctuation
dropped, same-letter variants unified), and only couplets that parse into two misras.

  distinct-2     unique word bigrams / all word bigrams, over all misras (higher = more varied)
  self-BLEU      BLEU-4 of each couplet against all the others (lower = more varied)
  repetition     share of couplets in which some word 3-gram occurs twice
  unknown words  share of words never seen in the training couplets (invented or misspelt)
  copy rate      share of couplets whose word 4-grams are ≥ 80% found in the training couplets

Perplexity and LaBSE similarity need a GPU and are left to a notebook.
"""
import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.form_metrics import (  # noqa: E402
    GENERATIONS_DIR, REPO_ID, RESULTS_DIR, parse_couplet, words,
)

TRAIN_PATH = Path("data/processed/splits/train.jsonl")
TEST_PATH = Path("data/processed/splits/test.jsonl")
BLEU_ORDER = 4
REPEAT_N = 3
COPY_N = 4
COPY_THRESHOLD = 0.8


def ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    """Every run of n consecutive words."""
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def couplet_ngrams(misras: list[list[str]], n: int) -> list[tuple[str, ...]]:
    """n-grams of each misra, never across the line break."""
    return [g for m in misras for g in ngrams(m, n)]


def distinct_2(couplets: list[list[list[str]]]) -> float:
    """Unique bigrams over all bigrams."""
    bigrams = [g for c in couplets for g in couplet_ngrams(c, 2)]
    return len(set(bigrams)) / len(bigrams) if bigrams else 0.0


def has_repetition(misras: list[list[str]]) -> bool:
    """True if any word 3-gram occurs at least twice in the couplet."""
    counts = Counter(couplet_ngrams(misras, REPEAT_N))
    return any(c > 1 for c in counts.values())


def copy_overlap(misras: list[list[str]], train_ngrams: set[tuple[str, ...]]) -> float:
    """Share of the couplet's 4-grams that occur somewhere in the training couplets."""
    grams = couplet_ngrams(misras, COPY_N)
    return sum(g in train_ngrams for g in grams) / len(grams) if grams else 0.0


def self_bleu(couplets: list[list[list[str]]]) -> float:
    """Mean BLEU-4 of each couplet against all others as references.

    Clipped n-gram precision uses, for each n-gram, the highest count in any *other* couplet;
    add-one smoothing for n > 1 keeps short couplets from scoring zero (Lin & Och 2004).
    """
    docs = [[couplet_ngrams(c, n) for n in range(1, BLEU_ORDER + 1)] for c in couplets]
    counts = [[Counter(grams) for grams in doc] for doc in docs]
    # Highest and second-highest count of each n-gram over all couplets, so a couplet's own
    # count can be left out in O(1) instead of comparing every pair.
    best: list[dict] = [{} for _ in range(BLEU_ORDER)]
    for doc_id, doc in enumerate(counts):
        for n, counter in enumerate(doc):
            for gram, c in counter.items():
                top = best[n].setdefault(gram, [(0, -1), (0, -1)])
                if c > top[0][0]:
                    top[1], top[0] = top[0], (c, doc_id)
                elif c > top[1][0]:
                    top[1] = (c, doc_id)
    lengths = [sum(len(m) for m in c) for c in couplets]

    scores = []
    for doc_id, doc in enumerate(counts):
        log_precision = 0.0
        for n, counter in enumerate(doc):
            total = sum(counter.values())
            matched = 0
            for gram, c in counter.items():
                top = best[n][gram]
                other = top[1][0] if top[0][1] == doc_id else top[0][0]
                matched += min(c, other)
            smooth = 0 if n == 0 else 1
            if total + smooth == 0 or matched + smooth == 0:
                log_precision = -math.inf
                break
            log_precision += math.log((matched + smooth) / (total + smooth)) / BLEU_ORDER
        length = sum(len(m) for m in couplets[doc_id])
        others = Counter(lengths)
        others[length] -= 1   # leave the couplet itself out
        closest = min((ref for ref, c in others.items() if c > 0),
                      key=lambda ref: (abs(ref - length), ref), default=length)
        brevity = 1.0 if length >= closest or length == 0 else math.exp(1 - closest / length)
        scores.append(brevity * math.exp(log_precision) if log_precision > -math.inf else 0.0)
    return sum(scores) / len(scores) if scores else 0.0


def load_couplets(system: str) -> tuple[list[tuple[str, str]], int, str]:
    """(parsed couplets, unparsed count, source) for a system; "ref" means the real test couplets."""
    if system == "ref":
        rows = [json.loads(line) for line in TEST_PATH.open(encoding="utf-8")]
        return [(r["misra_1"], r["misra_2"]) for r in rows], 0, str(TEST_PATH)
    local = GENERATIONS_DIR / f"{system}_test.jsonl"
    if local.exists():
        path = local
    else:
        from huggingface_hub import hf_hub_download
        path = Path(hf_hub_download(REPO_ID, f"generations/{system}/test.jsonl", repo_type="dataset"))
    parsed = [parse_couplet(json.loads(line)["output"]) for line in path.open(encoding="utf-8")]
    kept = [c for c in parsed if c is not None]
    return kept, len(parsed) - len(kept), "local" if path == local else "Hub"


def training_vocabulary() -> tuple[set[str], set[tuple[str, ...]]]:
    """Every word and every word 4-gram in the training couplets."""
    vocab: set[str] = set()
    grams: set[tuple[str, ...]] = set()
    for line in TRAIN_PATH.open(encoding="utf-8"):
        row = json.loads(line)
        for misra in (row["misra_1"], row["misra_2"]):
            tokens = words(misra)
            vocab.update(tokens)
            grams.update(ngrams(tokens, COPY_N))
    return vocab, grams


def quality(couplets: list[tuple[str, str]], vocab: set[str], train_grams: set) -> dict:
    """Every quality metric for one system's parsed couplets."""
    tokenized = [[words(m) for m in c] for c in couplets]
    all_words = [w for c in tokenized for m in c for w in m]
    return {
        "couplets": len(tokenized),
        "distinct_2": distinct_2(tokenized),
        "self_bleu": self_bleu(tokenized),
        "repetition": sum(has_repetition(c) for c in tokenized) / len(tokenized),
        "unknown_words": sum(w not in vocab for w in all_words) / len(all_words),
        "copy_rate": sum(copy_overlap(c, train_grams) >= COPY_THRESHOLD for c in tokenized) / len(tokenized),
    }


def main() -> None:
    """Score each named system, write one results file per system, print a table."""
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("systems", nargs="+", help="ref, s0, s1, s2, s3, ...")
    args = parser.parse_args()

    vocab, train_grams = training_vocabulary()
    print(f"training couplets: {len(vocab):,} distinct words, {len(train_grams):,} distinct 4-grams")
    table = {}
    for system in args.systems:
        couplets, unparsed, source = load_couplets(system)
        table[system] = quality(couplets, vocab, train_grams) | {"unparsed": unparsed}
        path = RESULTS_DIR / f"quality_metrics_{system}.json"
        path.write_text(json.dumps({"system": system, "source": source, **table[system]}, indent=1),
                        encoding="utf-8")
        print(f"  {system}: {len(couplets)} couplets scored, {unparsed} unparsed ({source})")

    keys = ["distinct_2", "self_bleu", "repetition", "unknown_words", "copy_rate"]
    print(f"\n  {'':6s}" + "".join(f"{k:>15s}" for k in keys))
    for system, row in table.items():
        print(f"  {system:6s}" + "".join(f"{row[k]:15.3f}" for k in keys))
    print("  higher is better for distinct-2; lower for the rest (copy rate: 4-gram overlap ≥ 0.8)")
    print(f"wrote {RESULTS_DIR}/quality_metrics_<system>.json")


if __name__ == "__main__":
    main()
