"""Score couplets with a separate Urdu LM and with LaBSE (CLAUDE.md, Metrics → Quality).

Usage:  python src/eval/fluency_metrics.py ref s0 s1 s2 s3

Couplets are loaded and parsed exactly as in quality_metrics.py ("ref" = the real test couplets).
  perplexity      exp(mean token loss) of "misra 1\\nmisra 2" under PPL_MODEL, pooled over all tokens;
                  lower = more like ordinary Urdu text. Also the median per-couplet perplexity, which
                  a few garbled couplets can't dominate.
  labse           cosine similarity of the LaBSE embeddings of misra 1 and misra 2: whether the two
                  lines are about the same thing (real couplets set the reference level).
PPL_MODEL is not Qwen, so the scorer doesn't share the generators' training or tokenizer. It was picked
from three Urdu-capable LMs as the one that best separates real couplets from word-shuffled ones.
"""
import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.form_metrics import RESULTS_DIR  # noqa: E402
from eval.quality_metrics import load_couplets  # noqa: E402

PPL_MODEL = "facebook/xglm-564M"
LABSE_MODEL = "setu4993/LaBSE"       # transformers port of LaBSE; its pooler output is the sentence embedding
BATCH_SIZE = 32
GPU_MEMORY_FRACTION = 0.9            # stops Windows spilling PyTorch's cache into system RAM


class PerplexityScorer:
    """Token losses of couplets under a causal LM."""

    def __init__(self, name: str) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16, use_kernels=False)
        self.model.to("cuda").eval()

    @torch.no_grad()
    def losses(self, texts: list[str]) -> list[tuple[float, int]]:
        """(summed loss, predicted tokens) per text."""
        batch = self.tokenizer(texts, return_tensors="pt", padding=True).to("cuda")
        logits = self.model(**batch).logits[:, :-1].float()
        targets = batch["input_ids"][:, 1:]
        mask = batch["attention_mask"][:, 1:].float()
        token_loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), targets, reduction="none")
        summed = (token_loss * mask).sum(dim=1)
        return list(zip(summed.tolist(), mask.sum(dim=1).int().tolist()))


class LabseScorer:
    """Sentence embeddings from LaBSE."""

    def __init__(self, name: str) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name, use_kernels=False).to("cuda").eval()

    @torch.no_grad()
    def embed(self, texts: list[str]) -> torch.Tensor:
        """L2-normalised embeddings, one row per text."""
        batch = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True).to("cuda")
        return torch.nn.functional.normalize(self.model(**batch).pooler_output, dim=-1)


def batches(items: list, size: int) -> list[list]:
    """Consecutive chunks of at most size items."""
    return [items[i:i + size] for i in range(0, len(items), size)]


def fluency(couplets: list[tuple[str, str]], ppl: PerplexityScorer, labse: LabseScorer) -> dict:
    """Pooled and median perplexity, and mean misra-to-misra LaBSE similarity."""
    losses = []
    for chunk in batches([f"{m1}\n{m2}" for m1, m2 in couplets], BATCH_SIZE):
        losses += ppl.losses(chunk)
    similarities = []
    for chunk in batches(couplets, BATCH_SIZE):
        first = labse.embed([m1 for m1, _ in chunk])
        second = labse.embed([m2 for _, m2 in chunk])
        similarities += (first * second).sum(dim=1).tolist()
    total_loss = sum(loss for loss, _ in losses)
    total_tokens = sum(n for _, n in losses)
    return {
        "couplets": len(couplets),
        "perplexity": math.exp(total_loss / total_tokens),
        "perplexity_median": statistics.median(math.exp(loss / n) for loss, n in losses),
        "labse": statistics.mean(similarities),
    }


def main() -> None:
    """Score each named system, write one results file per system, print a table."""
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("systems", nargs="+", help="ref, s0, s1, s2, s3, ...")
    args = parser.parse_args()

    torch.cuda.set_per_process_memory_fraction(GPU_MEMORY_FRACTION)
    ppl, labse = PerplexityScorer(PPL_MODEL), LabseScorer(LABSE_MODEL)
    ppl.tokenizer.padding_side = "right"
    table = {}
    for system in args.systems:
        couplets, unparsed, source = load_couplets(system)
        table[system] = fluency(couplets, ppl, labse) | {"unparsed": unparsed}
        path = RESULTS_DIR / f"fluency_metrics_{system}.json"
        record = {"system": system, "source": source, "ppl_model": PPL_MODEL, "labse_model": LABSE_MODEL}
        path.write_text(json.dumps(record | table[system], indent=1), encoding="utf-8")
        print(f"  {system}: {len(couplets)} couplets scored, {unparsed} unparsed ({source})")

    keys = ["perplexity", "perplexity_median", "labse"]
    print(f"\n  {'':18s}" + "".join(f"{k:>19s}" for k in keys))
    for system, row in table.items():
        print(f"  {system:18s}" + "".join(f"{row[k]:19.3f}" for k in keys))
    print(f"  perplexity under {PPL_MODEL} (lower = more ordinary Urdu); LaBSE misra 1 vs 2 (cosine)")
    print(f"wrote {RESULTS_DIR / 'fluency_metrics_<system>.json'}")


if __name__ == "__main__":
    main()
