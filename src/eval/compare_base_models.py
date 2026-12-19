"""Measure how well candidate base models already know Urdu, before any fine-tuning.

Usage:  python src/eval/compare_base_models.py [--delete-after]

On the 500 real test couplets ("misra 1\\nmisra 2"), for each model:
  chars/token    characters per token: how efficiently the tokenizer splits Urdu (higher = better);
                 every extra token per word is capacity spent rebuilding words
  bpc            bits per character of the real couplets: how predictable real Urdu verse is to the
                 model. Unlike perplexity it doesn't depend on the tokenizer, so models compare fairly.
  bpc shuffled   the same with each misra's words shuffled; the gap to bpc shows how much the model
                 relies on Urdu word order (its grammar), not just on knowing the words
--delete-after removes each model from the Hugging Face cache after scoring, unless it was cached
before the run (disk space is short).
"""
import argparse
import json
import math
import random
import sys
import traceback
from pathlib import Path

import torch
from huggingface_hub import scan_cache_dir
from transformers import AutoModelForCausalLM, AutoTokenizer

TEST_PATH = Path("data/processed/splits/test.jsonl")
RESULTS_PATH = Path("results/base_model_comparison.json")
CANDIDATES = [
    "Qwen/Qwen2.5-0.5B",        # current base
    "Qwen/Qwen2.5-3B",
    "Qwen/Qwen3-1.7B-Base",
    "Qwen/Qwen3.5-0.8B-Base",
    "Qwen/Qwen3.5-2B-Base",
    "Qwen/Qwen3.5-4B-Base",
    "google/gemma-4-E2B",
    "CohereLabs/tiny-aya-base",  # gated: needs the licence accepted on its Hugging Face page
]
BATCH_SIZE = 8
SEED = 0
GPU_MEMORY_FRACTION = 0.9        # stops Windows spilling PyTorch's cache into system RAM


def load_couplets() -> list[str]:
    """The real test couplets as two-line strings."""
    rows = [json.loads(line) for line in TEST_PATH.open(encoding="utf-8")]
    return [f"{r['misra_1']}\n{r['misra_2']}" for r in rows]


def shuffle_words(couplet: str, rng: random.Random) -> str:
    """The same couplet with each misra's words in random order."""
    lines = []
    for misra in couplet.split("\n"):
        words = misra.split()
        rng.shuffle(words)
        lines.append(" ".join(words))
    return "\n".join(lines)


def cached_models() -> set[str]:
    """Model repos already in the Hugging Face cache."""
    return {r.repo_id for r in scan_cache_dir().repos if r.repo_type == "model"}


def delete_from_cache(model_id: str) -> None:
    """Remove every cached revision of one model."""
    info = scan_cache_dir()
    revisions = [rev.commit_hash for r in info.repos if r.repo_id == model_id for rev in r.revisions]
    info.delete_revisions(*revisions).execute()


@torch.no_grad()
def bits_per_char(model, tokenizer, couplets: list[str]) -> tuple[float, float]:
    """(bits per character, characters per token) over all couplets.

    Each couplet follows a newline (and the BOS token if the model has one) so its first word is
    predicted too, the same way for every model.
    """
    prefix = (tokenizer.bos_token or "") + "\n"
    total_bits, total_chars, total_tokens = 0.0, 0, 0
    for i in range(0, len(couplets), BATCH_SIZE):
        chunk = couplets[i:i + BATCH_SIZE]
        batch = tokenizer([prefix + c for c in chunk], return_tensors="pt", padding=True,
                          add_special_tokens=False).to("cuda")
        logits = model(**batch).logits[:, :-1].float()
        targets = batch["input_ids"][:, 1:]
        mask = batch["attention_mask"][:, 1:].float()
        loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), targets, reduction="none")
        total_bits += (loss * mask).sum().item() / math.log(2)
        total_chars += sum(len(c) for c in chunk)
        total_tokens += sum(len(tokenizer(c, add_special_tokens=False)["input_ids"]) for c in chunk)
    return total_bits / total_chars, total_chars / total_tokens


def score_model(model_id: str, couplets: list[str], shuffled: list[str]) -> dict:
    """bpc on real and shuffled couplets, chars/token and size for one model."""
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # fp16 because Turing has no bf16; a NaN result below flags a model that overflows in fp16.
    # Loading straight onto the GPU avoids a second copy, which ran a 4B model out of memory.
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, use_kernels=False,
                                                 device_map={"": 0})
    model.eval()
    params = sum(p.numel() for p in model.parameters())
    bpc, chars_per_token = bits_per_char(model, tokenizer, couplets)
    bpc_shuffled, _ = bits_per_char(model, tokenizer, shuffled)
    del model
    torch.cuda.empty_cache()
    return {"params_b": params / 1e9, "chars_per_token": chars_per_token, "bpc": bpc,
            "bpc_shuffled": bpc_shuffled, "order_gap": bpc_shuffled - bpc}


def main() -> None:
    """Score every candidate, write results/base_model_comparison.json, print a ranked table."""
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--delete-after", action="store_true", help="free disk after each model")
    args = parser.parse_args()

    torch.cuda.set_per_process_memory_fraction(GPU_MEMORY_FRACTION)
    couplets = load_couplets()
    rng = random.Random(SEED)
    shuffled = [shuffle_words(c, rng) for c in couplets]
    already_cached = cached_models()
    results, failed = {}, {}
    if RESULTS_PATH.exists():  # resume: keep models scored in an earlier run
        results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))["models"]
    for model_id in CANDIDATES:
        if model_id in results:
            continue
        print(f"scoring {model_id} ...", flush=True)
        try:
            results[model_id] = score_model(model_id, couplets, shuffled)
        except Exception as error:  # a gated or unsupported model shouldn't stop the others
            failed[model_id] = f"{type(error).__name__}: {str(error).splitlines()[0][:200]}"
            print(f"  failed: {failed[model_id]}", flush=True)
            traceback.print_exc()
            torch.cuda.empty_cache()
        if args.delete_after and model_id not in already_cached and model_id in cached_models():
            delete_from_cache(model_id)
        RESULTS_PATH.write_text(json.dumps({"couplets": len(couplets), "models": results, "failed": failed},
                                           indent=1), encoding="utf-8")

    print(f"\n{len(couplets)} real test couplets; ranked by bits per character (lower = knows Urdu better)")
    print(f"  {'model':28s}{'params':>8s}{'chars/tok':>11s}{'bpc':>8s}{'shuffled':>10s}{'gap':>7s}")
    for model_id, r in sorted(results.items(), key=lambda item: item[1]["bpc"]):
        print(f"  {model_id:28s}{r['params_b']:7.2f}B{r['chars_per_token']:11.2f}{r['bpc']:8.3f}"
              f"{r['bpc_shuffled']:10.3f}{r['order_gap']:7.3f}")
    for model_id, reason in failed.items():
        print(f"  {model_id:28s} failed: {reason}")
    print(f"scored {len(results)}, failed {len(failed)}; wrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
