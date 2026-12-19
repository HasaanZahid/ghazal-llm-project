"""Sample test couplets on the local GPU from an adapter saved by src/train/train_lora.py.

Usage:
  python src/generate/generate_local.py --adapter models/qwen2.5-3b-lora-s2 --name s2_3b
  python src/eval/form_metrics.py s2_3b --file data/processed/generations/s2_3b_test.jsonl
  python src/eval/quality_metrics.py s2_3b
  # S3-style reranking: 8 samples per prompt, then keep the best by the form checker
  python src/generate/generate_local.py --adapter models/qwen2.5-3b-lora-s2 --name s2_3b --samples 8
  python src/generate/rerank.py --source s2_3b --name test_n8 --out s3_3b \
      --file data/processed/generations/s2_3b_test_n8.jsonl

Sampling matches the Colab notebooks (temperature 0.8, top-p 0.95, 128 new tokens, seed 13,
one sample per prompt), so the numbers compare directly with S2 on Qwen2.5-0.5B. The base model is
loaded as in training (--precision), with the control-token rows rebuilt the same way.
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train.control_tokens import from_model_text, load_map, to_model_text  # noqa: E402
from train.embeddings import add_token_rows  # noqa: E402
from train.train_lora import move_largest_first, needs_resize  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FORMATTED_DIR = ROOT / "data" / "processed" / "formatted"
GENERATIONS_DIR = ROOT / "data" / "processed" / "generations"

SEED = 13
BATCH_SIZE = 32
MAX_NEW_TOKENS = 128                 # real couplets run to ~80 tokens; 64 cut off long M2 misras
TEMPERATURE = 0.8
TOP_P = 0.95
# Whole tokens shaped like markup (<unused7>, <mask>, [multimodal], <|endoftext|>); none belongs in a couplet.
MARKUP_PATTERN = re.compile(r"<[^<>\s]+>|\[[^\[\]\s]+\]")
KEEP = ("ghazal_id", "sher", "behr", "radif", "qafia", "theme", "prompt", "completion")


def parse_args() -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--adapter", type=Path, required=True, help="folder saved by train_lora.py")
    parser.add_argument("--name", required=True, help="system name for the output, e.g. s2_3b")
    parser.add_argument("--system", default="s2", help="formatted/<system>/test.jsonl to prompt with")
    parser.add_argument("--limit", type=int, default=0, help="only the first N prompts (quick check)")
    parser.add_argument("--precision", choices=["4bit", "fp16"], default="4bit",
                        help="how the base model was loaded in training (train_lora.py --precision)")
    parser.add_argument("--samples", type=int, default=1,
                        help="samples per prompt; above 1 writes <name>_test_n<N>.jsonl for rerank.py")
    return parser.parse_args()


def load_model(adapter: Path, precision: str) -> tuple:
    """Base model (loaded as in training) with the adapter, the left-padded tokenizer, and the token map."""
    tokenizer = AutoTokenizer.from_pretrained(adapter)
    tokenizer.padding_side = "left"   # batched generation needs the prompts to end together
    special_tokens = json.loads((FORMATTED_DIR / "special_tokens.json").read_text(encoding="utf-8"))
    mapping = load_map(adapter, special_tokens)
    base_name = PeftConfig.from_pretrained(adapter).base_model_name_or_path
    # Hub kernels need Triton, which has no Windows build.
    common = {"dtype": torch.float16, "use_kernels": False}
    if precision == "4bit":
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
        base = AutoModelForCausalLM.from_pretrained(base_name, quantization_config=quant,
                                                    device_map={"": 0}, **common)
    elif needs_resize(base_name, tokenizer):
        base = AutoModelForCausalLM.from_pretrained(base_name, **common)  # resized on the CPU, as in training
    else:
        base = AutoModelForCausalLM.from_pretrained(base_name, device_map={"": 0}, **common)
    # With LoRA on the embeddings the mean-initialised control rows are not in the adapter.
    add_token_rows(base, len(tokenizer), tokenizer.convert_tokens_to_ids(list(mapping.values())))
    if base.device.type != "cuda":
        move_largest_first(base)
    model = PeftModel.from_pretrained(base, adapter)
    model.eval()
    return model, tokenizer, mapping


def banned_token_ids(tokenizer, mapping: dict[str, str]) -> list[int]:
    """Special and reserved tokens the couplet must not contain: all but our own control tokens.

    A briefly trained Gemma wrote its built-in <mask> and [multimodal] (ids 4 and 5, next to the
    reserved tokens holding <sep> and <end>) where <sep> belonged.
    """
    allowed = set(tokenizer.convert_tokens_to_ids(list(mapping.values())))
    # By shape, not by flag: Gemma's [multimodal] is an ordinary vocabulary entry, neither special nor added.
    markup = [i for token, i in tokenizer.get_vocab().items() if MARKUP_PATTERN.fullmatch(token)]
    return sorted((set(tokenizer.all_special_ids) | set(markup)) - allowed)


@torch.no_grad()
def generate(model, tokenizer, mapping: dict[str, str], prompts: list[str], banned: list[int]) -> list[str]:
    """One sampled couplet per prompt; <sep> is kept so the scorer can split the misras."""
    bos = tokenizer.bos_token or ""   # Gemma expects BOS, as in training; Qwen has none
    texts = [bos + to_model_text(p, mapping) for p in prompts]
    batch = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    end_id = tokenizer.convert_tokens_to_ids(mapping["<end>"])
    out = model.generate(**batch, max_new_tokens=MAX_NEW_TOKENS, do_sample=True, temperature=TEMPERATURE,
                         top_p=TOP_P, eos_token_id=end_id, pad_token_id=tokenizer.pad_token_id,
                         suppress_tokens=banned)
    decoded = tokenizer.batch_decode(out[:, batch["input_ids"].shape[1]:], skip_special_tokens=False)
    return [from_model_text(t.replace(tokenizer.pad_token, ""), mapping) for t in decoded]


def main() -> None:
    """Generate, write the jsonl and print counts and speed."""
    args = parse_args()
    set_seed(SEED)
    rows = [json.loads(line) for line in (FORMATTED_DIR / args.system / "test.jsonl").open(encoding="utf-8")]
    if args.limit:
        rows = rows[:args.limit]
    model, tokenizer, mapping = load_model(args.adapter, args.precision)
    banned = banned_token_ids(tokenizer, mapping)
    # Each prompt repeated, samples next to each other; with one sample this is the plain test set.
    jobs = [(row, sample) for row in rows for sample in range(args.samples)]

    outputs, start = [], time.time()
    for i in range(0, len(jobs), BATCH_SIZE):
        prompts = [row["prompt"] for row, _ in jobs[i:i + BATCH_SIZE]]
        outputs += generate(model, tokenizer, mapping, prompts, banned)
        print(f"  {len(outputs)}/{len(jobs)}", flush=True)
    seconds = time.time() - start

    GENERATIONS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.samples == 1 else f"_n{args.samples}"
    out_path = GENERATIONS_DIR / f"{args.name}_test{suffix}.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for (row, sample), output in zip(jobs, outputs):
            record = {k: row[k] for k in KEEP} | {"system": args.name, "model": str(args.adapter),
                                                  "sample": sample, "output": output}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    n = len(outputs)
    with_sep = sum("<sep>" in o for o in outputs)
    with_end = sum("<end>" in o for o in outputs)
    print(f"\n{args.name}: {n} couplets from {args.adapter}")
    print(f"  with <sep> {with_sep} ({with_sep / n:.0%}), ended with <end> {with_end} ({with_end / n:.0%})")
    print(f"  {seconds / n:.2f} s per couplet")
    print(f"  wrote {out_path}")


if __name__ == "__main__":
    main()
