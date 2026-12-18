"""Sample test couplets on the local GPU from an adapter saved by src/train/train_lora.py.

Usage:
  python src/generate/generate_local.py --adapter models/qwen2.5-3b-lora-s2 --name s2_3b
  python src/eval/form_metrics.py s2_3b --file data/processed/generations/s2_3b_test.jsonl
  python src/eval/quality_metrics.py s2_3b

Sampling matches the Colab notebooks (temperature 0.8, top-p 0.95, 128 new tokens, seed 13,
one sample per prompt), so the numbers compare directly with S2 on Qwen2.5-0.5B. The base model is
loaded in 4 bits, as in training.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

ROOT = Path(__file__).resolve().parents[2]
FORMATTED_DIR = ROOT / "data" / "processed" / "formatted"
GENERATIONS_DIR = ROOT / "data" / "processed" / "generations"

SEED = 13
BATCH_SIZE = 32
MAX_NEW_TOKENS = 128                 # real couplets run to ~80 tokens; 64 cut off long M2 misras
TEMPERATURE = 0.8
TOP_P = 0.95
KEEP = ("ghazal_id", "sher", "behr", "radif", "qafia", "theme", "prompt", "completion")


def parse_args() -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--adapter", type=Path, required=True, help="folder saved by train_lora.py")
    parser.add_argument("--name", required=True, help="system name for the output, e.g. s2_3b")
    parser.add_argument("--system", default="s2", help="formatted/<system>/test.jsonl to prompt with")
    parser.add_argument("--limit", type=int, default=0, help="only the first N prompts (quick check)")
    return parser.parse_args()


def load_model(adapter: Path) -> tuple:
    """4-bit base model with the adapter, and the adapter's tokenizer (left-padded for batching)."""
    tokenizer = AutoTokenizer.from_pretrained(adapter)
    tokenizer.padding_side = "left"   # batched generation needs the prompts to end together
    base_name = PeftConfig.from_pretrained(adapter).base_model_name_or_path
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    # Hub kernels need Triton, which has no Windows build.
    base = AutoModelForCausalLM.from_pretrained(base_name, quantization_config=quant, dtype=torch.float16,
                                                device_map={"": 0}, use_kernels=False)
    model = PeftModel.from_pretrained(base, adapter)
    model.eval()
    return model, tokenizer


@torch.no_grad()
def generate(model, tokenizer, prompts: list[str], end_id: int) -> list[str]:
    """One sampled couplet per prompt; <sep> is kept so the scorer can split the misras."""
    batch = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    out = model.generate(**batch, max_new_tokens=MAX_NEW_TOKENS, do_sample=True, temperature=TEMPERATURE,
                         top_p=TOP_P, eos_token_id=end_id, pad_token_id=tokenizer.pad_token_id)
    texts = tokenizer.batch_decode(out[:, batch["input_ids"].shape[1]:], skip_special_tokens=False)
    return [t.replace(tokenizer.pad_token, "") for t in texts]


def main() -> None:
    """Generate, write the jsonl and print counts and speed."""
    args = parse_args()
    set_seed(SEED)
    rows = [json.loads(line) for line in (FORMATTED_DIR / args.system / "test.jsonl").open(encoding="utf-8")]
    if args.limit:
        rows = rows[:args.limit]
    model, tokenizer = load_model(args.adapter)
    end_id = tokenizer.convert_tokens_to_ids("<end>")

    outputs, start = [], time.time()
    for i in range(0, len(rows), BATCH_SIZE):
        outputs += generate(model, tokenizer, [r["prompt"] for r in rows[i:i + BATCH_SIZE]], end_id)
        print(f"  {len(outputs)}/{len(rows)}")
    seconds = time.time() - start

    GENERATIONS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = GENERATIONS_DIR / f"{args.name}_test.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for row, output in zip(rows, outputs):
            record = {k: row[k] for k in KEEP} | {"system": args.name, "model": str(args.adapter),
                                                  "sample": 0, "output": output}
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
