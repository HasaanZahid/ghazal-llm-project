"""Train a LoRA adapter on the local GPU (QLoRA for models too big for fp32 on 16 GB).

Usage:
  python src/train/train_lora.py --system s2 --base-model Qwen/Qwen2.5-3B --max-steps 100   # trial
  python src/train/train_lora.py --system s2 --base-model Qwen/Qwen2.5-3B                   # full run

Same recipe as notebooks/train_lora.ipynb (LoRA rank 16 on all projections, 2 epochs, lr 2e-4,
batch 16, loss on the completion only, new tokens start at the mean embedding), with two changes
so a 3B model fits in 16 GB:
- the base model is loaded in 4 bits (NF4) and computes in fp16 (Turing has no bf16);
- only the 14 new token rows of the (tied) embedding are trained, not full copies of
  embed_tokens and lm_head, which for 3B would need ~5 GB of optimizer state each.
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed)

ROOT = Path(__file__).resolve().parents[2]
FORMATTED_DIR = ROOT / "data" / "processed" / "formatted"
MODELS_DIR = ROOT / "models"

SEED = 13
MAX_LENGTH = 128                     # prompt + couplet in tokens; longer rows are counted
LORA_RANK, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
EPOCHS = 2
LEARNING_RATE = 2e-4
BATCH_SIZE = 16
WARMUP_RATIO = 0.03
LOGGING_STEPS = 10
# On Windows the driver lends system RAM instead of raising out-of-memory, so PyTorch's cache would
# grow past the card into slow shared memory. A cap makes it free its cache and stay on the GPU.
GPU_MEMORY_FRACTION = 0.9


def parse_args() -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--system", default="s2", help="formatted/<system>: s2, s1, s2_no_behr, s2_no_qafia")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-3B")
    parser.add_argument("--max-steps", type=int, default=-1, help="stop early (trial run); -1 = full epochs")
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--train-embeddings", action="store_true",
                        help="train full embed_tokens and lm_head (as the Colab notebook) instead of the new rows")
    parser.add_argument("--gradient-checkpointing", action="store_true", help="less memory, ~30%% slower")
    return parser.parse_args()


def run_name(base_model: str, system: str, train_embeddings: bool) -> str:
    """Folder name for the adapter, e.g. qwen2.5-3b-lora-s2 or qwen2.5-0.5b-lora-s2-emb."""
    suffix = "-emb" if train_embeddings else ""
    return f"{base_model.split('/')[-1].lower()}-lora-{system}{suffix}"


def load_tokenizer(base_model: str, special_tokens: list[str]) -> AutoTokenizer:
    """Base tokenizer plus the control tokens."""
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})
    return tokenizer


def load_model(base_model: str, tokenizer: AutoTokenizer, new_ids: list[int], checkpointing: bool):
    """4-bit base model with the new token rows set to the mean embedding."""
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    # Hub kernels are on by default in transformers 5, but the Liger ones need Triton, which has no Windows build.
    model = AutoModelForCausalLM.from_pretrained(base_model, quantization_config=quant, dtype=torch.float16,
                                                 device_map={"": 0}, use_kernels=False)
    if len(tokenizer) > model.get_input_embeddings().weight.shape[0]:
        model.resize_token_embeddings(len(tokenizer))
    # Untrained rows would otherwise be arbitrary; the embedding is not quantized, so it can be edited.
    base_vocab = min(new_ids)
    with torch.no_grad():
        emb = model.get_input_embeddings().weight
        emb[new_ids] = emb[:base_vocab].float().mean(dim=0).to(emb.dtype)
    return prepare_model_for_kbit_training(model, use_gradient_checkpointing=checkpointing)


def tokenize_row(tokenizer: AutoTokenizer, row: dict) -> dict:
    """Prompt + completion ids, with the prompt masked out of the loss."""
    prompt = tokenizer(row["prompt"], add_special_tokens=False)["input_ids"]
    completion = tokenizer(row["completion"], add_special_tokens=False)["input_ids"]
    ids = (prompt + completion)[:MAX_LENGTH]
    labels = ([-100] * len(prompt) + completion)[:MAX_LENGTH]
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels,
            "truncated": len(prompt) + len(completion) > MAX_LENGTH}


def load_splits(system: str, tokenizer: AutoTokenizer) -> tuple:
    """Tokenized train and val splits and the number of truncated rows."""
    files = {split: str(FORMATTED_DIR / system / f"{split}.jsonl") for split in ("train", "val")}
    data = load_dataset("json", data_files=files)
    columns = data["train"].column_names
    data = data.map(lambda row: tokenize_row(tokenizer, row), remove_columns=columns)
    truncated = sum(data["train"]["truncated"]) + sum(data["val"]["truncated"])
    data = data.remove_columns("truncated")
    return data["train"], data["val"], truncated


def main() -> None:
    """Train, save the adapter, and print timing and memory."""
    args = parse_args()
    set_seed(SEED)
    torch.cuda.set_per_process_memory_fraction(GPU_MEMORY_FRACTION)
    special_tokens = json.loads((FORMATTED_DIR / "special_tokens.json").read_text(encoding="utf-8"))
    tokenizer = load_tokenizer(args.base_model, special_tokens)
    new_ids = tokenizer.convert_tokens_to_ids(special_tokens)
    train, val, truncated = load_splits(args.system, tokenizer)

    model = load_model(args.base_model, tokenizer, new_ids, args.gradient_checkpointing)
    if args.train_embeddings:
        embedding_options = {"modules_to_save": ["embed_tokens", "lm_head"]}
    else:
        embedding_options = {"trainable_token_indices": {"embed_tokens": new_ids}}
    lora = LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                      target_modules=LORA_TARGETS, task_type="CAUSAL_LM", **embedding_options)
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    full_steps = math.ceil(len(train) / BATCH_SIZE) * EPOCHS
    out_dir = MODELS_DIR / run_name(args.base_model, args.system, args.train_embeddings)
    trial = args.max_steps > 0
    training_args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"), num_train_epochs=EPOCHS, max_steps=args.max_steps,
        learning_rate=args.learning_rate, per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE, warmup_steps=int(WARMUP_RATIO * full_steps),
        lr_scheduler_type="cosine", fp16=True, eval_strategy="no" if trial else "epoch",
        save_strategy="no", logging_steps=LOGGING_STEPS, report_to="none", seed=SEED,
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=train, eval_dataset=val,
                      data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100))
    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    result = trainer.train()
    seconds = time.time() - start
    steps_done = result.global_step
    val_loss = trainer.evaluate()["eval_loss"]

    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    per_step = seconds / steps_done
    print(f"\n{run_name(args.base_model, args.system, args.train_embeddings)}  ({'trial' if trial else 'full run'})")
    print(f"  rows: train {len(train)}, val {len(val)}, truncated {truncated}")
    print(f"  steps: {steps_done} of {full_steps} for {EPOCHS} epochs; {per_step:.2f} s/step; "
          f"learning rate {args.learning_rate:g}")
    print(f"  train loss {result.training_loss:.3f}, val loss {val_loss:.3f}")
    print(f"  peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB "
          f"of {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f}")
    print(f"  full run estimate: {per_step * full_steps / 3600:.1f} h of training")
    print(f"  adapter saved to {out_dir}")


if __name__ == "__main__":
    main()
