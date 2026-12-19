"""Train a LoRA adapter on the local GPU.

Usage:
  python src/train/train_lora.py --base-model google/gemma-4-E2B --precision fp16 --embeddings lora \\
      --micro-batch 8 --gradient-checkpointing --max-steps 100                       # trial
  python src/train/train_lora.py --base-model Qwen/Qwen2.5-0.5B --embeddings full     # full run

Recipe of notebooks/train_lora.ipynb: LoRA rank 16 on all projections, 2 epochs, lr 2e-4, batch 16,
loss on the completion only, new control tokens start at the mean embedding. Options for larger
models on 16 GB:
  --precision    4bit (NF4 weights, fp16 compute) or fp16 weights. On 0.5B, 4-bit cost ~6 meter points.
  --embeddings   how the embedding and output layers learn:
                   rows  only the 14 new token rows (tied input/output), cheapest
                   full  full copies of embed_tokens and lm_head, as in the Colab runs (+4 meter
                         points on 0.5B over rows), but ~6 GB of optimizer state for a 262k vocabulary
                   lora  LoRA on embed_tokens and lm_head: every word gets a small trainable change
                         on both sides, for a few million parameters
  --micro-batch  smaller forward passes with gradient accumulation; the effective batch stays 16
Turing has no bf16, so compute is fp16 throughout.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train.control_tokens import control_map, save_map, to_model_text  # noqa: E402
from train.embeddings import add_token_rows  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FORMATTED_DIR = ROOT / "data" / "processed" / "formatted"
MODELS_DIR = ROOT / "models"

SEED = 13
MAX_LENGTH = 128                     # prompt + couplet in tokens; longer rows are counted
LORA_RANK, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
EMBEDDING_LAYERS = ["embed_tokens", "lm_head"]
SKIPPED_ENCODERS = ["vision_tower", "audio_tower", "embed_vision", "embed_audio"]   # Gemma 4's non-text parts
EPOCHS = 2
LEARNING_RATE = 2e-4
BATCH_SIZE = 16
WARMUP_RATIO = 0.03
LOGGING_STEPS = 10
# On Windows the driver lends system RAM instead of raising out-of-memory, so PyTorch's cache would
# grow past the card into slow shared memory. A cap makes it free its cache and stay on the GPU.
GPU_MEMORY_FRACTION = 0.9
EMBEDDING_SUFFIX = {"rows": "", "full": "-emb", "lora": "-embl"}
PRECISION_SUFFIX = {"4bit": "", "fp16": "-fp16"}


def parse_args() -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--system", default="s2", help="formatted/<system>: s2, s1, s2_no_behr, s2_no_qafia")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-3B")
    parser.add_argument("--precision", choices=sorted(PRECISION_SUFFIX), default="4bit")
    parser.add_argument("--embeddings", choices=sorted(EMBEDDING_SUFFIX), default="rows")
    parser.add_argument("--micro-batch", type=int, default=BATCH_SIZE, help=f"divides {BATCH_SIZE}")
    parser.add_argument("--max-steps", type=int, default=-1, help="stop early (trial run); -1 = full epochs")
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--gradient-checkpointing", action="store_true", help="less memory, ~30%% slower")
    args = parser.parse_args()
    if BATCH_SIZE % args.micro_batch:
        parser.error(f"--micro-batch must divide {BATCH_SIZE}")
    return args


def run_name(args: argparse.Namespace) -> str:
    """Folder name for the adapter, e.g. qwen2.5-3b-lora-s2 or gemma-4-e2b-lora-s2-fp16-embl."""
    model = args.base_model.split("/")[-1].lower()
    return (f"{model}-lora-{args.system}{PRECISION_SUFFIX[args.precision]}"
            f"{EMBEDDING_SUFFIX[args.embeddings]}")


def load_tokenizer(base_model: str, special_tokens: list[str]) -> tuple[AutoTokenizer, dict[str, str]]:
    """Base tokenizer with the control tokens registered, and how they map to its strings."""
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    mapping = control_map(tokenizer.get_vocab(), special_tokens)
    tokenizer.add_special_tokens({"additional_special_tokens": list(mapping.values())})
    return tokenizer, mapping


def load_model(args: argparse.Namespace, tokenizer: AutoTokenizer, new_ids: list[int]):
    """Base model with room for the new tokens, their rows set to the mean embedding."""
    # Hub kernels are on by default in transformers 5, but the Liger ones need Triton, which has no Windows build.
    common = {"dtype": torch.float16, "use_kernels": False}
    if args.precision == "4bit":
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
        model = AutoModelForCausalLM.from_pretrained(args.base_model, quantization_config=quant,
                                                     device_map={"": 0}, **common)
    elif needs_resize(args.base_model, tokenizer):
        # On the CPU first: resizing copies the embedding tables, which wouldn't fit twice on the GPU.
        model = AutoModelForCausalLM.from_pretrained(args.base_model, **common)
    else:
        # Straight onto the GPU: staging a large model in RAM can exceed Windows' commit limit.
        model = AutoModelForCausalLM.from_pretrained(args.base_model, device_map={"": 0}, **common)
    # Untrained rows would otherwise be arbitrary; the embedding is never quantized, so it can be edited.
    add_token_rows(model, len(tokenizer), new_ids)
    if args.precision == "4bit":
        return prepare_model_for_kbit_training(model, use_gradient_checkpointing=args.gradient_checkpointing)
    if model.device.type != "cuda":
        move_largest_first(model)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    return model


def needs_resize(base_model: str, tokenizer: AutoTokenizer) -> bool:
    """Whether the control tokens need rows beyond the model's embedding table."""
    return len(tokenizer) > AutoConfig.from_pretrained(base_model).get_text_config().vocab_size


def move_largest_first(model) -> None:
    """Move a model to the GPU, its biggest tensors first.

    Gemma's per-layer embedding table is one 4.4 GiB tensor; moved last, it failed to find a
    contiguous block in a GPU already holding the rest of the model.
    """
    for param in sorted(model.parameters(), key=lambda p: p.numel(), reverse=True):
        param.data = param.data.to("cuda")
    model.to("cuda")   # buffers, and anything sharing storage


def lora_config(embeddings: str, new_ids: list[int]) -> LoraConfig:
    """LoRA on every language-model projection, plus the chosen way of training the embeddings.

    The target is a pattern rather than a list of names because Gemma 4 also holds vision and audio
    encoders whose layers are called q_proj etc.; those are never used here and PEFT can't adapt them.
    """
    projections = "|".join(LORA_TARGETS)
    pattern = rf"^(?!.*(?:{'|'.join(SKIPPED_ENCODERS)})).*\.(?:{projections})$"
    options: dict = {}
    if embeddings == "rows":
        options["trainable_token_indices"] = {"embed_tokens": new_ids}
    elif embeddings == "full":
        options["modules_to_save"] = EMBEDDING_LAYERS
    else:
        # Exact names: Gemma's per-layer table "embed_tokens_per_layer" must not match.
        pattern += r"|^(?:.*\.)?embed_tokens$|^(?:.*\.)?lm_head$"
    return LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                      target_modules=pattern, task_type="CAUSAL_LM", **options)


def bos_ids(tokenizer: AutoTokenizer) -> list[int]:
    """The BOS token, for models that expect one (Gemma); Qwen has none."""
    return [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []


def tokenize_row(tokenizer: AutoTokenizer, mapping: dict[str, str], row: dict) -> dict:
    """BOS + prompt + completion ids, with the prompt masked out of the loss."""
    prompt_text = to_model_text(row["prompt"], mapping)
    completion_text = to_model_text(row["completion"], mapping)
    prompt = bos_ids(tokenizer) + tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    completion = tokenizer(completion_text, add_special_tokens=False)["input_ids"]
    ids = (prompt + completion)[:MAX_LENGTH]
    labels = ([-100] * len(prompt) + completion)[:MAX_LENGTH]
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels,
            "truncated": len(prompt) + len(completion) > MAX_LENGTH}


def load_splits(system: str, tokenizer: AutoTokenizer, mapping: dict[str, str]) -> tuple:
    """Tokenized train and val splits and the number of truncated rows."""
    files = {split: str(FORMATTED_DIR / system / f"{split}.jsonl") for split in ("train", "val")}
    data = load_dataset("json", data_files=files)
    columns = data["train"].column_names
    data = data.map(lambda row: tokenize_row(tokenizer, mapping, row), remove_columns=columns)
    truncated = sum(data["train"]["truncated"]) + sum(data["val"]["truncated"])
    data = data.remove_columns("truncated")
    return data["train"], data["val"], truncated


def main() -> None:
    """Train, save the adapter, and print timing and memory."""
    args = parse_args()
    set_seed(SEED)
    torch.cuda.set_per_process_memory_fraction(GPU_MEMORY_FRACTION)
    special_tokens = json.loads((FORMATTED_DIR / "special_tokens.json").read_text(encoding="utf-8"))
    tokenizer, mapping = load_tokenizer(args.base_model, special_tokens)
    new_ids = tokenizer.convert_tokens_to_ids(list(mapping.values()))
    train, val, truncated = load_splits(args.system, tokenizer, mapping)

    model = get_peft_model(load_model(args, tokenizer, new_ids), lora_config(args.embeddings, new_ids))
    model.print_trainable_parameters()

    full_steps = math.ceil(len(train) / BATCH_SIZE) * EPOCHS
    name = run_name(args)
    out_dir = MODELS_DIR / name
    trial = args.max_steps > 0
    training_args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"), num_train_epochs=EPOCHS, max_steps=args.max_steps,
        learning_rate=args.learning_rate, per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=BATCH_SIZE // args.micro_batch,
        per_device_eval_batch_size=args.micro_batch, warmup_steps=int(WARMUP_RATIO * full_steps),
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
    save_map(mapping, out_dir)

    per_step = seconds / steps_done
    print(f"\n{name}  ({'trial' if trial else 'full run'})")
    print(f"  rows: train {len(train)}, val {len(val)}, truncated {truncated}")
    print(f"  steps: {steps_done} of {full_steps} for {EPOCHS} epochs; {per_step:.2f} s/step; "
          f"learning rate {args.learning_rate:g}; micro-batch {args.micro_batch}")
    print(f"  train loss {result.training_loss:.3f}, val loss {val_loss:.3f}")
    print(f"  peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB "
          f"of {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f}")
    print(f"  full run estimate: {per_step * full_steps / 3600:.1f} h of training")
    print(f"  adapter saved to {out_dir}")


if __name__ == "__main__":
    main()
