"""
Full-Parameter SFT of Qwen3-4B-Instruct for Trading Decision Classification
Uses HuggingFace Trainer + TrainingArguments (no LoRA/PEFT).

Data format: JSONL with chat messages (system/user/assistant).
Labels: BUY, SELL, HOLD
"""

import argparse
import os
import json
import random

import torch
import numpy as np
from datasets import Dataset
from huggingface_hub import login
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_NAME = "Qwen/Qwen3-4B-Instruct-2507"
DATA_DIR = "training"
OUTPUT_DIR = "models/qwen3-trading-full-sft"
SEED = 42

# Training hyperparameters
NUM_EPOCHS = 3
BATCH_SIZE = 8
GRADIENT_ACCUMULATION_STEPS = 4        # effective batch size = 32
LEARNING_RATE = 2e-5                   # lower LR for full fine-tuning
MAX_SEQ_LENGTH = 2048
WARMUP_RATIO = 0.05
WEIGHT_DECAY = 0.01


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(path: str) -> Dataset:
    """Load a single JSONL file into a HuggingFace Dataset."""
    records = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return Dataset.from_dict({"messages": [r["messages"] for r in records]})


def load_data(data_dir: str, article_context: int, price_context: int, label_period: int, samp_method: str):
    """
    Load pre-split train/val/test JSONL files.

    Expects files named: {split}_{article_context}_{price_context}_{label_period}_{samp_method}.jsonl

    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset).
    """
    train_ds = load_jsonl(f"{data_dir}/training/train_{article_context}_{price_context}_{label_period}_{samp_method}.jsonl")
    val_ds = load_jsonl(f"{data_dir}/training/val_{article_context}_{price_context}_{label_period}_{samp_method}.jsonl")
    test_ds = load_jsonl(f"{data_dir}/training/test_{article_context}_{price_context}_{label_period}_{samp_method}.jsonl")

    print(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}, Test samples: {len(test_ds)}")
    return train_ds, val_ds, test_ds


def create_model_and_tokenizer(model_name: str):
    """
    Load the full model (all parameters trainable) and tokenizer.

    Returns:
        Tuple of (model, tokenizer).
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )
    model.config.use_cache = False  # required for gradient checkpointing

    # Ensure all parameters are trainable (full SFT, no freezing)
    for param in model.parameters():
        param.requires_grad = True

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters:     {total:,}")
    print(f"Trainable parameters: {trainable:,} ({trainable / total * 100:.1f}%)")

    return model, tokenizer


# ---------------------------------------------------------------------------
# Tokenisation: apply chat template, mask non-assistant tokens in labels
# ---------------------------------------------------------------------------
IGNORE_INDEX = -100


def preprocess_dataset(dataset: Dataset, tokenizer, max_seq_length: int) -> Dataset:
    """
    Apply the chat template and build input_ids / labels.

    Only the assistant turns are supervised (all other tokens get IGNORE_INDEX
    in labels so they don't contribute to the loss).
    """

    def _tokenize(examples):
        all_input_ids = []
        all_labels = []
        all_attention_mask = []

        for messages in examples["messages"]:
            # Build the full prompt with the chat template
            full_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
            full_enc = tokenizer(
                full_text,
                truncation=True,
                max_length=max_seq_length,
                add_special_tokens=False,
            )
            input_ids = full_enc["input_ids"]

            # Build the prefix up to (but not including) the last assistant turn
            # so we can mask everything before the assistant response
            non_assistant_msgs = messages[:-1]  # all except final assistant turn
            if non_assistant_msgs:
                prefix_text = tokenizer.apply_chat_template(
                    non_assistant_msgs, tokenize=False, add_generation_prompt=True
                )
                prefix_enc = tokenizer(
                    prefix_text,
                    truncation=True,
                    max_length=max_seq_length,
                    add_special_tokens=False,
                )
                prefix_len = len(prefix_enc["input_ids"])
            else:
                prefix_len = 0

            # Labels: IGNORE_INDEX for prefix, real ids for assistant response
            labels = [IGNORE_INDEX] * prefix_len + input_ids[prefix_len:]

            # Truncate to max length
            input_ids = input_ids[:max_seq_length]
            labels = labels[:max_seq_length]
            attention_mask = [1] * len(input_ids)

            all_input_ids.append(input_ids)
            all_labels.append(labels)
            all_attention_mask.append(attention_mask)

        return {
            "input_ids": all_input_ids,
            "labels": all_labels,
            "attention_mask": all_attention_mask,
        }

    dataset = dataset.map(
        _tokenize,
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing",
    )
    return dataset


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train(model, tokenizer, train_ds: Dataset, val_ds: Dataset) -> Trainer:
    """Configure TrainingArguments and run full-parameter SFT."""

    # Tokenize datasets
    print("Tokenizing train set...")
    train_tok = preprocess_dataset(train_ds, tokenizer, MAX_SEQ_LENGTH)
    print("Tokenizing val set...")
    val_tok = preprocess_dataset(val_ds, tokenizer, MAX_SEQ_LENGTH)

    # Data collator handles dynamic padding within each batch
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        pad_to_multiple_of=8,
        label_pad_token_id=IGNORE_INDEX,
    )

    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE * 2,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        warmup_ratio=WARMUP_RATIO,
        weight_decay=WEIGHT_DECAY,
        lr_scheduler_type="cosine",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        # Evaluation & saving
        eval_strategy="steps",
        eval_steps=100,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        # Logging
        logging_steps=10,
        logging_strategy="steps",
        report_to="none",
        # Misc
        max_grad_norm=5.0,
        disable_tqdm=False,
        seed=SEED,
        optim="adamw_torch_fused",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_tok,
        eval_dataset=val_tok,
        data_collator=data_collator,
    )

    trainer.train()
    return trainer


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Full-parameter SFT of Qwen3 for trading classification.")
    parser.add_argument("--samp_method", type=str, default="random", help="Sampling method: 'random' or 'sequential'")
    parser.add_argument("--article_context", type=int, default=5, help="Article context window: 5, 30, or 80")
    parser.add_argument("--price_context", type=int, default=80, help="Price context window: 5, 30, or 80")
    parser.add_argument("--label_period", type=int, default=5, help="Label period: 5, 30, or 80")
    args = parser.parse_args()

    samp_method = args.samp_method
    article_context = args.article_context
    price_context = args.price_context
    label_period = args.label_period

    # Authenticate with HuggingFace
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        login(token=hf_token)
        print("Logged in to HuggingFace.")
    else:
        print("Warning: HF_TOKEN not found. Proceeding without authentication.")

    set_seed(SEED)

    print(f"Loading data from: {DATA_DIR}")
    train_ds, val_ds, test_ds = load_data(DATA_DIR, article_context, price_context, label_period, samp_method)

    print(f"Loading model: {MODEL_NAME}")
    model, tokenizer = create_model_and_tokenizer(MODEL_NAME)

    print("Starting full-parameter SFT...")
    trainer = train(model, tokenizer, train_ds, val_ds)

    # Save final model (full weights, not an adapter)
    final_path = f"{OUTPUT_DIR}/final_{article_context}_{price_context}_{label_period}_{samp_method}"
    trainer.save_model(final_path)
    tokenizer.save_pretrained(final_path)
    print(f"Model saved to {final_path}")

    # Copy trainer_state.json into the final model folder
    state_src = os.path.join(OUTPUT_DIR, "trainer_state.json")
    state_dst = os.path.join(final_path, "trainer_state.json")
    if os.path.exists(state_src):
        import shutil
        shutil.copy2(state_src, state_dst)
        print(f"Trainer state saved to {state_dst}")

        with open(state_dst, "r") as f:
            state = json.load(f)
        log_history = state.get("log_history", [])
        print("\n--- Training Summary ---")
        for entry in log_history:
            parts = [f"step {entry['step']}"]
            if "loss" in entry:
                parts.append(f"train_loss={entry['loss']:.4f}")
            if "eval_loss" in entry:
                parts.append(f"eval_loss={entry['eval_loss']:.4f}")
            if "learning_rate" in entry:
                parts.append(f"lr={entry['learning_rate']:.2e}")
            print("  " + " | ".join(parts))
        print("------------------------\n")
    else:
        print(f"Warning: trainer_state.json not found at {state_src}")

    print("Training complete!")


if __name__ == "__main__":
    main()