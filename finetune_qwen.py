"""
Fine-tuning Qwen3-4B-Instruct for Trading Decision Classification
Uses LoRA (Low-Rank Adaptation) via PEFT + HuggingFace Trainer.

Data format: JSONL with chat messages (system/user/assistant).
Labels: BUY, SELL, HOLD

Truncation strategy:
  1. Tokenize the assistant (label) turn first — never truncate it.
  2. Tokenize the prompt (system + user) and truncate from the LEFT
     so that prompt + label fits within MAX_SEQ_LENGTH.
  3. Mask the prompt tokens with IGNORE_INDEX in labels so only the
     assistant response contributes to the loss.
"""

import argparse
import os
import json
import random
import re
import shutil

import torch
import numpy as np
from datasets import Dataset
from huggingface_hub import login
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_NAME = "Qwen/Qwen3-4B-Instruct-2507"
DATA_DIR = "training"
OUTPUT_DIR = "models/qwen3-trading"
SEED = 42

# Training hyperparameters
NUM_EPOCHS = 2
BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 8        # effective batch size = 32
LEARNING_RATE = 5e-5
MAX_SEQ_LENGTH = 4096
WARMUP_RATIO = 0.15
WEIGHT_DECAY = 0.03

# LoRA hyperparameters
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.1
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]

IGNORE_INDEX = -100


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


def load_data(
    data_dir: str,
    article_context: int,
    price_context: int,
    label_period: int,
    samp_method: str,
):
    """
    Load pre-split train/val/test JSONL files.

    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset).
    """
    stem = f"{article_context}_{price_context}_{label_period}_{samp_method}"
    train_ds = load_jsonl(f"{data_dir}/training/train_{stem}.jsonl")
    val_ds = load_jsonl(f"{data_dir}/training/val_{stem}.jsonl")
    test_ds = load_jsonl(f"{data_dir}/training/test_{stem}.jsonl")

    print(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}, Test samples: {len(test_ds)}")
    return train_ds, val_ds, test_ds


def create_model_and_tokenizer(model_name: str):
    """
    Load the base model with 4-bit quantization and apply LoRA.

    Returns:
        Tuple of (model, tokenizer).
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )
    model.config.use_cache = False

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model, tokenizer


# ---------------------------------------------------------------------------
# Tokenisation with safe prompt-only truncation
# ---------------------------------------------------------------------------
def preprocess_dataset(
    dataset: Dataset,
    tokenizer,
    max_seq_length: int,
) -> Dataset:
    """
    Tokenize chat messages with a label-safe truncation strategy:

    1. Separate each sample into prompt messages (system + user) and
       the assistant (label) message.
    2. Tokenize the label — this is never truncated.
    3. Tokenize the prompt — if prompt + label exceed max_seq_length,
       truncate the prompt from the LEFT so the most recent context
       (closest to the label) is preserved.
    4. Concatenate prompt_ids + label_ids as input_ids.
    5. Build labels: IGNORE_INDEX over prompt positions, real token ids
       over the label positions.
    """

    def _tokenize(examples):
        all_input_ids = []
        all_labels = []
        all_attention_mask = []

        for messages in examples["messages"]:
            # ---- Split into prompt vs. label ----
            # Last message should be the assistant response (BUY/SELL/HOLD)
            prompt_msgs = messages[:-1]
            label_msg = messages[-1]

            assert label_msg["role"] == "assistant", (
                f"Expected last message role='assistant', got '{label_msg['role']}'"
            )

            # ---- Tokenize label (assistant turn, NEVER truncated) ----
            # Use the chat template for just the label turn appended to
            # the prompt so we capture any role tokens / formatting.
            # Then strip out the prompt prefix to isolate label tokens.
            full_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False,
            )
            prompt_text = tokenizer.apply_chat_template(
                prompt_msgs, tokenize=False, add_generation_prompt=True,
            )

            # Tokenize both (no truncation, no special tokens — the
            # chat template already includes them)
            prompt_ids = tokenizer(
                prompt_text, add_special_tokens=False,
            )["input_ids"]

            full_ids = tokenizer(
                full_text, add_special_tokens=False,
            )["input_ids"]

            # Label ids = everything after the prompt
            label_ids = full_ids[len(prompt_ids):]

            if len(label_ids) == 0:
                # Fallback: tokenize assistant content directly
                label_ids = tokenizer(
                    label_msg["content"], add_special_tokens=False,
                )["input_ids"]

            # ---- Truncate prompt from the LEFT if needed ----
            budget_for_prompt = max_seq_length - len(label_ids)

            if budget_for_prompt <= 0:
                # Extreme edge case: label alone exceeds max_seq_length.
                # Keep full label, no prompt.
                prompt_ids = []
                label_ids = label_ids[:max_seq_length]
            elif len(prompt_ids) > budget_for_prompt:
                # Truncate from the left — keep the tail of the prompt
                prompt_ids = prompt_ids[-budget_for_prompt:]

            # ---- Assemble ----
            input_ids = prompt_ids + label_ids
            labels = (
                [IGNORE_INDEX] * len(prompt_ids)
                + label_ids
            )
            attention_mask = [1] * len(input_ids)

            all_input_ids.append(input_ids)
            all_labels.append(labels)
            all_attention_mask.append(attention_mask)

        return {
            "input_ids": all_input_ids,
            "labels": all_labels,
            "attention_mask": all_attention_mask,
        }

    tokenized = dataset.map(
        _tokenize,
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing",
    )
    return tokenized


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train(model, tokenizer, train_ds: Dataset, val_ds: Dataset) -> Trainer:
    """Configure TrainingArguments and run training."""

    print("Tokenizing train set...")
    train_tok = preprocess_dataset(train_ds, tokenizer, MAX_SEQ_LENGTH)
    print("Tokenizing val set...")
    val_tok = preprocess_dataset(val_ds, tokenizer, MAX_SEQ_LENGTH)

    # Log a few sequence lengths for sanity checking
    lengths = [len(x) for x in train_tok["input_ids"]]
    print(f"Train sequence lengths — min: {min(lengths)}, max: {max(lengths)}, "
          f"mean: {np.mean(lengths):.0f}, median: {np.median(lengths):.0f}")

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        pad_to_multiple_of=8,
        label_pad_token_id=IGNORE_INDEX,
    )

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,

        # Training schedule
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        per_device_eval_batch_size=BATCH_SIZE * 2,
        learning_rate=LEARNING_RATE,
        warmup_ratio=WARMUP_RATIO,
        weight_decay=WEIGHT_DECAY,
        max_grad_norm=1.0,
        lr_scheduler_type="cosine",

        # Precision & efficiency
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},

        # Eval & saving
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        # Logging
        logging_steps=10,
        logging_strategy="steps",
        report_to="none",

        # Seed
        seed=SEED,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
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
    parser = argparse.ArgumentParser(
        description="Fine-tune Qwen3 for trading classification (QLoRA)."
    )
    parser.add_argument("--samp_method", type=str, default="random")
    parser.add_argument("--article_context", type=int, default=5)
    parser.add_argument("--price_context", type=int, default=80)
    parser.add_argument("--label_period", type=int, default=5)
    args = parser.parse_args()

    samp_method = args.samp_method
    article_context = args.article_context
    price_context = args.price_context
    label_period = args.label_period

    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        login(token=hf_token)
        print("Logged in to HuggingFace.")
    else:
        print("Warning: HF_TOKEN not found. Proceeding without authentication.")

    set_seed(SEED)

    print(f"Loading data from: {DATA_DIR}")
    train_ds, val_ds, test_ds = load_data(
        DATA_DIR, article_context, price_context, label_period, samp_method,
    )

    print(f"Loading model: {MODEL_NAME}")
    model, tokenizer = create_model_and_tokenizer(MODEL_NAME)

    print("Starting training...")
    trainer = train(model, tokenizer, train_ds, val_ds)

    # Save final LoRA adapter
    final_path = (
        f"{OUTPUT_DIR}/final_{article_context}_{price_context}"
        f"_{label_period}_{samp_method}"
    )
    trainer.save_model(final_path)
    tokenizer.save_pretrained(final_path)
    print(f"Model saved to {final_path}")

    # Copy trainer_state.json from the latest checkpoint
    checkpoint_dirs = [
        d for d in os.listdir(OUTPUT_DIR)
        if re.match(r"checkpoint-\d+", d)
        and os.path.isdir(os.path.join(OUTPUT_DIR, d))
    ]
    if checkpoint_dirs:
        latest_checkpoint = max(
            checkpoint_dirs, key=lambda d: int(d.split("-")[1])
        )
        #Batch size 32 -> cp 156, batch size 16 -> cp 465
        state_src = os.path.join(OUTPUT_DIR, latest_checkpoint, "trainer_state.json")
        print(f"Using trainer_state.json from {latest_checkpoint}")
    else:
        state_src = os.path.join(OUTPUT_DIR, "trainer_state.json")

    state_dst = os.path.join(final_path, "trainer_state.json")
    if os.path.exists(state_src):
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