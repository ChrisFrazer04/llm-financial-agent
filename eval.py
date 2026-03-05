"""
Evaluation script for fine-tuned Qwen3-4B Trading Agent.

Supports both LoRA (PEFT adapter) and full SFT models.
Generates predictions on the test set and reports accuracy,
per-class precision/recall/F1, and a confusion matrix.
"""

import argparse
import os
import json
from collections import Counter

import torch
import numpy as np
from huggingface_hub import login
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from sklearn.metrics import classification_report, confusion_matrix

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_MODEL_NAME = "Qwen/Qwen3-4B-Instruct-2507"
ADAPTER_PATH = "models/qwen3-trading/final"
DATA_DIR = "training"
VALID_LABELS = {"BUY", "SELL", "HOLD"}

# Generation settings
MAX_NEW_TOKENS = 8
BATCH_SIZE = 8


def load_test_data(data_dir: str, article_context: int, price_context: int, label_period: int, samp_method: str):
    """Load test.jsonl and separate prompts from ground truth labels."""
    prompts = []
    labels = []

    with open(f"{data_dir}/training/test_{article_context}_{price_context}_{label_period}_{samp_method}.jsonl", "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            messages = record["messages"]

            # Ground truth is the last (assistant) message
            label = messages[-1]["content"].strip()
            labels.append(label)

            # Prompt is everything except the assistant response
            prompts.append(messages[:-1])

    print(f"Loaded {len(prompts)} test examples")
    print(f"Label distribution: {Counter(labels)}")
    return prompts, labels


def _base_bnb_config():
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )


def _base_tokenizer(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def load_lora_model_and_tokenizer(base_model_name: str, adapter_path: str):
    """Load the base model with a fine-tuned LoRA adapter."""
    tokenizer = _base_tokenizer(base_model_name)

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        quantization_config=_base_bnb_config(),
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )

    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()

    print(f"Loaded LoRA adapter from {adapter_path}")
    return model, tokenizer


def load_full_sft_model_and_tokenizer(model_path: str):
    """Load a fully fine-tuned SFT model (no adapter)."""
    tokenizer = _base_tokenizer(model_path)

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=_base_bnb_config(),
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )
    model.eval()

    print(f"Loaded full SFT model from {model_path}")
    return model, tokenizer


def generate_predictions(model, tokenizer, prompts, batch_size: int = 8):
    """
    Generate predictions for all prompts in batches.

    Returns:
        Tuple of (predictions, decoded_outputs) where predictions are the
        parsed labels and decoded_outputs are the raw model output strings.
    """
    predictions = []
    decoded_outputs = []

    for i in range(0, len(prompts), batch_size):
        batch_prompts = prompts[i : i + batch_size]

        # Apply chat template to each prompt (without the assistant response)
        texts = []
        for messages in batch_prompts:
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            texts.append(text)

        inputs = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048,
        ).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                temperature=None,
                top_p=None,
            )

        # Decode only the newly generated tokens
        for j, output in enumerate(outputs):
            input_len = inputs["input_ids"][j].shape[0]
            generated_tokens = output[input_len:]
            decoded = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

            # Extract the label (first word, uppercased)
            pred = decoded.split()[0].strip(".,;:!?\"'").upper() if decoded else "UNKNOWN"

            if pred not in VALID_LABELS:
                print(f"  Warning: unexpected prediction '{decoded}' -> mapped to UNKNOWN")
                pred = "UNKNOWN"

            predictions.append(pred)
            decoded_outputs.append(decoded)

        # Progress update
        done = min(i + batch_size, len(prompts))
        print(f"  Generated {done}/{len(prompts)} predictions")

    return predictions, decoded_outputs


def evaluate(labels, predictions, output_dir: str):
    """Compute and print evaluation metrics, saving a txt report and json metrics file."""
    unknown_count = predictions.count("UNKNOWN")
    if unknown_count > 0:
        print(f"\nWarning: {unknown_count}/{len(predictions)} predictions were unparseable.")

    all_labels = sorted(VALID_LABELS)
    cm_labels = all_labels + ["UNKNOWN"]

    # Accuracy (counting UNKNOWN as wrong)
    correct = sum(p == l for p, l in zip(predictions, labels))
    accuracy = correct / len(labels)

    report_str = classification_report(
        labels,
        predictions,
        labels=all_labels,
        target_names=all_labels,
        zero_division=0,
    )
    report_dict = classification_report(
        labels,
        predictions,
        labels=all_labels,
        target_names=all_labels,
        zero_division=0,
        output_dict=True,
    )

    cm = confusion_matrix(labels, predictions, labels=cm_labels)
    cm_header = cm_labels
    cm_lines = ["Pred → " + "  ".join(f"{h:>8}" for h in cm_header)]
    for i, row_label in enumerate(cm_header):
        if i < len(cm):
            cm_lines.append(f"{row_label:>12}  " + "  ".join(f"{v:>8}" for v in cm[i]))
    cm_str = "\n".join(cm_lines)

    # Print to stdout
    print(f"\n{'='*50}")
    print(f"Overall Accuracy: {correct}/{len(labels)} = {accuracy:.4f}")
    print(f"{'='*50}")
    print(f"\nClassification Report:\n{report_str}")
    print(f"Confusion Matrix:\n{cm_str}\n")

    # Save txt report
    os.makedirs(output_dir, exist_ok=True)
    txt_path = os.path.join(output_dir, "classification_report.txt")
    with open(txt_path, "w") as f:
        f.write(f"Overall Accuracy: {correct}/{len(labels)} = {accuracy:.4f}\n\n")
        f.write(f"Classification Report:\n{report_str}\n")
        f.write(f"Confusion Matrix:\n{cm_str}\n")
        if unknown_count > 0:
            f.write(f"\nWarning: {unknown_count}/{len(predictions)} predictions were unparseable.\n")
    print(f"Classification report saved to {txt_path}")

    # Save json metrics
    metrics = {
        "accuracy": accuracy,
        "correct": correct,
        "total": len(labels),
        "unknown_predictions": unknown_count,
        "classification_report": report_dict,
        "confusion_matrix": {
            "labels": cm_labels,
            "matrix": cm.tolist(),
        },
    }
    json_path = os.path.join(output_dir, "metrics.json")
    with open(json_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to {json_path}")

    return accuracy


def main():
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned Qwen3 trading agent.")
    parser.add_argument("--samp_method", type=str, default="random", help="Sampling method: 'random' or 'sequential'")
    parser.add_argument("--article_context", type=int, default=5, help="Article context window: 5, 30, or 80")
    parser.add_argument("--price_context", type=int, default=80, help="Price context window: 5, 30, or 80")
    parser.add_argument("--label_period", type=int, default=5, help="Label period: 5, 30, or 80")
    parser.add_argument("--method", type=str, default="lora", choices=["lora", "full"], help="Model type: 'lora' or 'full'")
    args = parser.parse_args()

    samp_method = args.samp_method
    article_context = args.article_context
    price_context = args.price_context
    label_period = args.label_period
    method = args.method

    run_tag = f"{article_context}_{price_context}_{label_period}_{samp_method}_{method}"

    # Authenticate
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        login(token=hf_token)
        print("Logged in to HuggingFace.")

    print(f"Loading test data from {DATA_DIR}...")
    prompts, labels = load_test_data(DATA_DIR, article_context, price_context, label_period, samp_method)

    if method == "lora":
        model_path = f"models/qwen3-trading/final_{article_context}_{price_context}_{label_period}_{samp_method}"
        print(f"Loading LoRA model from {model_path}...")
        model, tokenizer = load_lora_model_and_tokenizer(BASE_MODEL_NAME, model_path)
    else:
        model_path = f"models/qwen3-trading-full-sft/final_{article_context}_{price_context}_{label_period}_{samp_method}"
        print(f"Loading full SFT model from {model_path}...")
        model, tokenizer = load_full_sft_model_and_tokenizer(model_path)

    print(f"Generating predictions (batch_size={BATCH_SIZE})...")
    predictions, decoded_outputs = generate_predictions(model, tokenizer, prompts, batch_size=BATCH_SIZE)
    if method == "lora":
        output_dir = f"models/qwen3-trading/results/{run_tag}"
    else:
        output_dir = f"models/qwen3-trading-full-sft/results/{run_tag}"
        
    accuracy = evaluate(labels, predictions, output_dir)

    output_path = os.path.join(output_dir, "test_predictions.jsonl")
    with open(output_path, "w") as f:
        for label, pred, decoded in zip(labels, predictions, decoded_outputs):
            f.write(json.dumps({"label": label, "prediction": pred, "decoded_output": decoded}) + "\n")
    print(f"Predictions saved to {output_path}")


if __name__ == "__main__":
    main()