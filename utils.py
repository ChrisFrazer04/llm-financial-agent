import json
from collections import Counter
from datasets import Dataset
import pandas as pd
import numpy as np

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


def load_results(results_dir: str, article_context: int, price_context: int, label_period: int, samp_method: str):
    """Load results from a directory."""
    labels = []
    predictions = []
    with open(f"{results_dir}/test_predictions_{article_context}_{price_context}_{label_period}_{samp_method}.jsonl", "r") as f:
        for line in f:
            line_js = json.loads(line)
            labels.append(line_js["label"])
            predictions.append(line_js["prediction"])
    return labels, predictions


def load_dataframe():
    """Loads the raw dataset and preprocesses it for training."""
    #Data loading and preprocessing
    data_df = pd.read_csv("data/dataset.csv")
    print("Columns: ", data_df.columns)

    def str_to_list(string):
        return string.split("',")

    def remap_labels(label):
        label_map = {"short": "SELL", "long": "BUY", "neutral": "HOLD"}
        return label_map[label]

    data_df["label5"] = data_df["label5"].apply(remap_labels)
    data_df["label30"] = data_df["label30"].apply(remap_labels)
    data_df["label80"] = data_df["label80"].apply(remap_labels)


    #Loading the article list strings as lists
    data_df["Article_list"] = data_df["Article_list"].apply(str_to_list)
    data_df["past_articles5"] = data_df["past_articles5"].apply(str_to_list)
    data_df["past_articles30"] = data_df["past_articles30"].apply(str_to_list)
    data_df["past_articles80"] = data_df["past_articles80"].apply(str_to_list)

    #Eliminating overlaps between past article lists
    articles_5_set = [set(x) for x in data_df["past_articles5"].values]
    articles_30_set = [set(x) for x in data_df["past_articles30"].values]
    articles_80_set = [set(x) for x in data_df["past_articles80"].values]

    articles_5 = []
    articles_30 = []
    articles_80 = []

    for a5, a30, a80 in zip(articles_5_set, articles_30_set, articles_80_set):
        articles_5.append(list(a5))
        articles_30.append(list(a30 - a30.intersection(a5)))
        articles_80.append(list(a80 - a80.intersection(a5) - a80.intersection(a30)))


    data_df["past_articles5"] = articles_5
    data_df["past_articles30"] = articles_30
    data_df["past_articles80"] = articles_80

    return data_df

