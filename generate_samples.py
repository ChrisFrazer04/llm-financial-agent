
import argparse
import random
from sklearn.model_selection import train_test_split
import json
import pandas as pd
import numpy as np

def load_data():
    #Data loading and preprocessing
    data_df = pd.read_csv("data/dataset.csv")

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
        articles_5.append(sorted(a5))
        articles_30.append(sorted(a30 - a30.intersection(a5)))
        articles_80.append(sorted(a80 - a80.intersection(a5) - a80.intersection(a30)))


    data_df["past_articles5"] = articles_5
    data_df["past_articles30"] = articles_30
    data_df["past_articles80"] = articles_80

    return data_df

#No rounding, today's article's kept, max 10 articles sampled for 30d, 20 for 80d
def format_prompt(row, article_context=5, price_context=80):
    base = ""

    today_return = round(row["BZ=F"]*1000, 4)
    p5_return = round(row["bz_past5"]*1000, 4) if not np.isnan(row["bz_past5"]) else "unknown"
    p30_return = round(row["bz_past30"]*1000, 4) if not np.isnan(row["bz_past30"]) else "unknown"
    p80_return = round(row["bz_past80"]*1000, 4) if not np.isnan(row["bz_past80"]) else "unknown"

    today_articles = " ||".join(row["Article_list"]) if len(row["Article_list"]) > 1 else "None"
    today_articles = "Headlines today: " + today_articles

    #Adding historical article context
    if article_context == 0:
        past_articles = ""

    elif article_context == 5:
        past_articles = " ||".join(row["past_articles5"]) if len(row["past_articles5"]) > 1 else "None"
        past_articles = today_articles + "\n\n" + "Headlines (past 5 days): " + past_articles

    elif article_context == 30:
        past_articles = " ||".join(row["past_articles5"]) if len(row["past_articles5"]) > 1 else "None"
        past_articles = "Headlines (past 5 days): " + past_articles
        sampled_30 = random.Random(42).sample(row["past_articles30"], min(10, len(row["past_articles30"])))
        past_30_articles = " ||".join(sampled_30) if sampled_30 else "None"
        past_30_articles = "Headlines (past 30 days): " + past_30_articles
        past_articles = today_articles + "\n\n" + past_articles + "\n\n" + past_30_articles

    elif article_context == 80:
        past_articles = " ||".join(row["past_articles5"]) if len(row["past_articles5"]) > 1 else "None"
        past_articles = "Headlines (past 5 days): " + past_articles
        sampled_30 = random.Random(42).sample(row["past_articles30"], min(10, len(row["past_articles30"])))
        past_30_articles = " ||".join(sampled_30) if sampled_30 else "None"
        past_30_articles = "Headlines (past 30 days): " + past_30_articles
        sampled_80 = random.Random(42).sample(row["past_articles80"], min(20, len(row["past_articles80"])))
        past_80_articles = " ||".join(sampled_80) if sampled_80 else "None"
        past_80_articles = "Headlines (past 80 days): " + past_80_articles
        past_articles = today_articles + "\n\n" + past_articles + "\n\n" + past_30_articles + "\n\n" + past_80_articles
    else:
        raise ValueError(f"Invalid article context: {article_context} Must be 5, 30, or 80")
    
    #Adding historical price context
    past_price = f"Today: {today_return}"
    if price_context == 5:
        past_price = past_price + f", Past 5 days: {p5_return}"
    elif price_context == 30:
        past_price = past_price + f", Past 5 days: {p5_return}"
        past_price = past_price + f", Past 30 days: {p30_return}"
    elif price_context == 80:
        past_price = past_price + f", Past 5 days: {p5_return}"
        past_price = past_price + f", Past 30 days: {p30_return}"
        past_price = past_price + f", Past 80 days: {p80_return}"
    else:
        raise ValueError(f"Invalid price context: {price_context} Must be 5, 30, or 80")
        
    market_data = "Cumulative Return values - " + past_price
    if article_context > 0:
        return market_data + "\n\n" + past_articles
    else:
        return market_data


def build_trading_samples(prompts: list[str], labels: list[str]) -> list[dict]:
    assert len(prompts) == len(labels), "Prompts and labels must align"

    valid_labels = {"BUY", "SELL", "HOLD"}

    samples = []
    sys_instructions = "You are a qunatitative trading agent. Analyze the providedt data step-by-step and decide whether to BUY, SELL, or HOLD the stock."
    output_format = 'Strictly follow the following output format: \n "decision": [BUY/SELL/HOLD]'


    for prompt, label in zip(prompts, labels):
        label = label.strip().upper()

        if label not in valid_labels:
            raise ValueError(f"Invalid label: {label}")

        sample = {
            "messages": [
                {
                    "role": "system",
                    "content": sys_instructions + "\n" + output_format
                },
                {
                    "role": "user",
                    "content": prompt.strip()
                },
                {
                    "role": "assistant",
                    "content": label
                }
            ]
        }

        samples.append(sample)

    return samples

def main():
    parser = argparse.ArgumentParser(description="Generate trading samples from dataset.")
    parser.add_argument("--samp_method", type=str, default="random", help="Sampling method: 'random' or 'sequential'")
    parser.add_argument("--article_context", type=int, default=5, help="Article context window: 5, 30, or 80")
    parser.add_argument("--price_context", type=int, default=80, help="Price context window: 5, 30, or 80")
    parser.add_argument("--label_period", type=int, default=5, help="Label period: 5, 30, or 80")
    args = parser.parse_args()

    SAMP_METHOD = args.samp_method
    ARTICLE_CONTEXT = args.article_context
    PRICE_CONTEXT = args.price_context
    LABEL_PERIOD = args.label_period

    print("Generating samples...")
    data_df = load_data()
    prompts = data_df.apply(lambda row: format_prompt(row, article_context=ARTICLE_CONTEXT, price_context=PRICE_CONTEXT), axis=1).values.tolist()
    if LABEL_PERIOD == 5:
        labels = data_df["label5"].values.tolist()
    elif LABEL_PERIOD == 30:
        labels = data_df["label30"].values.tolist()
    elif LABEL_PERIOD == 80:
        labels = data_df["label80"].values.tolist()
    else:
        raise ValueError(f"Invalid label period: {LABEL_PERIOD} Must be 5, 30, or 80")

    if SAMP_METHOD == "random":
        #Train-test split
        train_prompts, test_prompts, train_labels, test_labels = train_test_split(
            prompts, labels,
            test_size=0.2,
            stratify=labels,
            random_state=42
        )

        train_prompts, val_prompts, train_labels, val_labels = train_test_split(
            train_prompts, train_labels,
            test_size=0.1,
            stratify=train_labels,
            random_state=42
        )
    else:
        SAMP_METHOD = "sequential"
        train_idx = int(np.quantile(range(len(prompts)), 0.7))
        val_idx = int(np.quantile(range(len(prompts)), 0.8))

        #Randomize samples within each split
        def shuffle_split(p, l, seed=42):
            combined = list(zip(p, l))
            random.Random(seed).shuffle(combined)
            return zip(*combined)

        train_prompts, train_labels = shuffle_split(prompts[:train_idx], labels[:train_idx])
        val_prompts, val_labels = shuffle_split(prompts[train_idx:val_idx], labels[train_idx:val_idx])
        test_prompts, test_labels = shuffle_split(prompts[val_idx:], labels[val_idx:])
    
    train_samps = build_trading_samples(train_prompts, train_labels)
    test_samps = build_trading_samples(test_prompts, test_labels)
    val_samps = build_trading_samples(val_prompts, val_labels)


    def save_jsonl(samples, path):
        with open(path, "w") as f:
            for sample in samples:
                f.write(json.dumps(sample) + "\n")

    save_jsonl(train_samps, f"data/training/train_{ARTICLE_CONTEXT}_{PRICE_CONTEXT}_{LABEL_PERIOD}_{SAMP_METHOD}.jsonl")
    save_jsonl(test_samps, f"data/training/test_{ARTICLE_CONTEXT}_{PRICE_CONTEXT}_{LABEL_PERIOD}_{SAMP_METHOD}.jsonl")
    save_jsonl(val_samps, f"data/training/val_{ARTICLE_CONTEXT}_{PRICE_CONTEXT}_{LABEL_PERIOD}_{SAMP_METHOD}.jsonl")
    print("Samples Generated")

if __name__ == "__main__":
    main()