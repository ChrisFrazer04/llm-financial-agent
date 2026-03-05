import modal

app = modal.App("qwen3-trading")

# ---------------------------------------------------------------------------
# Volumes (persistent across runs)
# ---------------------------------------------------------------------------
model_vol = modal.Volume.from_name("model_output", create_if_missing=True)
data_vol = modal.Volume.from_name("nlp_proj_data", create_if_missing=True)

# ---------------------------------------------------------------------------
# Image
# ---------------------------------------------------------------------------
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "transformers",
        "datasets",
        "accelerate",
        "peft",
        "trl>=0.15.0",
        "bitsandbytes>=0.43.0",
        "huggingface_hub",
        "scikit-learn",
        "numpy",
        gpu="A100",
    )
    .add_local_dir(
        ".",
        remote_path="/root/",
        ignore=[".vscode/", "data/", "models/", "__pycache__/"],
    )
)

# ---------------------------------------------------------------------------
# Shared resource configuration
# ---------------------------------------------------------------------------
SHARED_KWARGS = dict(
    image=image,
    gpu="A100-80GB",
    cpu=8.0,
    memory=65536,
    timeout=3 * 3600,
    volumes={
        "/root/models": model_vol,
        "/root/training": data_vol,
    },
    secrets=[modal.Secret.from_name("huggingface")],
)

# ---------------------------------------------------------------------------
# Training function (LoRA)
# ---------------------------------------------------------------------------
@app.function(**SHARED_KWARGS)
def train_lora_model(samp_method: str = "random", article_context: int = 5, price_context: int = 80, label_period: int = 5):
    import subprocess

    result = subprocess.run(
        [
            "python", "/root/finetune_qwen.py",
            "--samp_method", samp_method,
            "--article_context", str(article_context),
            "--price_context", str(price_context),
            "--label_period", str(label_period),
        ],
        cwd="/root",
    )
    if result.returncode != 0:
        raise RuntimeError(f"Training failed with code {result.returncode}")

    model_vol.commit()
    return result.returncode


# ---------------------------------------------------------------------------
# Training function (Full SFT)
# ---------------------------------------------------------------------------
@app.function(**SHARED_KWARGS)
def train_full_sft_model(samp_method: str = "random", article_context: int = 5, price_context: int = 80, label_period: int = 5):
    import subprocess

    result = subprocess.run(
        [
            "python", "/root/qwen_full_sft.py",
            "--samp_method", samp_method,
            "--article_context", str(article_context),
            "--price_context", str(price_context),
            "--label_period", str(label_period),
        ],
        cwd="/root",
    )
    if result.returncode != 0:
        raise RuntimeError(f"Training failed with code {result.returncode}")

    model_vol.commit()
    return result.returncode


# ---------------------------------------------------------------------------
# Evaluation function
# ---------------------------------------------------------------------------
@app.function(**SHARED_KWARGS)
def evaluate_model(samp_method: str = "random", article_context: int = 5, price_context: int = 80, label_period: int = 5, method: str = "lora"):
    import subprocess

    result = subprocess.run(
        [
            "python", "/root/eval.py",
            "--samp_method", samp_method,
            "--article_context", str(article_context),
            "--price_context", str(price_context),
            "--label_period", str(label_period),
            "--method", method,
        ],
        cwd="/root",
    )
    if result.returncode != 0:
        raise RuntimeError(f"Evaluation failed with code {result.returncode}")

    model_vol.commit()
    return result.returncode