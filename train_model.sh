#!/bin/bash
SAMP_METHOD=${1:-random}
ARTICLE_CONTEXT=${2:-5}
PRICE_CONTEXT=${3:-80}
LABEL_PERIOD=${4:-5}
METHOD=${5:-lora}

if [ "$METHOD" != "lora" ] && [ "$METHOD" != "full" ]; then
    echo "Invalid METHOD '$METHOD'. Must be 'lora' or 'full'. Aborting."
    exit 1
fi

echo "Generating samples (samp_method=$SAMP_METHOD, article_context=$ARTICLE_CONTEXT, price_context=$PRICE_CONTEXT, label_period=$LABEL_PERIOD)..."
python generate_samples.py --samp_method "$SAMP_METHOD" --article_context "$ARTICLE_CONTEXT" --price_context "$PRICE_CONTEXT" --label_period "$LABEL_PERIOD"
if [ $? -ne 0 ]; then
    echo "generate_samples.py failed. Aborting."
    exit 1
fi

echo "Uploading data to Modal volume..."
modal volume put --force nlp_proj_data data/training training
if [ $? -ne 0 ]; then
    echo "Modal volume upload failed. Aborting."
    exit 1
fi

MODAL_ARGS="--samp-method $SAMP_METHOD --article-context $ARTICLE_CONTEXT --price-context $PRICE_CONTEXT --label-period $LABEL_PERIOD"

if [ "$METHOD" == "lora" ]; then
    echo "Launching LoRA training on Modal..."
    modal run modal_app.py::train_lora_model $MODAL_ARGS
else
    echo "Launching full SFT training on Modal..."
    modal run modal_app.py::train_full_sft_model $MODAL_ARGS
fi
