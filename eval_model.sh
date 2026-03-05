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

echo "Launching evaluation on Modal (samp_method=$SAMP_METHOD, article_context=$ARTICLE_CONTEXT, price_context=$PRICE_CONTEXT, label_period=$LABEL_PERIOD, method=$METHOD)..."
modal run modal_app.py::evaluate_model --samp-method "$SAMP_METHOD" --article-context "$ARTICLE_CONTEXT" --price-context "$PRICE_CONTEXT" --label-period "$LABEL_PERIOD" --method "$METHOD"
