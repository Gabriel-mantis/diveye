---
name: diveye
description: AI-generated text detection using surprisal-based diversity features (DivEye framework by IBM Research)
---

# DivEye - AI-Generated Text Detection

Use this skill when the user wants to detect whether text is AI-generated or
human-written, using the DivEye framework.

DivEye captures how unpredictability (surprisal) fluctuates across a text.
Human-authored text exhibits richer variability in lexical and structural
unpredictability than LLM outputs.

## Prerequisites

- Python 3.11+
- A HuggingFace-compatible causal language model (default: GPT-2)
- Required packages: `transformers scikit-learn tqdm numpy pandas xgboost scipy`

## Setup

```bash
# Create and activate environment
conda create -n diveye python=3.11 -y
conda activate diveye
pip install transformers scikit-learn tqdm numpy pandas xgboost scipy
```

## Usage

DivEye requires CSV datasets with columns `text` and `label` (0 = human, 1 = AI).

### Command-line execution

```bash
python3 diveye.py --model=gpt2 --train_dataset=train.csv --test_dataset=test.csv
```

### Programmatic usage

```python
from diveye import DivEye

detector = DivEye(
    model_name="gpt2",
    train_dataset="train.csv",
    test_dataset="test.csv"
)
detector.train()
detector.evaluate()
```

### Arguments

| Argument | Required | Description |
|----------|----------|-------------|
| `--model` | Yes | HuggingFace model name for feature extraction |
| `--train_dataset` | Yes | Training CSV with `text` and `label` columns |
| `--test_dataset` | Yes | Testing CSV with `text` and `label` columns |
| `--logging` | No | Enable stdout logging and feature export (default: True) |

## How it works

DivEye extracts 10 statistical features from token-level surprisal values:

1. Mean, std, variance, skewness, kurtosis of surprisals
2. Mean and std of first-order surprisal differences
3. Variance, entropy, and autocorrelation of second-order log-likelihood differences

These features are fed into an XGBoost classifier. The diversity of surprisal
patterns is the key signal: human text shows more variability than LLM output.

## Key files

- `diveye.py` - Main class with train/evaluate pipeline
- `diveye_utils.py` - Utility class for surprisal computation and feature extraction

## References

- Paper: "Diversity Boosts AI-Generated Text Detection" (TMLR '26)
- Authors: Advik Raj Basani, Pin-Yu Chen (IBM Research)
- Website: https://diveye.vercel.app/
- HuggingFace Space: https://huggingface.co/spaces/pinyuchen/Diveye_AI_text_detector
- License: CC BY-NC-SA 4.0
