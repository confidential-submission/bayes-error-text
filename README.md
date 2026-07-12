# textBayes Experiments

This repository contains runnable experiment code for the paper **"Why Text Classification May Already Be Near-Optimal: A Bayes Error Perspective"**.

The repo supports two reproducibility tracks:

1. Recreate the paper plots from the numeric table bundled with the manuscript.
2. Run lightweight class-conditional language-model experiments on local files or Hugging Face datasets.

The default executable model is an add-smoothed n-gram language model. It is fast enough for tests and provides the same experiment interface used for larger language models. GPT-2/LLaMA-style runs can be added behind the same `LanguageModel` interface in `language_models.py`.

## Setup

```bash
cd /home/robot/textbayes-experiments
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev,hf]"
```

The `hf` extra is only needed when loading datasets through Hugging Face.

## Run A Local Dataset

Prepare a CSV or JSONL file with text and label columns, then edit:

```yaml
dataset:
  source: local
  path: data/raw/my_dataset.csv
  text_column: text
  label_column: label
split:
  test_size: 0.2
  seed: 7
model:
  kind: ngram
  order: 3
  tokenizer: word
  alpha: 0.1
output: results/runs/my_dataset
```

Run:

```bash
textbayes run --config configs/local_template.yaml
```

## Run A Hugging Face Dataset

Install the optional dependency and use a config such as:

```yaml
dataset:
  source: hf
  name: ag_news
  text_column: text
  label_column: label
  train_split: train
  test_split: test
model:
  kind: ngram
  order: 3
  tokenizer: word
  alpha: 0.1
output: results/runs/ag_news_ngram
```

Then:

```bash
textbayes run --config configs/ag_news_ngram.yaml
```

## Outputs

Each `textbayes run` invocation writes:

- `class_metrics.csv`: class priors, token counts, perplexity, empirical KL proxy, and Pinsker radius.
- `summary.json`: model Bayes error estimate and lower/upper bound.
- `predictions.csv`: held-out predictions and posterior probabilities.

The bounds follow the paper's chain:

```text
per-class perplexity -> empirical KL proxy -> Pinsker radius -> Bayes-error interval
```

The implementation clips negative empirical KL values to zero because finite samples and smoothed n-gram models can otherwise make the paper's plug-in expression numerically negative.
