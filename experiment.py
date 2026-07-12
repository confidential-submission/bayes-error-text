from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .data import load_dataset
from .language_models import NGramLanguageModel
from .metrics import ClassMetric, bayes_interval, empirical_kl_from_perplexity, pinsker_radius


def run_experiment(config: dict[str, Any]) -> dict[str, float]:
    train, test = load_dataset(config)
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=True)

    model_config = config.get("model", {})
    if model_config.get("kind", "ngram") != "ngram":
        raise ValueError("This repo currently implements kind=ngram. Add new models in language_models.py.")

    labels = sorted(train["label"].astype(str).unique())
    priors = train["label"].astype(str).value_counts(normalize=True).to_dict()
    models: dict[str, NGramLanguageModel] = {}
    class_metrics: list[ClassMetric] = []

    for label in labels:
        class_train = train.loc[train["label"].astype(str) == label, "text"].astype(str).tolist()
        class_test = test.loc[test["label"].astype(str) == label, "text"].astype(str).tolist()
        model = NGramLanguageModel(
            order=int(model_config.get("order", 3)),
            tokenizer=model_config.get("tokenizer", "word"),
            alpha=float(model_config.get("alpha", 0.1)),
        ).fit(class_train)
        models[label] = model
        perplexity, n_tokens, n_docs = model.perplexity(class_test)
        empirical_kl = empirical_kl_from_perplexity(perplexity, n_tokens, n_docs)
        class_metrics.append(
            ClassMetric(
                label=label,
                prior=float(priors[label]),
                n_docs=n_docs,
                n_tokens=n_tokens,
                perplexity=perplexity,
                empirical_kl=empirical_kl,
                pinsker_radius=pinsker_radius(empirical_kl),
            )
        )

    predictions, beta_q = _predict_with_generative_classifier(test, labels, priors, models)
    interval = bayes_interval(beta_q, class_metrics)
    accuracy = float((predictions["prediction"].astype(str) == predictions["label"].astype(str)).mean())
    summary = {
        **interval,
        "accuracy": accuracy,
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "labels": labels,
    }

    pd.DataFrame([metric.__dict__ for metric in class_metrics]).to_csv(output / "class_metrics.csv", index=False)
    predictions.to_csv(output / "predictions.csv", index=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _predict_with_generative_classifier(
    test: pd.DataFrame,
    labels: list[str],
    priors: dict[str, float],
    models: dict[str, NGramLanguageModel],
) -> tuple[pd.DataFrame, float]:
    rows = []
    risks = []
    for _, row in test.iterrows():
        text = str(row["text"])
        log_scores = []
        for label in labels:
            log_prob, _ = models[label].log_probability(text)
            log_scores.append(math.log(priors[label]) + log_prob)
        probs = _softmax(log_scores)
        best_idx = int(np.argmax(probs))
        risks.append(1.0 - float(probs[best_idx]))
        out = {"text": text, "label": row["label"], "prediction": labels[best_idx], "bayes_risk": risks[-1]}
        for label, prob in zip(labels, probs):
            out[f"posterior_{label}"] = float(prob)
        rows.append(out)
    return pd.DataFrame(rows), float(np.mean(risks)) if risks else 0.0


def _softmax(log_scores: list[float]) -> np.ndarray:
    scores = np.array(log_scores, dtype=float)
    scores -= np.max(scores)
    exp_scores = np.exp(scores)
    return exp_scores / exp_scores.sum()
