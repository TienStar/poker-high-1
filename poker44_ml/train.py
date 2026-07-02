"""Poker44 training pipeline (poker-1: raw-action Set-Transformer).

Trains a hierarchical action -> hand -> chunk Transformer directly on the raw
action tokens of each hand (no aggregate features). Because the validator reward
is rank-first (AP + recall@FPR<=0.05), training checkpoints on validation
average-precision and emits identity-calibrated probabilities (any monotonic
transform is reward-neutral).

The dataset is small (~300 labeled chunks), so training augments each chunk by
permuting hand order and subsampling hands -- valid because the chunk encoder is
permutation invariant -- which multiplies the effective training signal.

Usage::

    python -m poker44_ml.data  --out data/benchmark_cache.joblib   # once
    python -m poker44_ml.train --out artifacts/current.joblib
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np

from poker44.score.scoring import reward
from poker44_ml.chunk_score_metrics import print_chunk_score_diagnostics
from poker44_ml.sequence_model import SequenceModelConfig, SequenceModelWrapper

DEFAULT_ARCH = "sequence"
SEED = 42


def load_examples(cache_path: str | Path, refresh: bool = False) -> list[dict[str, Any]]:
    from poker44_ml.data import load_or_download

    return load_or_download(cache_path, refresh=refresh)


def split_examples(
    examples: Sequence[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train = [e for e in examples if e.get("split") == "train"]
    val = [e for e in examples if e.get("split") == "validation"]
    if train and val:
        return train, val
    dates = sorted({e["source_date"] for e in examples})
    cut = dates[int(len(dates) * 0.75)] if dates else ""
    train = [e for e in examples if e["source_date"] < cut]
    val = [e for e in examples if e["source_date"] >= cut]
    return train, val


def augment(
    chunks: list[list[dict[str, Any]]],
    labels: np.ndarray,
    copies: int,
    seed: int = SEED,
) -> tuple[list[list[dict[str, Any]]], np.ndarray]:
    """Permute hand order + random subsample to expand the training set.

    The chunk encoder is permutation invariant, so reordering hands and dropping
    a fraction of them yields label-preserving views of the same player."""
    rng = np.random.default_rng(seed)
    out_chunks: list[list[dict[str, Any]]] = []
    out_labels: list[int] = []
    for chunk, label in zip(chunks, labels):
        out_chunks.append(chunk)
        out_labels.append(int(label))
        n = len(chunk)
        if n < 8:
            continue
        for _ in range(copies):
            keep = max(8, int(round(n * rng.uniform(0.7, 1.0))))
            idx = rng.permutation(n)[:keep]
            out_chunks.append([chunk[i] for i in idx])
            out_labels.append(int(label))
    return out_chunks, np.asarray(out_labels, dtype=np.int64)


def make_sequence_model(seed: int = SEED) -> SequenceModelWrapper:
    return SequenceModelWrapper(
        config=SequenceModelConfig(
            d_model=64, n_heads=4, n_action_layers=2, n_hand_layers=1, dropout=0.15, ff_mult=2
        ),
        n_epochs=45, batch_size=32, learning_rate=1.5e-3, weight_decay=3e-4,
        val_fraction=0.15, early_stopping_patience=10, seed=seed,
        monitor="ap", verbose=False, verbose_metrics=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Poker44 Set-Transformer.")
    parser.add_argument("--arch", default=DEFAULT_ARCH, choices=["sequence"])
    parser.add_argument("--cache", default="data/benchmark_cache.joblib")
    parser.add_argument("--out", default="artifacts/current.joblib")
    parser.add_argument("--aug-copies", type=int, default=6)
    parser.add_argument("--seeds", default="0,1,2,3",
                        help="comma-separated seeds; best model on the validation split is kept")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--model-name", default="poker44-sequence")
    parser.add_argument("--model-version", default="v1")
    args = parser.parse_args()

    print(f"Loading examples (cache={args.cache}) ...")
    examples = load_examples(args.cache, refresh=args.refresh)
    train_ex, val_ex = split_examples(examples)
    y_val = np.array([e["label"] for e in val_ex], dtype=np.int64)
    y_tr = np.array([e["label"] for e in train_ex], dtype=np.int64)
    print(f"  train={len(train_ex)} (bot {int(y_tr.sum())}) val={len(val_ex)} (bot {int(y_val.sum())})")

    train_chunks = [e["chunk"] for e in train_ex]
    aug_chunks, aug_labels = augment(train_chunks, y_tr, args.aug_copies)
    print(f"  augmented train: {len(train_chunks)} -> {len(aug_chunks)} (x{args.aug_copies} copies)")

    # The augmented Set-Transformer is seed-sensitive (augmented copies of a
    # source chunk can straddle the wrapper's internal early-stopping split), so
    # we fit several seeds and keep the one with the best true validation AP.
    seeds = [int(s) for s in str(args.seeds).split(",") if s.strip() != ""]
    val_chunks = [e["chunk"] for e in val_ex]
    print(f"Training arch=sequence over seeds {seeds} ...")
    best = None
    for seed in seeds:
        candidate = make_sequence_model(seed=seed)
        candidate.fit(aug_chunks, aug_labels)
        scores = np.asarray(candidate.predict_proba(val_chunks)[:, 1])
        rew_s, _ = reward(scores, y_val)
        print(f"  seed={seed}: val_reward={rew_s:.4f}")
        if best is None or rew_s > best[0]:
            best = (rew_s, candidate, scores)
    model = best[1]

    val_scores = np.asarray(best[2])
    print_chunk_score_diagnostics("val", y_val.tolist(), val_scores.tolist(), indent="  ")
    rew, details = reward(val_scores, y_val)
    # Rank-first reward -> identity post-processing is optimal.
    bias, temp = 0.0, 1.0

    metadata = {
        "arch": "sequence",
        "framework": "set-transformer",
        "score_logit_bias": bias,
        "score_logit_temperature": temp,
        "n_train": len(train_ex),
        "n_train_augmented": len(aug_chunks),
        "n_val": len(val_ex),
        "val_reward": float(details.get("reward", 0.0)),
        "val_fpr": float(details.get("fpr", 0.0)),
        "val_bot_recall": float(details.get("bot_recall", 0.0)),
        "val_ap": float(details.get("ap_score", 0.0)),
        "model_name": args.model_name,
        "model_version": args.model_version,
    }
    artifact = {
        "models": [model],
        "model_weights": [1.0],
        "feature_names": [],
        "calibrator": None,
        "metadata": metadata,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, out_path, compress=3)
    print(f"\nSaved artifact -> {out_path}")
    print(
        f"  reward={metadata['val_reward']:.4f} ap={metadata['val_ap']:.4f} "
        f"recall={metadata['val_bot_recall']:.4f} fpr={metadata['val_fpr']:.4f}"
    )


if __name__ == "__main__":
    main()
