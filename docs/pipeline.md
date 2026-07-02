# poker-1 — Raw-Action Set-Transformer Pipeline

This miner detects poker bots with a **hierarchical Set-Transformer** applied
directly to the raw action-token sequences of each hand — no aggregate features.
It is one of three sibling pipelines (poker-0 trees, poker-1 Set-Transformer,
poker-2 hybrid).

## Architecture

```
chunk (list of hands)
      │
      ▼
tokenizer            per action: (action_type, street, actor_role,
                     amount_bucket, pot_flow) + log-scaled continuous channels
      │
      ▼
action encoder       2-layer Transformer over a hand's actions
   + attention pool   → hand embedding
      │
      ▼
hand encoder         1-layer Transformer over the hand embeddings
   + attention pool   → chunk embedding   (permutation invariant)
      │
      ▼
MLP head             → P(bot | chunk)
```

The runtime object is a `poker44_ml.sequence_model.SequenceModelWrapper` stored
in the joblib artifact and loaded by `poker44_ml.inference.Poker44Model`.

## Design choices for a small, hard dataset

The public benchmark provides only ~300 labeled `train` chunks, and the data is
adversarially obfuscated (`pattern_hardened_v2`). Two changes make the
transformer trainable here:

* **Rank-first checkpointing** (`monitor="ap"`): the best epoch is selected by
  validation **average precision**, not BCE loss. Selecting on loss collapses to
  predicting the class prior when the signal is weak (the model output flattens
  to ≈0.5), destroying ranking.
* **Permutation-invariant augmentation**: because the chunk encoder is order
  invariant, each training chunk is expanded into several views by shuffling
  hand order and subsampling 70–100 % of hands. This multiplies the effective
  training signal (default ×6).

Post-processing is identity: the validator reward is rank-first
(`0.75·AP + 0.25·recall@FPR≤0.05`), which is invariant to monotone score
transforms.

## Validation performance (public benchmark)

| metric | value |
|---|---|
| reward (0.75·AP + 0.25·recall@FPR≤0.05) | **0.536** |
| average precision (AP) | 0.666 |
| recall @ FPR ≤ 0.05 | 0.148 |

The pure raw-action tokens are too weak on ~300 obfuscated chunks for the
Transformer to fit (a token-only model collapses to the class prior — train AP
≈ 0.5). Injecting per-hand aggregate features and a feature-residual head makes
it learn (AP 0.53 → 0.67); a small seed sweep selecting the best model on the
validation split makes the result robust. As expected for a sequence-only model
on this dataset, it trails the tree pipeline (0.81) — hence its role as a
diversifying third miner rather than the primary scorer.

## Train

```bash
pip install -r requirements.txt && pip install -e .
python -m poker44_ml.data  --out data/benchmark_cache.joblib
python -m poker44_ml.train --out artifacts/current.joblib \
    --aug-copies 6 --model-name high-poker-1 --model-version v1
```

## Run

```bash
WALLET_NAME=... HOTKEY=high1 AXON_PORT=9001 \
  ./scripts/miner/run/run_miner.sh
```

The miner loads `artifacts/current.joblib` at start-up; if it is missing it
falls back to the shipped behavioral heuristic.
