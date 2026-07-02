"""Poker44 miner backed by a trained detection model (heuristic fallback).

On start-up the miner loads the joblib artifact produced by
``poker44_ml.train`` through :class:`poker44_ml.inference.Poker44Model` and scores
each chunk with it. If no artifact is present (e.g. before the first training
run) it transparently falls back to the shipped behavioral heuristic so the
axon still serves valid scores.
"""

# from __future__ import annotations

import hashlib
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Tuple

import bittensor as bt

from poker44.base.miner import BaseMinerNeuron
from poker44.utils.model_manifest import (
    build_local_model_manifest,
    evaluate_manifest_compliance,
    manifest_digest,
)
from poker44.validator.synapse import DetectionSynapse

try:
    from poker44_model_base.loader import ModelArtifactNotFound, resolve_artifact_path
    from poker44_ml.inference import Poker44Model
except Exception as exc:  # pragma: no cover - keeps miner importable pre-install
    ModelArtifactNotFound = FileNotFoundError  # type: ignore[assignment]
    resolve_artifact_path = None  # type: ignore[assignment]
    Poker44Model = None  # type: ignore[assignment]
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None

# Default identity for this pipeline; overridden by trained artifact metadata
# and by POKER44_MODEL_* environment variables where present.
PIPELINE_MODEL_NAME = "poker44-sequence"
PIPELINE_FRAMEWORK = "set-transformer"
PIPELINE_NOTES = "Hierarchical action->hand->chunk Set-Transformer over raw action tokens."

# Candidate implementation files (only existing ones are published).
_IMPLEMENTATION_CANDIDATES = (
    "neurons/miner.py",
    "src/poker44_model_base/loader.py",
    "poker44_ml/inference.py",
    "poker44_ml/features.py",
    "poker44_ml/stacked.py",
    "poker44_ml/calibration.py",
    "poker44_ml/sequence_model.py",
    "poker44_ml/train.py",
    "poker44_ml/data.py",
    "poker44/validator/payload_view.py",
)


class Miner(BaseMinerNeuron):
    """Model-backed Poker44 miner with a deterministic heuristic fallback."""

    def __init__(self, config=None):
        super(Miner, self).__init__(config=config)
        repo_root = Path(__file__).resolve().parents[1]
        self.repo_root = repo_root
        self.artifact_path = None

        self.model = self._load_model()
        self.model_manifest = self._build_manifest(repo_root)
        self.manifest_compliance = evaluate_manifest_compliance(self.model_manifest)
        self.manifest_digest = manifest_digest(self.model_manifest)
        self._log_startup(repo_root)
        bt.logging.info(f"Axon created: {self.axon}")

    # ------------------------------------------------------------------ #
    # Model loading
    # ------------------------------------------------------------------ #
    def _load_model(self):
        if Poker44Model is None or resolve_artifact_path is None:
            bt.logging.warning(
                f"🧮 ML runtime unavailable ({_IMPORT_ERROR}); using heuristic fallback."
            )
            return None
        try:
            artifact_path = resolve_artifact_path()
        except ModelArtifactNotFound as exc:
            bt.logging.warning(f"🧮 No model artifact ({exc}); using heuristic fallback.")
            return None
        try:
            model = Poker44Model(artifact_path)
        except Exception as exc:  # pragma: no cover - defensive
            bt.logging.warning(f"🧮 Failed to load artifact {artifact_path}: {exc}; heuristic fallback.")
            return None
        self.artifact_path = artifact_path
        meta = model.metadata
        bt.logging.info(
            f"🤖 Loaded model artifact: {artifact_path.name} "
            f"arch={meta.get('arch')} framework={meta.get('framework')} "
            f"val_reward={meta.get('val_reward')}"
        )
        return model

    # ------------------------------------------------------------------ #
    # Manifest
    # ------------------------------------------------------------------ #
    def _git_commit(self, repo_root: Path) -> str:
        try:
            completed = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=repo_root, check=True, capture_output=True, text=True,
            )
            return completed.stdout.strip()
        except Exception:
            return ""

    def _artifact_sha256(self) -> str:
        path = getattr(self, "artifact_path", None)
        if not path or not Path(path).exists():
            return ""
        digest = hashlib.sha256()
        with Path(path).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _build_manifest(self, repo_root: Path) -> dict:
        meta = self.model.metadata if self.model is not None else {}
        impl_files = [repo_root / rel for rel in _IMPLEMENTATION_CANDIDATES if (repo_root / rel).exists()]
        inference_mode = "local-joblib" if self.model is not None else "heuristic-fallback"
        data_attestation = (
            "Trained only on the public Poker44 benchmark API "
            "(https://api.poker44.net/api/v1/benchmark). No validator-private "
            "evaluation labels are used for training."
        )
        return build_local_model_manifest(
            repo_root=repo_root,
            implementation_files=impl_files,
            defaults={
                "model_name": str(meta.get("model_name") or PIPELINE_MODEL_NAME),
                "model_version": str(meta.get("model_version") or "v1"),
                "framework": str(meta.get("framework") or PIPELINE_FRAMEWORK),
                "license": "MIT",
                "repo_commit": self._git_commit(repo_root),
                "artifact_sha256": self._artifact_sha256(),
                "open_source": True,
                "inference_mode": inference_mode,
                "notes": PIPELINE_NOTES,
                "training_data_statement": data_attestation,
                "training_data_sources": ["poker44-public-benchmark"],
                "private_data_attestation": (
                    "This miner does not train on validator-only evaluation data."
                ),
                "data_attestation": data_attestation,
            },
        )

    def _log_startup(self, repo_root: Path) -> None:
        mode = "model" if self.model is not None else "heuristic"
        bt.logging.info(f"🂡 Poker44 miner started in {mode} mode.")
        bt.logging.info(
            f"Miner transparency status: {self.manifest_compliance['status']} "
            f"(missing_fields={self.manifest_compliance['missing_fields']} "
            f"violations={self.manifest_compliance['policy_violations']})"
        )
        bt.logging.info(
            f"Manifest | model={self.model_manifest.get('model_name', '')} "
            f"version={self.model_manifest.get('model_version', '')} "
            f"framework={self.model_manifest.get('framework', '')} "
            f"commit={self.model_manifest.get('repo_commit', '')} "
            f"digest={self.manifest_digest} inference_mode={self.model_manifest.get('inference_mode', '')}"
        )

    # ------------------------------------------------------------------ #
    # Forward
    # ------------------------------------------------------------------ #
    async def forward(self, synapse: DetectionSynapse) -> DetectionSynapse:
        chunks = synapse.chunks or []
        if self.model is not None:
            try:
                scores = self.model.predict_chunk_scores(chunks)
            except Exception as exc:  # pragma: no cover - defensive at runtime
                bt.logging.warning(f"Model inference failed ({exc}); heuristic fallback for this batch.")
                scores = [self.score_chunk(chunk) for chunk in chunks]
        else:
            scores = [self.score_chunk(chunk) for chunk in chunks]

        scores = [float(max(0.0, min(1.0, s))) for s in scores]
        synapse.risk_scores = scores
        synapse.predictions = [s >= 0.5 for s in scores]
        synapse.model_manifest = dict(self.model_manifest)
        bt.logging.info(f"Scored {len(chunks)} chunks (mode={'model' if self.model else 'heuristic'}).")
        return synapse

    # ------------------------------------------------------------------ #
    # Heuristic fallback (used only when no artifact is available)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _clamp01(value: float) -> float:
        return max(0.0, min(1.0, value))

    @classmethod
    def _score_hand(cls, hand: dict) -> float:
        actions = hand.get("actions") or []
        players = hand.get("players") or []
        streets = hand.get("streets") or []
        outcome = hand.get("outcome") or {}

        action_counts = Counter(action.get("action_type") for action in actions)
        meaningful_actions = max(
            1, sum(action_counts.get(k, 0) for k in ("call", "check", "bet", "raise", "fold"))
        )
        call_ratio = action_counts.get("call", 0) / meaningful_actions
        check_ratio = action_counts.get("check", 0) / meaningful_actions
        fold_ratio = action_counts.get("fold", 0) / meaningful_actions
        raise_ratio = action_counts.get("raise", 0) / meaningful_actions
        street_depth = len(streets) / 3.0
        showdown_flag = 1.0 if outcome.get("showdown") else 0.0
        player_count_signal = (6 - min(len(players), 6)) / 4.0 if players else 0.0

        score = 0.0
        score += 0.32 * street_depth
        score += 0.22 * showdown_flag
        score += 0.18 * cls._clamp01(call_ratio / 0.35)
        score += 0.12 * cls._clamp01(check_ratio / 0.30)
        score += 0.08 * cls._clamp01(player_count_signal)
        score -= 0.18 * cls._clamp01(fold_ratio / 0.55)
        score -= 0.10 * cls._clamp01(raise_ratio / 0.20)
        return cls._clamp01(score)

    @classmethod
    def score_chunk(cls, chunk: list) -> float:
        if not chunk:
            return 0.5
        hand_scores = [cls._score_hand(hand) for hand in chunk]
        return round(cls._clamp01(sum(hand_scores) / len(hand_scores)), 6)

    async def blacklist(self, synapse: DetectionSynapse) -> Tuple[bool, str]:
        return self.common_blacklist(synapse)

    async def priority(self, synapse: DetectionSynapse) -> float:
        return self.caller_priority(synapse)


if __name__ == "__main__":
    with Miner() as miner:
        mode = "model" if miner.model is not None else "heuristic"
        model_name = miner.model_manifest.get("model_name", "poker44")
        # Plain prints (flush=True) so `pm2 logs` shows a reliable heartbeat;
        # bittensor's bt.logging.info is filtered to WARNING by default.
        print(
            f"[{model_name}] ONLINE | uid={miner.uid} | mode={mode} | "
            f"netuid={miner.config.netuid} | axon_port={miner.config.axon.port}",
            flush=True,
        )
        bt.logging.info("Poker44 miner running...")
        while True:
            try:
                incentive = float(miner.metagraph.I[miner.uid])
            except Exception:
                incentive = float("nan")
            print(
                f"[{model_name}] heartbeat | uid={miner.uid} | "
                f"incentive={incentive:.6f} | block={miner.block}",
                flush=True,
            )
            bt.logging.info(f"Miner UID: {miner.uid} | Incentive: {incentive}")
            time.sleep(60)
