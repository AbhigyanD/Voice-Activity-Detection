"""Train a two-component GMM VAD model from frame-level features.

Usage
-----
Prepare a CSV with columns: ``filename``, ``start_sec``, ``end_sec``, ``label``
(label: 1 = speech, 0 = silence/noise), then run::

    python train/train_gmm.py \\
        --labels data/labels.csv \\
        --audio-dir data/samples \\
        --output models/gmm_vad.pkl \\
        --cv-folds 5

The script extracts MFCC + energy + ZCR features for each labeled frame window,
trains an ``sklearn.mixture.GaussianMixture`` with ``n_components=2``, and saves
the fitted model together with the speech-class index and decision threshold.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Allow running from the repo root without installing the package
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vad.features import FeatureConfig, extract_features
from vad.utils import load_audio

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("train_gmm")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a GMM-based VAD model.")
    p.add_argument("--labels", required=True, help="CSV with filename,start_sec,end_sec,label")
    p.add_argument("--audio-dir", required=True, help="Directory containing audio files")
    p.add_argument("--output", default="models/gmm_vad.pkl", help="Output model path")
    p.add_argument("--sample-rate", type=int, default=16_000)
    p.add_argument("--n-mfcc", type=int, default=13)
    p.add_argument("--n-components", type=int, default=2, help="GMM components per class")
    p.add_argument("--cv-folds", type=int, default=5)
    p.add_argument("--covariance-type", default="diag", choices=["full", "tied", "diag", "spherical"])
    p.add_argument("--random-seed", type=int, default=42)
    return p.parse_args()


def extract_segment_features(
    audio: np.ndarray,
    sr: int,
    start_sec: float,
    end_sec: float,
    feature_config: FeatureConfig,
) -> np.ndarray:
    """Extract features for the audio slice [start_sec, end_sec].

    Returns a 2-D array of shape (n_frames_in_segment, n_features).
    """
    start_sample = int(start_sec * sr)
    end_sample = int(end_sec * sr)
    segment = audio[start_sample:end_sample]
    if len(segment) < feature_config.win_length:
        return np.empty((0, 0), dtype=np.float32)
    feats = extract_features(segment, sr, feature_config)
    return feats.matrix


def build_dataset(
    labels_df: pd.DataFrame,
    audio_dir: Path,
    feature_config: FeatureConfig,
    sr: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build (X, y) from the labeled CSV.

    Args:
        labels_df: DataFrame with columns filename, start_sec, end_sec, label.
        audio_dir: Directory containing audio files.
        feature_config: Feature extraction parameters.
        sr: Target sample rate.

    Returns:
        Tuple of (X: float32, y: int) arrays.
    """
    all_features: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []

    audio_cache: dict[str, np.ndarray] = {}

    for _, row in labels_df.iterrows():
        filename = row["filename"]
        audio_path = audio_dir / filename

        if filename not in audio_cache:
            try:
                audio, _ = load_audio(audio_path, target_sr=sr)
                audio_cache[filename] = audio
            except Exception as exc:
                logger.warning("Could not load '%s': %s — skipping", audio_path, exc)
                continue

        audio = audio_cache[filename]
        feat_matrix = extract_segment_features(
            audio, sr, float(row["start_sec"]), float(row["end_sec"]), feature_config
        )
        if feat_matrix.size == 0:
            continue

        n_frames = feat_matrix.shape[0]
        all_features.append(feat_matrix)
        all_labels.append(np.full(n_frames, int(row["label"]), dtype=np.int32))

    if not all_features:
        raise RuntimeError("No features were extracted. Check your labels CSV and audio paths.")

    X = np.vstack(all_features).astype(np.float32)
    y = np.concatenate(all_labels)
    logger.info("Dataset: %d frames, %d speech / %d non-speech", len(y), (y == 1).sum(), (y == 0).sum())
    return X, y


def train_gmm(
    X: np.ndarray,
    y: np.ndarray,
    n_components: int,
    covariance_type: str,
    cv_folds: int,
    random_seed: int,
) -> Tuple[GaussianMixture, int, float]:
    """Fit a single GMM on all features and report cross-validated metrics.

    Strategy: fit one GMM per class (speech / non-speech), then at inference
    time compute the log-likelihood ratio to assign a speech probability.
    We expose a sklearn-compatible interface by wrapping the two GMMs in a
    single model object that implements ``predict_proba``.

    Args:
        X: Feature matrix (n_samples, n_features).
        y: Binary labels (0 = noise, 1 = speech).
        n_components: Number of Gaussian components per class.
        covariance_type: GMM covariance structure.
        cv_folds: Number of stratified CV folds.
        random_seed: RNG seed for reproducibility.

    Returns:
        ``(gmm_wrapper, speech_class_index, optimal_threshold)``
    """
    gmm_model = GMMVADModel(
        n_components=n_components,
        covariance_type=covariance_type,
        random_state=random_seed,
    )

    # Cross-validated predictions for reporting
    logger.info("Running %d-fold stratified cross-validation …", cv_folds)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_seed)
    cv_proba = _cross_val_proba(gmm_model, X, y, cv)
    cv_preds = (cv_proba >= 0.5).astype(int)

    logger.info("\n%s", classification_report(y, cv_preds, target_names=["noise", "speech"]))

    # Final fit on all data
    logger.info("Fitting final model on full dataset …")
    gmm_model.fit(X, y)

    # Find optimal threshold by sweeping on training data (quick heuristic)
    train_proba = gmm_model.predict_proba_speech(X)
    threshold = _find_optimal_threshold(y, train_proba)
    logger.info("Optimal decision threshold: %.3f", threshold)

    return gmm_model, 1, threshold


def _cross_val_proba(
    model: "GMMVADModel",
    X: np.ndarray,
    y: np.ndarray,
    cv: StratifiedKFold,
) -> np.ndarray:
    """Manual cross-validation for our custom GMMVADModel."""
    proba = np.zeros(len(y), dtype=np.float32)
    for train_idx, val_idx in cv.split(X, y):
        clone = GMMVADModel(
            n_components=model.n_components,
            covariance_type=model.covariance_type,
            random_state=model.random_state,
        )
        clone.fit(X[train_idx], y[train_idx])
        proba[val_idx] = clone.predict_proba_speech(X[val_idx])
    return proba


def _find_optimal_threshold(y: np.ndarray, proba: np.ndarray) -> float:
    """Sweep thresholds and return the one maximising F1 for class 1 (speech)."""
    from sklearn.metrics import f1_score

    best_t, best_f1 = 0.5, 0.0
    for t in np.arange(0.1, 0.9, 0.05):
        preds = (proba >= t).astype(int)
        f1 = f1_score(y, preds, pos_label=1, zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return float(best_t)


class GMMVADModel:
    """Two-class GMM VAD: one GMM per class, decision via log-likelihood ratio.

    Provides a ``predict_proba`` interface compatible with sklearn's API so
    it can be used with the VAD engine.
    """

    def __init__(
        self,
        n_components: int = 2,
        covariance_type: str = "diag",
        random_state: int = 42,
    ) -> None:
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.random_state = random_state
        self._gmm_noise: GaussianMixture | None = None
        self._gmm_speech: GaussianMixture | None = None
        self._scaler = StandardScaler()

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GMMVADModel":
        X_scaled = self._scaler.fit_transform(X)
        self._gmm_noise = GaussianMixture(
            n_components=self.n_components,
            covariance_type=self.covariance_type,
            random_state=self.random_state,
        ).fit(X_scaled[y == 0])
        self._gmm_speech = GaussianMixture(
            n_components=self.n_components,
            covariance_type=self.covariance_type,
            random_state=self.random_state,
        ).fit(X_scaled[y == 1])
        return self

    def predict_proba_speech(self, X: np.ndarray) -> np.ndarray:
        """Return probability of speech class for each frame."""
        X_scaled = self._scaler.transform(X)
        log_p_noise = self._gmm_noise.score_samples(X_scaled)   # type: ignore[union-attr]
        log_p_speech = self._gmm_speech.score_samples(X_scaled) # type: ignore[union-attr]
        # Softmax over the two log-likelihoods
        log_diff = log_p_speech - log_p_noise
        return 1.0 / (1.0 + np.exp(-log_diff))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return (n_samples, 2) array: column 0 = noise, column 1 = speech."""
        speech_proba = self.predict_proba_speech(X)
        return np.column_stack([1.0 - speech_proba, speech_proba])


def main() -> None:
    args = parse_args()

    labels_df = pd.read_csv(args.labels)
    required_cols = {"filename", "start_sec", "end_sec", "label"}
    if not required_cols.issubset(labels_df.columns):
        missing = required_cols - set(labels_df.columns)
        raise ValueError(f"Labels CSV is missing columns: {missing}")

    feature_config = FeatureConfig(
        sample_rate=args.sample_rate,
        n_mfcc=args.n_mfcc,
    )

    logger.info("Extracting features from %d labeled segments …", len(labels_df))
    X, y = build_dataset(
        labels_df,
        Path(args.audio_dir),
        feature_config,
        args.sample_rate,
    )

    gmm_model, speech_class, threshold = train_gmm(
        X, y,
        n_components=args.n_components,
        covariance_type=args.covariance_type,
        cv_folds=args.cv_folds,
        random_seed=args.random_seed,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": gmm_model,
            "speech_class": speech_class,
            "threshold": threshold,
            "feature_config": feature_config,
        },
        output_path,
    )
    logger.info("Model saved to '%s'", output_path)


if __name__ == "__main__":
    main()
