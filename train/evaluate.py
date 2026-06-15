"""Evaluation script: frame-level metrics, latency benchmarks, and plots.

Usage
-----
::

    python train/evaluate.py \\
        --labels data/labels.csv \\
        --audio-dir data/samples \\
        --config config.yaml \\
        --output-dir reports/

This will print a metrics table and save ROC curve + confusion matrix plots
to *output-dir*.

Metrics computed
----------------
* Frame-level: accuracy, precision, recall, F1 (binary speech vs. noise)
* Latency: mean + p95 wall-clock ms per audio file
* ROC-AUC (GMM backend only, requires probability scores)
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vad.features import FeatureConfig, extract_features
from vad.pipeline import VADConfig, VADPipeline
from vad.utils import load_audio

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("evaluate")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate VAD pipeline.")
    p.add_argument("--labels", required=True, help="CSV: filename,start_sec,end_sec,label")
    p.add_argument("--audio-dir", required=True)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--output-dir", default="reports")
    p.add_argument("--sample-rate", type=int, default=16_000)
    p.add_argument("--frame-duration-ms", type=int, default=30)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Label helpers
# ---------------------------------------------------------------------------

def build_frame_labels(
    labels_df: pd.DataFrame,
    audio: np.ndarray,
    sr: int,
    hop_length: int = 160,
) -> np.ndarray:
    """Convert segment-level labels to frame-level binary array.

    Args:
        labels_df: Subset of labels for a single audio file.
        audio: The full audio waveform.
        sr: Sample rate.
        hop_length: Hop length used for feature frames.

    Returns:
        1-D int array of length n_frames (0 = noise, 1 = speech).
    """
    n_frames = 1 + (len(audio) - 1) // hop_length
    frame_labels = np.zeros(n_frames, dtype=np.int32)

    for _, row in labels_df.iterrows():
        if int(row["label"]) != 1:
            continue
        start_frame = int(row["start_sec"] * sr // hop_length)
        end_frame = int(row["end_sec"] * sr // hop_length)
        frame_labels[start_frame : min(end_frame + 1, n_frames)] = 1

    return frame_labels


def segments_to_frame_labels(
    segments: List[Tuple[float, float]],
    n_frames: int,
    sr: int,
    hop_length: int = 160,
) -> np.ndarray:
    """Convert (start_sec, end_sec) segments to frame-level binary labels."""
    labels = np.zeros(n_frames, dtype=np.int32)
    for start, end in segments:
        sf = int(start * sr // hop_length)
        ef = int(end * sr // hop_length)
        labels[sf : min(ef + 1, n_frames)] = 1
    return labels


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, float]:
    """Compute accuracy, precision, recall, F1 for binary predictions."""
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_roc(y_true: np.ndarray, y_score: np.ndarray, output_dir: Path) -> None:
    """Save a ROC curve plot to *output_dir/roc_curve.png*."""
    try:
        import matplotlib.pyplot as plt
        from sklearn.metrics import RocCurveDisplay, roc_auc_score
    except ImportError:
        logger.warning("matplotlib/sklearn not available; skipping ROC plot")
        return

    auc = roc_auc_score(y_true, y_score)
    fig, ax = plt.subplots(figsize=(6, 6))
    RocCurveDisplay.from_predictions(y_true, y_score, ax=ax, name=f"GMM VAD (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.set_title("ROC Curve — VAD Frame Classification")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    fig.tight_layout()
    out = output_dir / "roc_curve.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    logger.info("ROC curve saved → '%s' (AUC=%.3f)", out, auc)


def plot_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, output_dir: Path
) -> None:
    """Save a confusion matrix heatmap to *output_dir/confusion_matrix.png*."""
    try:
        import matplotlib.pyplot as plt
        from sklearn.metrics import ConfusionMatrixDisplay
    except ImportError:
        logger.warning("matplotlib not available; skipping confusion matrix plot")
        return

    fig, ax = plt.subplots(figsize=(5, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred,
        display_labels=["Noise/Silence", "Speech"],
        cmap="Blues",
        ax=ax,
    )
    ax.set_title("Confusion Matrix — Frame-Level VAD")
    fig.tight_layout()
    out = output_dir / "confusion_matrix.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    logger.info("Confusion matrix saved → '%s'", out)


def plot_latency_histogram(latencies_ms: List[float], output_dir: Path) -> None:
    """Save a latency distribution histogram."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(latencies_ms, bins=min(30, len(latencies_ms)), color="steelblue", edgecolor="white")
    p95 = float(np.percentile(latencies_ms, 95))
    ax.axvline(p95, color="red", linestyle="--", label=f"p95 = {p95:.0f} ms")
    ax.set_xlabel("Latency (ms)")
    ax.set_ylabel("Files")
    ax.set_title("Per-File Latency Distribution")
    ax.legend()
    fig.tight_layout()
    out = output_dir / "latency_histogram.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    logger.info("Latency histogram saved → '%s'", out)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    labels_df = pd.read_csv(args.labels)
    audio_dir = Path(args.audio_dir)

    config = VADConfig.from_yaml(args.config)
    pipeline = VADPipeline(config)

    hop_length = config.feature.hop_length
    all_true: List[np.ndarray] = []
    all_pred: List[np.ndarray] = []
    all_proba: List[np.ndarray] = []
    latencies_ms: List[float] = []

    for filename in labels_df["filename"].unique():
        audio_path = audio_dir / filename
        file_labels = labels_df[labels_df["filename"] == filename]

        try:
            audio, sr = load_audio(audio_path, target_sr=args.sample_rate)
        except Exception as exc:
            logger.warning("Skipping '%s': %s", filename, exc)
            continue

        t0 = time.perf_counter()
        segments = pipeline.process(str(audio_path))
        latencies_ms.append((time.perf_counter() - t0) * 1_000)

        feats = extract_features(audio, sr, config.feature)
        n_frames = feats.n_frames

        y_true = build_frame_labels(file_labels, audio, sr, hop_length)[:n_frames]
        y_pred_seg = segments_to_frame_labels(segments, n_frames, sr, hop_length)

        all_true.append(y_true)
        all_pred.append(y_pred_seg)

        # Probabilities (GMM backend only — skip if webrtc)
        try:
            from vad.denoiser import Denoiser
            denoised = Denoiser(config.denoiser).denoise(audio, sr)
            proba = pipeline._engine.frame_probabilities(denoised, sr)[:n_frames]
            all_proba.append(proba)
        except Exception:
            pass

    if not all_true:
        logger.error("No files were evaluated. Check --labels and --audio-dir.")
        return

    y_true_all = np.concatenate(all_true)
    y_pred_all = np.concatenate(all_pred)

    metrics = compute_metrics(y_true_all, y_pred_all)
    p95 = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0

    print("\n" + "=" * 60)
    print("  VAD Evaluation Results")
    print("=" * 60)
    print(f"  Files evaluated : {len(latencies_ms)}")
    print(f"  Total frames    : {len(y_true_all):,}")
    print("-" * 60)
    print(f"  Accuracy        : {metrics['accuracy']:.4f}")
    print(f"  Precision       : {metrics['precision']:.4f}")
    print(f"  Recall          : {metrics['recall']:.4f}")
    print(f"  F1              : {metrics['f1']:.4f}")
    print("-" * 60)
    print(f"  Latency mean    : {np.mean(latencies_ms):.0f} ms")
    print(f"  Latency p95     : {p95:.0f} ms")
    print("=" * 60 + "\n")

    # Save CSV summary
    summary_df = pd.DataFrame(
        [{**metrics, "latency_mean_ms": np.mean(latencies_ms), "latency_p95_ms": p95}]
    )
    summary_df.to_csv(output_dir / "metrics_summary.csv", index=False)
    logger.info("Metrics saved → '%s'", output_dir / "metrics_summary.csv")

    # Plots
    plot_confusion_matrix(y_true_all, y_pred_all, output_dir)
    plot_latency_histogram(latencies_ms, output_dir)

    if all_proba:
        y_proba_all = np.concatenate(all_proba)
        if len(y_proba_all) == len(y_true_all):
            plot_roc(y_true_all, y_proba_all, output_dir)


if __name__ == "__main__":
    main()
