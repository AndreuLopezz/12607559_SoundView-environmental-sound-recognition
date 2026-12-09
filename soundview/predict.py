"""Classify supported WAV files from a folder using the saved SoundView model."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

from soundview.finetune_panns import PannsEsc50Model
from soundview.model_assets import (
    CHECKPOINTS_DIR,
    PROJECT_DIR,
    ensure_checkpoint,
    ensure_panns_source,
    read_model_info,
)
from soundview.panns import build_panns_model, prepare_panns_audio


# Restore the complete ESC-50 model using the same wrapper as the training code.
def load_finetuned_model(
    checkpoint_path: Path,
    source_dir: Path,
    expected_fold: int,
    expected_epoch: int,
) -> torch.nn.Module:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("test_fold") != expected_fold:
        raise ValueError("Checkpoint belongs to a different test fold")
    if checkpoint.get("epoch") != expected_epoch:
        raise ValueError("Checkpoint belongs to a different selected epoch")
    state = checkpoint.get("model_state_dict")
    if state is None:
        raise ValueError("Expected an adapted ESC-50 checkpoint")
    if not isinstance(state, dict):
        raise TypeError("Checkpoint state must be a dictionary of tensors")
    for name, value in state.items():
        if (
            not isinstance(value, torch.Tensor)
            or not torch.isfinite(value).all().item()
        ):
            raise ValueError(f"Checkpoint contains invalid values in {name}")
    mean = state.get("feature_mean")
    scale = state.get("feature_scale")
    if mean is None or scale is None or mean.shape != (2048,) or scale.shape != (2048,):
        raise ValueError("Checkpoint must include the saved feature normalization")
    if not (scale > 0).all().item():
        raise ValueError("Feature normalization scales must be positive")
    head_state = {
        name.removeprefix("head."): value
        for name, value in state.items()
        if name.startswith("head.")
    }
    saved_head = {
        "model_state_dict": head_state,
        "feature_mean": mean,
        "feature_scale": scale,
    }
    backbone = build_panns_model(source_dir)
    model = PannsEsc50Model(backbone, saved_head, train_all=False)
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False)
    return model.cpu().eval()


# Match the WAV format used in the experiments before applying PANNs resampling.
def read_prediction_audio(path: Path) -> torch.Tensor:
    sample_rate, samples = wavfile.read(path)
    if sample_rate != 44100 or samples.ndim != 1 or samples.dtype != np.int16:
        raise ValueError("Expected a mono 16-bit PCM WAV at 44,100 Hz")
    if len(samples) != 44100 * 5:
        raise ValueError("Expected an audio clip of exactly five seconds")
    audio = samples.astype(np.float32) / 32768.0
    return torch.from_numpy(prepare_panns_audio(audio)).unsqueeze(0)


# Process each file independently so one invalid clip does not discard other results.
@torch.inference_mode()
def predict_directory(
    input_dir: Path,
    output_path: Path,
    model: torch.nn.Module,
    class_names: list[str],
) -> int:
    files = sorted(
        (
            path
            for path in Path(input_dir).iterdir()
            if path.is_file() and path.suffix.lower() == ".wav"
        ),
        key=lambda path: path.name.casefold(),
    )
    rows = []
    failures = 0
    for path in files:
        try:
            waveform = read_prediction_audio(path)
            scores = model(waveform)
            if scores.shape != (1, 50) or not torch.isfinite(scores).all().item():
                raise ValueError("The model did not return 50 finite class scores")
            confidence, prediction = scores.softmax(dim=1).max(dim=1)
            class_id = prediction.item()
            row = {
                "filename": path.name,
                "class_id": class_id,
                "class_name": class_names[class_id],
                "confidence": confidence.item(),
            }
            rows.append(row)
            print(
                f"{path.name}: {row['class_name']} (confidence {row['confidence']:.1%})"
            )
        except (OSError, ValueError, RuntimeError) as error:
            failures += 1
            print(f"Skipped {path.name}: {error}")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=["filename", "class_id", "class_name", "confidence"]
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} predictions to {output_path}")
    return failures


# Default paths let a user copy WAV files into the input folder and run one command.
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Classify five-second WAV files with SoundView"
    )
    parser.add_argument(
        "--input-dir", type=Path, default=PROJECT_DIR / "inference" / "input"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_DIR / "inference" / "output"
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--source-dir", type=Path)
    args = parser.parse_args(argv)
    if not args.input_dir.is_dir() or not any(
        path.is_file() and path.suffix.lower() == ".wav"
        for path in args.input_dir.iterdir()
    ):
        print(f"Place at least one five-second WAV file in {args.input_dir}")
        return 1
    try:
        info = read_model_info()
        checkpoint = ensure_checkpoint(info, CHECKPOINTS_DIR, args.checkpoint)
        source_dir = args.source_dir or ensure_panns_source(
            CHECKPOINTS_DIR, info["source_commit"]
        )
        model = load_finetuned_model(
            checkpoint, source_dir, info["test_fold"], info["checkpoint_epoch"]
        )
        failures = predict_directory(
            args.input_dir,
            args.output_dir / "predictions.csv",
            model,
            info["class_names"],
        )
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        ImportError,
    ) as error:
        print(f"Inference failed: {error}")
        return 1
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
