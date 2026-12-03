import json

import numpy as np
import pytest
import torch
from scipy.io import wavfile
from torch import nn


# Fine-tuning should change only the late pretrained layers and the ESC-50 head.
def test_partial_model_freezes_early_layers_and_uses_saved_head():
    from soundview.finetune_panns import (
        make_full_panns_model,
        make_partial_panns_model,
    )

    class SmallPanns(nn.Module):
        def __init__(self):
            super().__init__()
            self.early = nn.Linear(4, 4)
            self.conv_block6 = nn.Linear(4, 4)
            self.fc1 = nn.Linear(4, 2048)
            self.fc_audioset = nn.Linear(2048, 527)

        def forward(self, waveforms):
            features = self.fc1(self.conv_block6(self.early(waveforms)))
            return {"embedding": features}

    saved_head = nn.Sequential(nn.Dropout(0.2), nn.Linear(2048, 50))
    checkpoint = {
        "model_state_dict": saved_head.state_dict(),
        "feature_mean": torch.zeros(2048),
        "feature_scale": torch.ones(2048),
    }
    model = make_partial_panns_model(SmallPanns(), checkpoint)
    scores = model(torch.ones(2, 4))
    scores.sum().backward()

    assert scores.shape == (2, 50)
    assert model.backbone.early.weight.grad is None
    assert model.backbone.fc_audioset.weight.grad is None
    assert model.backbone.conv_block6.weight.grad is not None
    assert model.backbone.fc1.weight.grad is not None
    assert model.head[1].weight.grad is not None

    full_model = make_full_panns_model(SmallPanns(), checkpoint)
    full_model(torch.ones(2, 4)).sum().backward()
    assert full_model.backbone.early.weight.grad is not None
    assert full_model.backbone.fc_audioset.weight.grad is None


# Full fine-tuning uses all pretrained feature layers and saves a test report
# only after the best epoch has been chosen using validation.
def test_full_finetuning_saves_a_selected_test_report(tmp_path, monkeypatch):
    from soundview import finetune_panns
    from soundview.finetune_panns import train_full_panns_fold

    loaded_splits = []
    original_dataset = finetune_panns.PannsWaveformDataset

    class RecordingDataset(original_dataset):
        def __init__(self, data_dir, records, random_gain_db=0.0):
            loaded_splits.append(({record.fold for record in records}, random_gain_db))
            super().__init__(data_dir, records, random_gain_db=random_gain_db)

    monkeypatch.setattr(finetune_panns, "PannsWaveformDataset", RecordingDataset)

    class SmallPanns(nn.Module):
        def __init__(self):
            super().__init__()
            self.early = nn.Linear(4, 4)
            self.conv_block6 = nn.Linear(4, 4)
            self.fc1 = nn.Linear(4, 2048)
            self.fc_audioset = nn.Linear(2048, 527)

        def forward(self, waveforms):
            values = self.fc1(self.conv_block6(self.early(waveforms[:, :4])))
            return {"embedding": values}

    meta_dir = tmp_path / "meta"
    meta_dir.mkdir()
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    rows = ["filename,fold,target,category"]
    samples = np.zeros(4410, dtype=np.int16)
    for fold in range(1, 6):
        for target in range(2):
            filename = f"fold{fold}_{target}.wav"
            rows.append(f"{filename},{fold},{target},class_{target}")
            wavfile.write(audio_dir / filename, 44100, samples)
    (meta_dir / "esc50.csv").write_text("\n".join(rows), encoding="utf-8")

    head = nn.Sequential(nn.Dropout(0.2), nn.Linear(2048, 50))
    checkpoint = {
        "model_state_dict": head.state_dict(),
        "feature_mean": torch.zeros(2048),
        "feature_scale": torch.ones(2048),
        "test_fold": 5,
        "validation_macro_f1": 0.1,
    }
    result = train_full_panns_fold(
        SmallPanns(),
        checkpoint,
        tmp_path,
        tmp_path / "full_fold5",
        test_fold=5,
        epochs=1,
        batch_size=2,
        accumulation_steps=2,
        random_gain_db=6.0,
        device=torch.device("cpu"),
    )

    assert result["model"] == "panns_full_finetune"
    assert result["test_fold"] == 5
    assert result["test_clips"] == 2
    assert (tmp_path / "full_fold5" / "best_full.pt").is_file()
    assert (tmp_path / "full_fold5" / "training_summary.json").is_file()
    assert (tmp_path / "full_fold5" / "test_evaluation.json").is_file()
    assert loaded_splits == [({2, 3, 4}, 6.0), ({1}, 0.0), ({5}, 0.0)]
    summary = json.loads(
        (tmp_path / "full_fold5" / "training_summary.json").read_text(encoding="utf-8")
    )
    assert summary["settings"]["random_gain_db"] == 6.0


# Changing gain scales the floating waveform without clipping it or changing
# its duration or label. The default dataset leaves the waveform unchanged.
def test_random_gain_scales_waveforms_reproducibly(tmp_path):
    from soundview.data import Esc50Record
    from soundview.finetune_panns import PannsWaveformDataset

    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    wavfile.write(audio_dir / "sound.wav", 44100, np.full(4410, 30000, np.int16))
    records = [Esc50Record("sound.wav", 2, 0, "dog")]
    clean = PannsWaveformDataset(tmp_path, records)
    augmented = PannsWaveformDataset(tmp_path, records, random_gain_db=6.0)
    original, label = clean[0]
    torch.manual_seed(42)
    expected_db = torch.empty(()).uniform_(-6.0, 6.0).item()
    expected_gain = 10 ** (expected_db / 20)
    torch.manual_seed(42)
    changed, changed_label = augmented[0]

    torch.testing.assert_close(changed, original * expected_gain)
    assert changed_label == label == 0
    assert changed.shape == original.shape
    assert changed.abs().max() > 1.0
    torch.testing.assert_close(clean[0][0], original)


# Resume only a completed fold whose checkpoint, split, and settings match.
def test_load_completed_full_fold_checks_saved_run(tmp_path):
    from soundview.finetune_panns import load_completed_full_fold

    settings = {"epochs": 20, "precision": "float32"}
    assert load_completed_full_fold(tmp_path, 5, settings) is None

    (tmp_path / "best_full.pt").touch()
    summary = {
        "model": "panns_full_finetune",
        "test_fold_reserved": 5,
        "validation_fold": 1,
        "best_epoch": 3,
        "best_validation_macro_f1": 0.88,
        "settings": settings,
    }
    report = {
        "model": "panns_full_finetune",
        "test_fold": 5,
        "test_clips": 400,
        "checkpoint_epoch": 3,
        "checkpoint_validation_macro_f1": 0.88,
    }
    (tmp_path / "training_summary.json").write_text(
        json.dumps(summary), encoding="utf-8"
    )
    (tmp_path / "test_evaluation.json").write_text(json.dumps(report), encoding="utf-8")

    assert load_completed_full_fold(tmp_path, 5, settings) == report
    assert (
        load_completed_full_fold(tmp_path, 5, {**settings, "random_gain_db": 0.0})
        == report
    )
    with pytest.raises(ValueError, match="different settings"):
        load_completed_full_fold(tmp_path, 5, {**settings, "random_gain_db": 6.0})
    with pytest.raises(ValueError, match="different settings"):
        load_completed_full_fold(tmp_path, 5, {"epochs": 10})
