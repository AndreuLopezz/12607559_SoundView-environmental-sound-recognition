import csv

import numpy as np
import pytest
import torch
from scipy.io import wavfile
from torch import nn


# Build the same wrapper layout as CNN14 with a small backbone for CPU tests.
def make_saved_model(tmp_path):
    from soundview.finetune_panns import PannsEsc50Model

    class SmallBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv_block6 = nn.Linear(4, 4)
            self.fc1 = nn.Linear(4, 2048)
            self.fc_audioset = nn.Linear(2048, 527)

        def forward(self, waveforms):
            return {"embedding": self.fc1(self.conv_block6(waveforms[:, :4]))}

    head = nn.Sequential(nn.Dropout(0.2), nn.Linear(2048, 50))
    saved_head = {
        "model_state_dict": head.state_dict(),
        "feature_mean": torch.zeros(2048),
        "feature_scale": torch.ones(2048),
    }
    model = PannsEsc50Model(SmallBackbone(), saved_head, train_all=False).eval()
    checkpoint_path = tmp_path / "model.pt"
    torch.save(
        {"model_state_dict": model.state_dict(), "test_fold": 5, "epoch": 11},
        checkpoint_path,
    )
    return model, checkpoint_path, SmallBackbone


# The inference loader must restore the adapted head and its normalization.
def test_load_finetuned_model_restores_saved_predictions(tmp_path, monkeypatch):
    from soundview import predict

    original, checkpoint_path, backbone_type = make_saved_model(tmp_path)
    monkeypatch.setattr(predict, "build_panns_model", lambda _: backbone_type())
    restored = predict.load_finetuned_model(checkpoint_path, tmp_path, 5, 11)
    waveforms = torch.ones(2, 4)
    torch.testing.assert_close(restored(waveforms), original(waveforms))
    assert not restored.training
    assert all(not parameter.requires_grad for parameter in restored.parameters())
    with pytest.raises(ValueError, match="fold"):
        predict.load_finetuned_model(checkpoint_path, tmp_path, 4, 11)


# Input validation preserves the supported PCM format and rejects incompatible clips.
@pytest.mark.parametrize("case", ["valid", "stereo", "rate", "duration", "dtype"])
def test_read_prediction_audio_checks_input_format(tmp_path, case):
    from soundview.predict import read_prediction_audio

    samples = np.full(220500, 8192, dtype=np.int16)
    rate = 44100
    if case == "stereo":
        samples = np.column_stack([samples, samples])
    elif case == "rate":
        rate = 48000
    elif case == "duration":
        samples = samples[:44100]
    elif case == "dtype":
        samples = samples.astype(np.float32)
    path = tmp_path / "clip.wav"
    wavfile.write(path, rate, samples)
    if case != "valid":
        with pytest.raises(ValueError):
            read_prediction_audio(path)
    else:
        waveform = read_prediction_audio(path)
        assert waveform.shape == (1, 160000)
        assert waveform.dtype == torch.float32
        assert waveform[0, 100:-100].mean().item() == pytest.approx(0.25, abs=0.01)


# Batch inference keeps valid results when another input clip is incompatible.
def test_predict_directory_writes_results_and_reports_invalid_audio(tmp_path, capsys):
    from soundview.predict import predict_directory

    class FixedModel(nn.Module):
        def forward(self, waveforms):
            scores = torch.zeros(len(waveforms), 50)
            scores[:, 7] = 10
            return scores

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    samples = np.zeros(220500, dtype=np.int16)
    wavfile.write(input_dir / "good.WAV", 44100, samples)
    wavfile.write(input_dir / "short.wav", 44100, samples[:100])
    output_path = tmp_path / "output" / "predictions.csv"
    labels = [f"class_{index}" for index in range(50)]
    failures = predict_directory(input_dir, output_path, FixedModel(), labels)
    with output_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert failures == 1
    assert len(rows) == 1
    assert rows[0]["filename"] == "good.WAV"
    assert rows[0]["class_name"] == "class_7"
    assert float(rows[0]["confidence"]) > 0.99
    assert "short.wav" in capsys.readouterr().out


# An empty input folder should show instructions before downloading any model.
def test_empty_input_folder_does_not_download_weights(tmp_path, monkeypatch):
    from soundview import predict

    def unexpected_download(*args, **kwargs):
        raise AssertionError("Empty input must not download weights")

    monkeypatch.setattr(predict, "ensure_checkpoint", unexpected_download)
    assert predict.main(["--input-dir", str(tmp_path)]) == 1
