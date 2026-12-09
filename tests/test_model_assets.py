import hashlib
import io
from zipfile import ZipFile

import pytest


# Check the downloaded bytes and reuse an already verified file without network access.
def test_download_verified_checks_integrity_and_reuses_cache(tmp_path, monkeypatch):
    from soundview import model_assets

    payload = b"test checkpoint contents"
    digest = hashlib.sha256(payload).hexdigest()
    calls = []

    def open_download(url, timeout):
        calls.append(url)
        return io.BytesIO(payload)

    monkeypatch.setattr(model_assets, "urlopen", open_download)
    destination = tmp_path / "model.pt"
    model_assets.download_verified("https://example.test/model.pt", destination, digest)
    model_assets.download_verified("https://example.test/model.pt", destination, digest)
    assert destination.read_bytes() == payload
    assert len(calls) == 1
    bad_destination = tmp_path / "bad.pt"
    with pytest.raises(ValueError, match="checksum"):
        model_assets.download_verified(
            "https://example.test/model.pt", bad_destination, "0" * 64
        )
    assert not bad_destination.exists()
    assert not bad_destination.with_name("bad.pt.part").exists()


# Unconfigured release metadata must not trigger a download of unverified weights.
def test_checkpoint_requires_a_configured_checksum(tmp_path):
    from soundview.model_assets import ensure_checkpoint

    with pytest.raises(ValueError, match="checksum"):
        ensure_checkpoint({"sha256": None}, tmp_path)


# Extract only a safe archive and mark the pinned source complete after extraction.
@pytest.mark.parametrize("layout", ["valid", "traversal", "wrong_root"])
def test_panns_source_download_stays_in_cache(tmp_path, monkeypatch, layout):
    from soundview import model_assets

    commit = "a" * 40
    root_name = f"audioset_tagging_cnn-{commit}"
    if layout == "wrong_root":
        root_name = f"other-{commit}"
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr(f"{root_name}/pytorch/models.py", "# model source\n")
        archive.writestr(f"{root_name}/pytorch/pytorch_utils.py", "# helpers\n")
        if layout == "traversal":
            archive.writestr(f"{root_name}/../../outside.py", "# invalid\n")
    monkeypatch.setattr(
        model_assets, "urlopen", lambda *args, **kwargs: io.BytesIO(buffer.getvalue())
    )
    if layout != "valid":
        with pytest.raises(ValueError, match="archive"):
            model_assets.ensure_panns_source(tmp_path, commit)
        assert not (tmp_path.parent / "outside.py").exists()
    else:
        source_dir = model_assets.ensure_panns_source(tmp_path, commit)
        assert (source_dir / "pytorch" / "models.py").is_file()
        assert model_assets.ensure_panns_source(tmp_path, commit) == source_dir
