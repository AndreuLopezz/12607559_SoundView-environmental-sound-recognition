"""Download and cache the checkpoint and PANNs source used for inference."""

import hashlib
import io
import json
import shutil
from pathlib import Path, PurePosixPath
from urllib.request import urlopen
from zipfile import ZipFile

PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_INFO_PATH = Path(__file__).with_name("model_info.json")
CHECKPOINTS_DIR = PROJECT_DIR / "checkpoints"


# Keep the class order and model identity next to the inference code.
def read_model_info(path: Path = MODEL_INFO_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# Hash in chunks so a large checkpoint does not need a second copy in memory.
def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# Download to a temporary file and accept it only when its checksum matches.
def download_verified(url: str, destination: Path, expected_sha256: str) -> Path:
    destination = Path(destination)
    if destination.is_file():
        if file_sha256(destination) != expected_sha256:
            raise ValueError(f"Cached checkpoint checksum differs: {destination}")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_name(f"{destination.name}.part")
    try:
        print(f"Downloading model to {destination}")
        with urlopen(url, timeout=120) as response, temporary_path.open("wb") as file:
            shutil.copyfileobj(response, file)
        if file_sha256(temporary_path) != expected_sha256:
            raise ValueError("Downloaded checkpoint checksum differs")
        temporary_path.replace(destination)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return destination


# Reuse the selected checkpoint locally or download the published release.
def ensure_checkpoint(
    info: dict,
    cache_dir: Path = CHECKPOINTS_DIR,
    checkpoint_path: Path | None = None,
) -> Path:
    if not info.get("sha256"):
        raise ValueError("The model checksum is missing from model_info.json")
    destination = checkpoint_path or Path(cache_dir) / info["filename"]
    return download_verified(info["url"], destination, info["sha256"])


# Cache the pinned official source without requiring Git on the user's machine.
def ensure_panns_source(cache_dir: Path, commit: str) -> Path:
    source_dir = Path(cache_dir) / "panns_source" / commit
    marker = source_dir / ".complete"
    required = [
        source_dir / "pytorch" / name for name in ["models.py", "pytorch_utils.py"]
    ]
    if (
        marker.is_file()
        and marker.read_text(encoding="utf-8") == commit
        and all(path.is_file() for path in required)
    ):
        return source_dir
    url = f"https://github.com/qiuqiangkong/audioset_tagging_cnn/archive/{commit}.zip"
    print("Downloading the pinned PANNs source")
    with urlopen(url, timeout=120) as response:
        archive_bytes = response.read()
    with ZipFile(io.BytesIO(archive_bytes)) as archive:
        members = []
        archive_root = f"audioset_tagging_cnn-{commit}"
        for item in archive.infolist():
            parts = PurePosixPath(item.filename).parts
            if (
                not parts
                or "\\" in item.filename
                or PurePosixPath(item.filename).is_absolute()
                or ".." in parts
                or parts[0] != archive_root
            ):
                raise ValueError("Unsafe path in PANNs source archive")
            members.append((item, parts[1:]))
        for item, parts in members:
            destination = source_dir.joinpath(*parts)
            if not destination.resolve().is_relative_to(source_dir.resolve()):
                raise ValueError("Unsafe extraction path in PANNs source archive")
            if item.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(item) as source, destination.open("wb") as file:
                    shutil.copyfileobj(source, file)
    if not all(path.is_file() for path in required):
        raise ValueError("The PANNs source archive is incomplete")
    marker.write_text(commit, encoding="utf-8")
    return source_dir
