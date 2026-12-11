"""Download the small ESC-50 sample set used for the inference demonstration."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve


# Retrieve the original clips and reuse files whose contents already match.
def main() -> None:
    examples_dir = Path(__file__).resolve().parent
    manifest = json.loads((examples_dir / "examples.json").read_text(encoding="utf-8"))
    source_url = (
        "https://raw.githubusercontent.com/karolpiczak/ESC-50/"
        f"{manifest['source_commit']}/audio"
    )
    for example in manifest["examples"]:
        destination = examples_dir / example["filename"]
        if (
            destination.is_file()
            and hashlib.sha256(destination.read_bytes()).hexdigest()
            == example["sha256"]
        ):
            print(f"Already available: {destination.name}")
            continue
        temporary_path = destination.with_suffix(".wav.part")
        try:
            urlretrieve(f"{source_url}/{destination.name}", temporary_path)
            if (
                hashlib.sha256(temporary_path.read_bytes()).hexdigest()
                != example["sha256"]
            ):
                raise ValueError(
                    f"Downloaded clip checksum differs: {destination.name}"
                )
            temporary_path.replace(destination)
        finally:
            temporary_path.unlink(missing_ok=True)
        print(f"Downloaded: {destination.name}")


if __name__ == "__main__":
    main()
