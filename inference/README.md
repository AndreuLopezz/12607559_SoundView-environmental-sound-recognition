# Terminal inference

This is the Assignment 2 execution interface. From the repository root, create and activate a Python 3.11 environment using Conda or `venv`, as described in [the main README](../README.md#install-and-check-locally), then install the project dependencies:

```powershell
python -m pip install -r requirements.txt
```

Put WAV files in `inference/input/` and run:

```powershell
python -m soundview.predict
```

Accepted clips are exactly five seconds long, mono, 16-bit PCM, and 44,100 Hz. Each valid clip produces a class name and model confidence in the terminal. Results are saved to `inference/output/predictions.csv`. The file is replaced on each run. Input files are left unchanged, and incompatible clips are reported and skipped.

## Example clips

[The examples directory](examples/README.md) provides six ESC-50 clips with expected labels and attribution. Download them and classify all six together:

```powershell
python inference/examples/download.py
python -m soundview.predict --input-dir inference/examples --output-dir inference/output/examples
```

The WAV files are downloaded locally and remain outside Git. To try one clip with the default command, copy it from `inference/examples/` to `inference/input/`. Every WAV in the input folder is processed.

To try other ESC-50 clips, follow the [dataset download instructions in the main README](../README.md#install-and-check-locally), then copy any WAV files from `../datasets/ESC-50/audio/` into `inference/input/` and run `python -m soundview.predict`.

The first run retrieves the trained checkpoint from the published [model-v1 release](https://github.com/AndreuLopezz/12607559_SoundView-environmental-sound-recognition/releases/tag/model-v1) and downloads the pinned official PANNs source. Both are cached under `checkpoints/`. Later runs reuse the locally stored model and source without downloading them again. Model identity and checksum are recorded in `soundview/model_info.json`. Local CPU inference and a fresh release download have been tested.

The executable model is the selected-parameter CNN14 checkpoint from fold 5, epoch 11. Its held-out fold-5 accuracy was 0.8800 and macro-F1 was 0.8781. The five-fold experiment's mean macro-F1 of 0.8820 combines five separately trained models and is not this single checkpoint's individual score. Confidence is an uncalibrated model estimate.

Assignment 3 will add a graphical Gradio interface for short clips and configurable visual alerts. Continuous listening is possible future work beyond that minimum version.
