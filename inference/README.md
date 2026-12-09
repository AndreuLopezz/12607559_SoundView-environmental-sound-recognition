# Terminal inference

This is the Assignment 2 execution interface. From the repository root, activate the Python environment and install the PANNs dependencies:

```powershell
conda activate soundview
python -m pip install -r requirements-panns.txt
```

Put WAV files in `inference/input/` and run:

```powershell
python -m soundview.predict
```

Accepted clips are exactly five seconds long, mono, 16-bit PCM, and 44,100 Hz. Each valid clip produces a class name and model confidence in the terminal. Results are saved to `inference/output/predictions.csv`. The file is replaced on each run. Input files are left unchanged, and incompatible clips are reported and skipped.

The first run retrieves the trained checkpoint from the published [model-v1 release](https://github.com/AndreuLopezz/12607559_SoundView-environmental-sound-recognition/releases/tag/model-v1) and downloads the pinned official PANNs source. Both are cached under `checkpoints/`. Later runs can use these cached files without Drive access. Model identity and checksum are recorded in `soundview/model_info.json`. Local CPU inference and a fresh release download have been tested.

The executable model is the selected-parameter CNN14 checkpoint from fold 5, epoch 11. Its held-out fold-5 accuracy was 0.8800 and macro-F1 was 0.8781. The five-fold experiment's mean macro-F1 of 0.8820 combines five separately trained models and is not this single checkpoint's individual score. Confidence is an uncalibrated model estimate.

Assignment 3 will add a graphical Gradio interface for short clips and configurable visual alerts. Continuous listening is possible future work beyond that minimum version.
