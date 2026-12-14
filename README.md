# SoundView

SoundView recognizes environmental sounds from short audio clips. This Applied Deep Learning project compares a small CNN trained from scratch with AudioSet-pretrained PANNs CNN14. The [Assignment 1 proposal](<Assignment 1.md>) explains the motivation and planned visual alert prototype.

## Assignment 2 results

The primary metric is **mean macro-F1 over the five official ESC-50 test folds**. The target set before training was **at least 0.50**. The best configuration achieved **0.8820**, exceeding the target.

| Experiment | Test accuracy | Mean fold macro-F1 | Pooled macro-F1 |
|---|---:|---:|---:|
| Small CNN from scratch | 0.5055 | 0.4825 | 0.4942 |
| Frozen CNN14 and trained ESC-50 head | 0.8565 | 0.8536 | 0.8555 |
| Full CNN14 fine-tuning | 0.8735 | 0.8709 | 0.8727 |
| Full CNN14 with selected hyperparameters | **0.8840** | **0.8820** | **0.8832** |
| Selected hyperparameters with Random Gain | 0.8795 | 0.8771 | 0.8786 |

The detailed scores, selected epochs, validation trials, and alert-class results are in [RESULTS.md](notebooks/experiments/RESULTS.md). Each five-fold report covers every official clip once. Accuracy is the proportion classified correctly. Mean fold macro-F1 averages the five separate fold scores, while pooled macro-F1 combines all predictions.

Eight validation-only trials compared the CNN14 and head learning rates, weight decay, and classifier dropout. The selected configuration raised development validation macro-F1 from 0.8806 to 0.8923 and improved the five-fold result shown above.

Random Gain changed training clip volume uniformly between -6 and +6 dB. It reduced overall accuracy by nine correct clips, although siren F1 improved from 0.8506 to 0.8810. The configuration without augmentation remains the best overall result. Siren F1 is still below the frozen model's 0.9367, illustrating that the highest overall score does not imply the best performance for every alert category.

## Evaluation and model settings

ESC-50 contains 2,000 five-second recordings, 50 balanced classes, and five predefined folds. Each experiment trains on three folds, validates on the next fold after its held-out test fold, and scores the selected checkpoint on that test fold. PANNs feature normalization is fitted only to training clips. Augmentation applies only to training audio.

The selected CNN14 configuration uses backbone learning rate `3e-6`, head learning rate `1e-5`, AdamW weight decay `0.01`, head dropout `0.2`, batch size 2, gradient accumulation 4, gradient clipping at 1.0, and seed 42. Training runs for at most 20 epochs with patience 5, selecting the highest validation macro-F1. Full fine-tuning uses float32 after the initial float16 run produced non-finite losses. The small CNN uses learning rate `0.001`, batch size 32, up to 40 epochs, and patience 5.

The hyperparameter search uses training folds 2-4 and validation fold 1, reserving fold 5 without scoring it during the search. Global settings were chosen on one development fold and earlier test results were inspected, so the reported comparisons are exploratory rather than nested cross-validation or a fresh independent test. Model probabilities are not calibrated, and curated ESC-50 clips do not establish reliability on continuous everyday audio.

## Repository structure

- `soundview/` contains audio preparation, models, training, evaluation, report aggregation, and terminal inference.
- `tests/` checks preprocessing, predictions, fold isolation, augmentation, and small CPU training runs. These tests can be run locally and are also executed automatically by GitHub Actions.
- `notebooks/experiments/` contains one Colab notebook per main experiment and `RESULTS.md`.
- `notebooks/pilots/` contains the initial CNN trial and the partial fine-tuning benchmark.
- `inference/input/` accepts the WAV clips to classify, with generated CSV results in `inference/output/`.
- Dataset audio, feature caches, uploaded clips, and model checkpoints stay outside Git.

## Run terminal inference

For Assignment 2, SoundView provides a command-line interface that classifies WAV files from a folder. Assignment 3 will add the planned graphical interface with configurable visual alerts. First set up the Python environment and dependencies described in **Install and check locally** below.

Place one or more five-second, mono, 16-bit PCM WAV files at 44,100 Hz in `inference/input/`, then run from the repository root:

```powershell
python -m soundview.predict
```

The terminal displays each class and confidence. `inference/output/predictions.csv` stores the results and is replaced on each run. Invalid clips are reported and skipped. The process runs in CPU inference mode and does not train a model. Other paths can be supplied with `--input-dir`, `--output-dir`, and `--checkpoint`.

For a ready-to-use demonstration, download [six example clips](inference/examples/README.md) and classify them together:

```powershell
python inference/examples/download.py
python -m soundview.predict --input-dir inference/examples --output-dir inference/output/examples
```

### Model and download

The executable checkpoint, `cnn14_soundview_fold5.pt`, is the selected-parameter model for fold 5. Its individual test accuracy was 0.8800 and macro-F1 0.8781. The main result of 0.8820 is the mean of the five-fold experiment, not this single model's score. Inference uses all 50 class labels and the saved feature normalization.

The first run downloads the checkpoint from the published [model-v1 release](https://github.com/AndreuLopezz/12607559_SoundView-environmental-sound-recognition/releases/tag/model-v1) and caches it under `checkpoints/`, together with the pinned official CNN14 source. The model's identity, download URL, and SHA-256 are recorded in `soundview/model_info.json`, and the checksum is verified before use. Once downloaded, the model is stored locally and reused in subsequent runs without downloading it again. The weights are distributed as a release attachment. The direct download location is:

```text
https://github.com/AndreuLopezz/12607559_SoundView-environmental-sound-recognition/releases/download/model-v1/cnn14_soundview_fold5.pt
```

Local CPU inference and a fresh release download have been tested. To repeat the download check, use a checkpoint path that does not already contain the model:

```powershell
python -m soundview.predict --checkpoint checkpoints/release_test/cnn14_soundview_fold5.pt
```

This downloads and verifies the file before classifying the WAV clips in `inference/input/`. See [the inference instructions](inference/README.md) for the folder workflow.

## Install and check locally

This section sets up the complete project environment, including dependencies for inference, training, evaluation, tests, and formatting. It also explains how to download ESC-50 and run the local checks. To classify audio after setup, follow [Run terminal inference](#run-terminal-inference).

Use Python 3.11 and run the commands from the repository root. Choose either Conda (what I used) or Python's built-in `venv` (which is more common) to create an isolated environment.

With Conda, as used during development:

```powershell
conda create -n soundview python=3.11 -y
conda activate soundview
```

With `venv` with Python 3.11 installed. On Windows in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On Linux or macOS:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

After activating either environment, install the dependencies, download the dataset, and run the checks:

```powershell
python -m pip install -r requirements.txt
New-Item -ItemType Directory -Force ../datasets | Out-Null
git clone --depth 1 https://github.com/karolpiczak/ESC-50.git ../datasets/ESC-50
python -m soundview.data --data-dir ../datasets/ESC-50
python -m pytest -q
python -m ruff check soundview tests notebooks inference
python -m ruff format --check soundview tests notebooks inference
```

If the environment or dataset already exists, skip its creation or download. On Linux or macOS, replace the directory-creation line with `mkdir -p ../datasets`. The expected files are `../datasets/ESC-50/meta/esc50.csv` and `../datasets/ESC-50/audio/`. The dataset check should report 2,000 clips, 50 classes, and 400 clips per fold.

The local checks were verified with Python 3.11.18, NumPy 2.4.6, SciPy 1.17.1, PyTorch 2.15.0, scikit-learn 1.9.1, pytest 8.4.2, and Ruff 0.17.3. The requirements allow compatible version ranges, so results may vary across dependency versions and GPU runtimes.

## Continuous integration

[The GitHub Actions workflow](.github/workflows/tests.yml) runs on every push. It installs the application dependencies with CPU-only PyTorch on Ubuntu and Python 3.11, then runs Ruff, the formatting check, and the existing pytest suite. A failed check marks the workflow as failed, with details in the Actions log.

The tests generate temporary audio and use small models and simulated downloads. They do not require ESC-50, a GPU, or the released checkpoint. CI checks code behavior and style, while real CNN14 inference and release downloads are checked separately using the terminal instructions above.

## Reproduce the Colab experiments

The notebooks are saved without outputs, with measured results recorded in [RESULTS.md](notebooks/experiments/RESULTS.md). Training ran on a Colab T4 connected through VS Code. The recorded initial PANNs runtime used Python 3.13.16, PyTorch 2.14.1, and TorchLibrosa 0.1.0. To reproduce an experiment, use a Colab GPU runtime and run its notebook in cell order. Every notebook prepares its own environment, downloads the project and ESC-50 when needed, installs dependencies, and mounts Google Drive. Model training and evaluation functions are shared in `soundview/`.

| Notebook | Experiment | Drive folder under `SoundView/` |
|---|---|---|
| [01 CNN baseline](notebooks/experiments/01_cnn_baseline.ipynb) | Full five-fold CNN evaluation, up to 40 epochs. | `cnn_fivefold` and the existing fold 5 in `cnn_fold5_40epochs` |
| [02 Frozen PANNs](notebooks/experiments/02_panns_frozen.ipynb) | Frozen CNN14 embeddings and five trained classifier heads. | `panns_frozen_v1` |
| [03 Original full fine-tuning](notebooks/experiments/03_panns_finetuning.ipynb) | CNN14 learning rate `1e-6`, head learning rate `1e-5`, no augmentation. | `panns_full_fivefold_fp32_v1` |
| [04 Hyperparameter search](notebooks/experiments/04_panns_hyperparameters.ipynb) | Eight validation-only comparisons. | `panns_hyperparameters_v1` |
| [05 Selected parameters](notebooks/experiments/05_panns_selected_parameters.ipynb) | CNN14 learning rate `3e-6`, head learning rate `1e-5`, no augmentation. | `panns_full_fivefold_hpo_v1` |
| [06 Random Gain](notebooks/experiments/06_panns_random_gain.ipynb) | Selected parameters and training-only volume changes from -6 to +6 dB. | `panns_full_fivefold_gain_v1` |

Run notebook 02 before 03, 05, or 06 to prepare their frozen head checkpoints. Notebook 04 also requires the original fold-5 training summary from 03. It checks both the canonical fold-5 folder and the historical standalone path. The selected parameters in 05 are fixed explicitly, so rerunning the search is optional when reproducing that known configuration. Notebook 01 is independent of the PANNs experiments.

The optional [20-epoch CNN pilot](notebooks/pilots/cnn_20_epochs.ipynb) reproduces the first validation-only trial. The [partial PANNs benchmark](notebooks/pilots/panns_partial_benchmark.ipynb) measures a few training batches without saving an adapted model or scoring test clips.

Training uses the original AudioSet-pretrained CNN14 weights from [Zenodo](https://zenodo.org/records/3987831), cached in Google Drive, while terminal inference uses our ESC-50 fine-tuned model from the GitHub release. Both use the [original PANNs code](https://github.com/qiuqiangkong/audioset_tagging_cnn), fixed to commit `d2f4b8c18eab44737fcc0de1248ae21eb43f6aa4` for reproducibility.

Each full fold saves a checkpoint, `training_summary.json`, and `test_evaluation.json` under the configured Drive paths. The final cell combines five reports into `fivefold_summary.json`. Finished runs are reused only when their saved settings match. An interrupted full PANNs fold starts again from pretrained weights. Notebook 03 can reuse the original standalone fold-5 result in `panns_full_fold5/fp32_v2` when a complete canonical result does not exist. The hyperparameter notebook saves completed validation trials and `search_summary.json`, without test evaluation.

## Time spent

The table compares the Assignment 1 plan with a provisional allocation for the work completed so far. It allows four additional hours across model implementation, training and analysis, and testing and documentation, while the 10 planned web-development hours remain for Assignment 3. GPU execution time is recorded separately in experiment summaries and is not included in personal work time.

| Task | Planned hours | Provisional personal-hours estimate |
|---|---:|---:|
| Dataset preparation | 5 | 4 |
| Model implementation | 8 | 9 |
| Training and analysis | 18 | 20 |
| Web application | 10 | 0 |
| Testing and documentation | 4 | 7 |
| Total programming work | 45 | 40 |

Dataset preparation covers downloading and checking ESC-50 and preparing audio inputs. Model implementation includes the CNN, PANNs loading and fine-tuning, and terminal inference. Training and analysis includes experiment setup, inspecting results, hyperparameter comparisons, and Random Gain analysis. Testing and documentation includes pytest, Ruff, GitHub Actions, execution instructions, and the results record.

## Remaining deliverables

Assignment 2 includes the training and evaluation experiments, terminal inference, and the published model release. Assignment 3 will complete the graphical prototype proposed in Assignment 1 using Gradio, with short audio clips and configurable visual alerts. It will also include the final report and the presentation. Continuous listening may be implemented during Assignment 3 if time permits.
