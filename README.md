# SoundView

SoundView recognizes environmental sounds from short audio clips. This Applied Deep Learning project compares a small CNN trained from scratch with AudioSet-pretrained PANNs CNN14. The [Assignment 1 proposal](<Assignment 1.md>) explains the motivation and planned visual alert prototype.

## Assignment 2 results

The primary metric is **mean macro-F1 over the five official ESC-50 test folds**. The target set before training was **at least 0.50**. The best configuration achieved **0.8820**, exceeding the target. The CNN baseline reached 0.4825.

| Experiment | Test accuracy | Mean fold macro-F1 | Pooled macro-F1 |
|---|---:|---:|---:|
| Small CNN from scratch | 0.5055 | 0.4825 | 0.4942 |
| Frozen CNN14 and trained ESC-50 head | 0.8565 | 0.8536 | 0.8555 |
| Full CNN14 fine-tuning | 0.8735 | 0.8709 | 0.8727 |
| Full CNN14 with selected hyperparameters | **0.8840** | **0.8820** | **0.8832** |
| Selected hyperparameters with Random Gain | 0.8795 | 0.8771 | 0.8786 |

The detailed scores, selected epochs, validation trials, and alert-class results are in [RESULTS.md](notebooks/experiments/RESULTS.md). All five-fold reports contain 2,000 unique official clips. Accuracy is the proportion classified correctly. Mean fold macro-F1 averages the five separate fold scores, while pooled macro-F1 is calculated from all 2,000 predictions together.

Eight validation-only trials compared the CNN14 and head learning rates, weight decay, and classifier dropout. The selected configuration raised development validation macro-F1 from 0.8806 to 0.8923. Its five-fold evaluation improved mean macro-F1 from 0.8709 to 0.8820.

Random Gain changed training clip volume uniformly between -6 and +6 dB. It reduced overall accuracy by nine correct clips, although siren F1 improved from 0.8506 to 0.8810. The configuration without augmentation remains the best overall result. Siren F1 is still lower than the frozen model's 0.9367, so the highest overall score does not imply the best performance for every alert category.

## Evaluation and model settings

ESC-50 contains 2,000 five-second recordings, 50 balanced classes, and five predefined folds. Each experiment trains on three folds, validates on the next fold after its held-out test fold, and scores the selected checkpoint on that test fold. PANNs feature normalization is fitted only to training clips. Augmentation applies only to training audio.

The selected CNN14 configuration uses backbone learning rate `3e-6`, head learning rate `1e-5`, AdamW weight decay `0.01`, head dropout `0.2`, batch size 2, gradient accumulation 4, gradient clipping at 1.0, and seed 42. Training runs for at most 20 epochs with patience 5, selecting the highest validation macro-F1. Full fine-tuning uses float32 after the initial float16 run produced non-finite losses. The small CNN uses learning rate `0.001`, batch size 32, up to 40 epochs, and patience 5.

The hyperparameter search uses training folds 2-4 and validation fold 1, reserving fold 5 without scoring it during the search. Global settings were chosen on one development fold and earlier test results were inspected, so the reported comparisons are exploratory rather than nested cross-validation or a fresh independent test. Model probabilities are not calibrated, and curated ESC-50 clips do not establish reliability on continuous everyday audio.

## Repository structure

- `soundview/` contains audio preparation, models, training, evaluation, and report aggregation.
- `tests/` checks preprocessing, predictions, fold isolation, augmentation, and small CPU training runs.
- `notebooks/experiments/` contains one Colab notebook per main experiment and `RESULTS.md`.
- `notebooks/pilots/` contains the initial CNN trial and the partial fine-tuning benchmark.
- Dataset audio, feature caches, and model checkpoints stay outside Git.

## Install and check locally

Use Python 3.11. From the repository root in PowerShell:

```powershell
conda create -n soundview python=3.11 -y
conda activate soundview
python -m pip install -r requirements.txt
New-Item -ItemType Directory -Force ../datasets | Out-Null
git clone --depth 1 https://github.com/karolpiczak/ESC-50.git ../datasets/ESC-50
python -m soundview.data --data-dir ../datasets/ESC-50
python -m pytest -q
python -m ruff check soundview tests notebooks
python -m ruff format --check soundview tests notebooks
```

If the environment or dataset already exists, skip its creation or download. On Linux or macOS, replace `New-Item` with `mkdir -p ../datasets`. The expected files are `../datasets/ESC-50/meta/esc50.csv` and `../datasets/ESC-50/audio/`. The dataset check should report 2,000 clips, 50 classes, and 400 clips per fold.

The local checks were verified with Python 3.11.18, NumPy 2.4.6, SciPy 1.17.1, PyTorch 2.15.0, scikit-learn 1.9.1, pytest 8.4.2, and Ruff 0.17.3. Substantial training runs used a Colab T4. The recorded initial PANNs runtime used Python 3.13.16, PyTorch 2.14.1, and TorchLibrosa 0.1.0. The requirements allow compatible version ranges, so results may vary across dependency versions and GPU runtimes.

## Reproduce the Colab experiments

The notebooks are intentionally saved without outputs. [RESULTS.md](notebooks/experiments/RESULTS.md) records the measured results from the completed runs. Use a Colab GPU runtime and run a chosen notebook in cell order. VS Code can connect to that runtime. Every notebook prepares its own environment, downloads the project and ESC-50 when needed, installs dependencies, and mounts Google Drive. Model training and evaluation functions are shared in `soundview/`.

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

PANNs uses 32 kHz input, while the CNN uses ESC-50's original 44.1 kHz recordings. The AudioSet CNN14 source is pinned to commit `d2f4b8c18eab44737fcc0de1248ae21eb43f6aa4`, and its checkpoint is downloaded from Zenodo into Drive.

Each full fold saves a checkpoint, `training_summary.json`, and `test_evaluation.json`. The final cell combines five reports into `fivefold_summary.json`. Finished runs are reused only when their saved settings match. An interrupted full PANNs fold starts again from pretrained weights. Notebook 03 can reuse the original standalone fold-5 result in `panns_full_fold5/fp32_v2` when a complete canonical result does not exist. The hyperparameter notebook saves completed validation trials and `search_summary.json`, without test evaluation.

Keep all weights, feature caches, and audio outside Git. The result document records previous measurements, while executing a notebook regenerates its summaries under the configured Drive paths. Compatible dependency versions and GPU runtimes may produce slightly different values.

## Time spent

The planned hours below come from Assignment 1. Personal time estimates still need to be supplied before submission. GPU execution time is recorded separately in experiment summaries and is not a substitute for time spent implementing, inspecting, and documenting the project.

| Task | Planned hours | Actual personal hours |
|---|---:|---:|
| Dataset preparation | 5 | Pending estimate |
| Model implementation | 8 | Pending estimate |
| Training and analysis | 18 | Pending estimate |
| Web application | 10 | Pending estimate |
| Testing and documentation | 4 | Pending estimate |
| Total programming work | 45 | Pending estimate |

## Remaining deliverables

The evaluated training pipeline and experiments form the current Assignment 2 implementation. The Gradio visual alert prototype proposed in Assignment 1 is not yet implemented. A runnable demo, calibrated or validated alert thresholds, the final report of at most five pages, and the four-minute presentation remain work for Assignment 3.
