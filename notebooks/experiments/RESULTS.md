# Experiment results

These are the measured results from the completed SoundView experiments. The notebooks are saved without cell outputs. This document records their results independently of whether a reader reruns the training.

The primary metric is mean macro-F1 across the five official ESC-50 test folds. The target set before training was at least 0.50. Each test fold has 400 clips, with eight examples per class. Every five-fold report contains all 2,000 unique clips. Mean fold macro-F1 averages five separately calculated scores. Pooled macro-F1 is calculated from all predictions together.

## Five-fold comparison

| Experiment | Main configuration | Test accuracy | Mean fold macro-F1 | Pooled macro-F1 |
|---|---|---:|---:|---:|
| [Small CNN baseline](01_cnn_baseline.ipynb) | CNN, up to 40 epochs | 0.5055 | 0.4825 | 0.4942 |
| [Frozen CNN14](02_panns_frozen.ipynb) | Frozen backbone, linear head | 0.8565 | 0.8536 | 0.8555 |
| [Original full fine-tuning](03_panns_finetuning.ipynb) | CNN14 LR 1e-6, head LR 1e-5 | 0.8735 | 0.8709 | 0.8727 |
| [Selected hyperparameters](05_panns_selected_parameters.ipynb) | CNN14 LR 3e-6, head LR 1e-5 | 0.8840 | 0.8820 | 0.8832 |
| [Random Gain](06_panns_random_gain.ipynb) | Selected settings, volume -6 to +6 dB | 0.8795 | 0.8771 | 0.8786 |

The best overall result is full CNN14 with the selected hyperparameters, without augmentation. Its accuracy is 0.8840, or 1,768 correct clips. The CNN baseline did not reach the 0.50 macro-F1 target, while all PANNs variants exceeded it.

## Individual test folds

| Experiment | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---:|---:|---:|---:|---:|
| [Small CNN baseline](01_cnn_baseline.ipynb) | 0.4060 | 0.5248 | 0.5162 | 0.4546 | 0.5110 |
| [Frozen CNN14](02_panns_frozen.ipynb) | 0.8334 | 0.8816 | 0.8512 | 0.8379 | 0.8638 |
| [Original full fine-tuning](03_panns_finetuning.ipynb) | 0.8593 | 0.8816 | 0.8578 | 0.8812 | 0.8747 |
| [Selected hyperparameters](05_panns_selected_parameters.ipynb) | 0.8648 | 0.8832 | 0.8794 | 0.9045 | 0.8781 |
| [Random Gain](06_panns_random_gain.ipynb) | 0.8677 | 0.8855 | 0.8761 | 0.8812 | 0.8749 |

The table above contains test macro-F1. The selected epochs were:

| Experiment | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---:|---:|---:|---:|---:|
| Small CNN baseline | 11 | 21 | 26 | 16 | 24 |
| Frozen CNN14 | 36 | 22 | 32 | 5 | 33 |
| Original full fine-tuning | 5 | 9 | 2 | 6 | 3 |
| Selected hyperparameters | 20 | 15 | 20 | 4 | 11 |
| Random Gain | 2 | 14 | 13 | 2 | 1 |

The selected-parameter run reached its 20-epoch limit on folds 1 and 3. Its mean macro-F1 improved by 0.0111 over the original full fine-tuning run, with 46 corrected errors and 25 new errors, a net gain of 21 correct clips.

## Validation-only hyperparameter search

[04_panns_hyperparameters.ipynb](04_panns_hyperparameters.ipynb) trained on folds 2-4 and selected settings using fold 1. Fold 5 was reserved and was not scored during the search. The historical baseline validation macro-F1 was 0.8806. Later stages retained the best configuration from the previous stage.

| Change | Validation macro-F1 | Best epoch | Execution time in minutes |
|---|---:|---:|---:|
| CNN14 LR 3e-7 | 0.8856 | 9 | 12.3 |
| CNN14 LR 3e-6 | 0.8923 | 11 | 14.2 |
| Head LR 3e-6 | 0.8809 | 3 | 7.1 |
| Head LR 3e-5 | 0.8834 | 12 | 15.0 |
| Weight decay 0 | 0.8894 | 11 | 14.1 |
| Weight decay 0.05 | 0.8923 | 11 | 14.0 |
| Head dropout 0 | 0.8917 | 13 | 15.8 |
| Head dropout 0.4 | 0.8897 | 9 | 12.4 |

The selected CNN14 learning rate was 3e-6. The head learning rate remained 1e-5, weight decay 0.01, and head dropout 0.2. Validation macro-F1 rose to 0.8923, a gain of 0.0117. Weight decay 0.05 tied that score, so the existing value of 0.01 was retained. Total execution time for the eight trials was about 105 minutes. This is GPU experiment time, not a record of personal project work hours.

## Initial CNN trials

The initial [20-epoch CNN pilot](../pilots/cnn_20_epochs.ipynb) used training folds 2-4 and validation fold 1. The subsequent 40-epoch trial used the same split. These rows are validation results, not five-fold test results.

| Maximum epochs | Epochs completed | Selected epoch | Validation accuracy | Validation macro-F1 | Execution time in seconds |
|---:|---:|---:|---:|---:|---:|
| 20 | 20 | 19 | 0.5025 | 0.4851 | 42.9 |
| 40 | 29 | 24 | 0.5375 | 0.5334 | 40.4 |

The selected 40-epoch CNN checkpoint achieved test accuracy 0.5350 and macro-F1 0.5110 on fold 5. Its recorded model forward-pass time was 0.99 ms per clip, excluding loading, spectrogram generation, and device transfers. The complete five-fold CNN score in the main table is lower than this single-fold score.

## Alert categories

These are pooled F1 scores, with 40 true clips per class. The alert prototype requires its own validation of confidence thresholds.

| Class | Frozen CNN14 | Original full run | Selected parameters | Random Gain |
|---|---:|---:|---:|---:|
| Siren | 0.9367 | 0.9024 | 0.8506 | 0.8810 |
| Car horn | 0.8537 | 0.8642 | 0.8608 | 0.8642 |
| Glass breaking | 0.9091 | 0.8750 | 0.8889 | 0.8861 |
| Door knock | 0.9250 | 0.9250 | 0.9383 | 0.9367 |
| Crying baby | 0.8889 | 0.9136 | 0.9000 | 0.9136 |
| Clock alarm | 0.8861 | 0.9231 | 0.9367 | 0.9367 |

Random Gain corrected 18 errors and introduced 27 new errors relative to the selected configuration, a net loss of nine correct clips. It improved siren F1 from 0.8506 to 0.8810 with recall unchanged at 0.925, reducing false siren predictions from ten to seven. Gains were mixed across classes. This single seeded experiment does not establish that volume augmentation is generally ineffective.

## Technical checks and limitations

The [partial fine-tuning benchmark](../pilots/panns_partial_benchmark.ipynb) measured training-only updates of the last CNN14 convolution block, embedding layer, and classifier on a T4. Three measured batches of size two averaged 0.053 seconds per batch, with 1.22 GiB of peak PyTorch-allocated GPU memory. Updated weights were discarded and no test score was produced.

An initial full fine-tuning attempt with float16 produced non-finite losses from the first epoch. It is excluded from the performance comparison. Full fine-tuning experiments use float32. The exact first tensor that overflowed was not recorded.

Full PANNs experiments use batch size 2, gradient accumulation 4, gradient clipping at 1.0, up to 20 epochs, patience 5, and seed 42. The small CNN uses learning rate 0.001, batch size 32, up to 40 epochs, and patience 5. Frozen heads use learning rate 0.001, batch size 64, up to 100 epochs, and patience 10. All early stopping decisions use validation macro-F1.

The reports were checked against official filenames, folds, labels, and recalculated test metrics. The hyperparameter summary contains trial scores but not per-clip validation predictions, so those validation scores could not be recalculated independently from that file. The global settings were selected on one development fold and earlier test results had been viewed. These are exploratory five-fold comparisons rather than nested model selection or a fresh independent holdout. Class probabilities are not calibrated, and short ESC-50 clips do not establish performance on continuous real-world sound.

## Source records

Results were transcribed from the saved run reports: the CNN five-fold archive, `fivefold_summary.json` for frozen PANNs, `full_fivefold_summary.json` for the original full run, `search_summary.json` for hyperparameter testing, `fivefold_summary_2.json` for the selected parameters, and `fivefold_summary_gain.json` for Random Gain. The original reports, model weights, and dataset remain outside the submission repository. The notebooks regenerate their run summaries when executed.
