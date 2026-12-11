# Example audio clips

These six five-second WAV clips provide a small demonstration of folder-based inference. They are from ESC-50's official test fold 5 and were selected from clips classified correctly in the recorded fold-5 experiment. They are illustrative examples, not a new accuracy evaluation.

From the repository root:

```powershell
python inference/examples/download.py
python -m soundview.predict --input-dir inference/examples --output-dir inference/output/examples
```

The first command downloads only these six clips, without cloning the full dataset. The second processes every WAV in this folder and writes `inference/output/examples/predictions.csv`. Repeat runs reuse clips with matching SHA-256 values. To try one clip with the default inference command, copy it into `inference/input/`.

## Expected labels

| File | ESC-50 label | Observed prediction | Confidence |
|---|---|---|---:|
| `5-117118-A-42.wav` | `siren` | `siren` | 99.1% |
| `5-181766-A-10.wav` | `rain` | `rain` | 100.0% |
| `5-203128-A-0.wav` | `dog` | `dog` | 99.7% |
| `5-210612-A-37.wav` | `clock_alarm` | `clock_alarm` | 97.9% |
| `5-218980-A-30.wav` | `door_wood_knock` | `door_wood_knock` | 98.0% |
| `5-221528-A-39.wav` | `glass_breaking` | `glass_breaking` | 100.0% |

All six selected clips were classified correctly in a local CPU run with the released fold-5 CNN14 checkpoint from epoch 11. Confidence is an uncalibrated model estimate. These selected examples do not represent the full test-set accuracy.
