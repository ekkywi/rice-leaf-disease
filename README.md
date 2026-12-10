# rice-leaf-disease

Image classification for rice leaf diseases (10 classes) using TensorFlow/Keras.

Baseline model: custom CNN. Optional follow-ups: MobileNetV2 / ResNet50 transfer learning.

## Project layout

```text
rice-leaf-disease/
├── configs/baseline.yaml
├── data/
│   ├── raw/rice_leaf_diseases/   # images (not committed)
│   └── splits/                   # split manifests
├── notebooks/
├── src/
├── experiments/                  # run outputs
└── web/                          # reserved
```

## Requirements

- Python 3.10–3.14
- TensorFlow ≥ 2.22

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

## Dataset

Place images here:

```text
data/raw/rice_leaf_diseases/<class_name>/
```

Class folder names (must match `configs/baseline.yaml`):

- `bacterial_leaf_blight`
- `brown_spot`
- `healthy`
- `leaf_blast`
- `leaf_scald`
- `narrow_brown_spot`
- `neck_blast`
- `rice_hispa`
- `sheath_blight`
- `tungro`

See `data/raw/rice_leaf_diseases/README.md` for local and Google Drive paths.

A reproducible split is stored at `data/splits/split_seed42.json`.

## Configuration

Edit `configs/baseline.yaml`:

| Key | Purpose |
|-----|---------|
| `model_type` | `custom_cnn` \| `mobilenet_v2` \| `resnet50` |
| `run_name` | Output folder under `experiments/` |
| `epochs`, `batch_size`, `learning_rate`, `seed` | Training settings |

## Local usage

```bash
source .venv/bin/activate
```

Verify data + split:

```bash
python - <<'PY'
from src.config import load_config
from src.paths import resolve_data_root
from src.dataset import prepare_splits, split_summary

cfg = load_config()
splits, path = prepare_splits(cfg, resolve_data_root())
print(path)
print(split_summary(splits, cfg.class_names))
PY
```

Train (example: 1 epoch smoke run):

```bash
python - <<'PY'
from src.config import load_config
from src.paths import resolve_data_root, resolve_experiments_dir
from src.dataset import prepare_splits, make_datasets
from src.model import build_model
from src.train import train_model

cfg = load_config(epochs=1, run_name="smoke_train_1ep")
data_root = resolve_data_root()
splits, _ = prepare_splits(cfg, data_root)
ds = make_datasets(cfg, data_root, splits)
model = build_model(cfg)
_, _, run_dir = train_model(
    model, ds["train"], ds["val"], cfg,
    experiments_dir=resolve_experiments_dir(),
)
print(run_dir)
PY
```

Evaluate a saved run:

```bash
python - <<'PY'
from pathlib import Path
from tensorflow import keras
from src.config import load_config
from src.paths import resolve_data_root, resolve_experiments_dir
from src.dataset import prepare_splits, make_datasets
from src.evaluate import plot_history, load_history_json, evaluate_model

cfg = load_config()
run_dir = resolve_experiments_dir() / cfg.run_name
plot_history(load_history_json(run_dir / "history.json"), run_dir)
model = keras.models.load_model(run_dir / "best_model.keras")
splits, _ = prepare_splits(cfg, resolve_data_root())
ds = make_datasets(cfg, resolve_data_root(), splits)
evaluate_model(model, ds["test"], cfg, run_dir)
PY
```

Or use `notebooks/01_train_baseline.ipynb` when available.

## Google Colab + Drive

Mirror the repo under:

```text
/content/drive/MyDrive/Projects/rice-leaf-disease/
```

```python
from google.colab import drive
drive.mount("/content/drive")

%cd /content/drive/MyDrive/Projects/rice-leaf-disease
%pip install -r requirements.txt

DATA_ROOT = "/content/drive/MyDrive/Projects/rice-leaf-disease/data/raw/rice_leaf_diseases"
EXPERIMENTS_DIR = "/content/drive/MyDrive/Projects/rice-leaf-disease/experiments"
```

Enable a GPU runtime for full training. Leave path overrides as `None` only if `src/paths.py` auto-detect finds the Drive folders.

## Experiment outputs

Each run writes to `experiments/<run_name>/`:

- `config.yaml`
- `best_model.keras`
- `history.csv` / `history.json`
- `history_curves.png`
- `metrics.json`
- `confusion_matrix.png`
- `notes.md`

## Transfer learning runs

1. Keep the same `data/splits/split_seed42.json`.
2. Set `model_type` to `mobilenet_v2` or `resnet50`.
3. Use a new `run_name` (e.g. `tl_mobilenet_v2`).
4. Compare `metrics.json` across runs.

## Notes

- Do not commit `data/raw/`, `.venv/`, or large checkpoints.
- `web/` is unused for now.
