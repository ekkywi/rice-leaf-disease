# rice-leaf-disease

Image classification for rice leaf diseases (10 classes) using TensorFlow/Keras.

Baseline model: custom CNN. Optional follow-ups: MobileNetV2 / ResNet50 transfer learning.

The notebook is a thin runner. Training logic lives in `src/` (`src/run.py` orchestrates one experiment).

## Project layout

```text
rice-leaf-disease/
├── configs/baseline.yaml
├── data/
│   ├── raw/rice_leaf_diseases/   # images (not committed)
│   └── splits/                   # split manifests
├── notebooks/
│   └── 01_train_baseline.ipynb   # Setup → Config → Run → Show
├── src/
│   ├── config.py
│   ├── paths.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── run.py                    # run_experiment(...)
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

- `bacterial_leaf_blight`, `brown_spot`, `healthy`, `leaf_blast`, `leaf_scald`
- `narrow_brown_spot`, `neck_blast`, `rice_hispa`, `sheath_blight`, `tungro`

See `data/raw/rice_leaf_diseases/README.md` for local and Google Drive paths.

A reproducible split is stored at `data/splits/split_seed42.json`.

## Configuration

Edit `configs/baseline.yaml` for defaults (`model_type`, `epochs`, `batch_size`, `learning_rate`, `seed`, …).

In the notebook / scripts, prefer a **unique** `run_name` so experiments do not overwrite each other:

```python
from src.config import load_config, make_run_name

cfg = load_config(run_name=make_run_name("baseline_custom_cnn"))
# Smoke: load_config(epochs=1, run_name=make_run_name("smoke"))
# TL:    load_config(model_type="mobilenet_v2", run_name=make_run_name("tl_mobilenet_v2"))
```

## Local usage

```bash
source .venv/bin/activate
```

### One-shot experiment (recommended)

```bash
python - <<'PY'
from src.config import load_config, make_run_name
from src.paths import resolve_data_root, resolve_experiments_dir
from src.run import run_experiment

cfg = load_config(epochs=1, run_name=make_run_name("smoke"))
result = run_experiment(
    cfg,
    resolve_data_root(),
    resolve_experiments_dir(),
)
print(result["run_dir"])
print(result["timing"])
print("test accuracy:", result["metrics"]["accuracy"])
PY
```

### Notebook

Open `notebooks/01_train_baseline.ipynb` (sections: Setup → Config → Run → Show → Kesimpulan).

## Google Colab + Drive

Mirror the repo under:

```text
/content/drive/MyDrive/Projects/rice-leaf-disease/
```

Before testing the robust runner, upload at least:

- `src/run.py`, `src/train.py`, `src/evaluate.py`, `src/config.py`
- `notebooks/01_train_baseline.ipynb`

```python
from google.colab import drive
drive.mount("/content/drive")

%cd /content/drive/MyDrive/Projects/rice-leaf-disease
%pip install -r requirements.txt
```

Open the notebook:

1. **Setup** — sets `REPO_ROOT` to the Drive project (Colab cwd is `/content` by default).
2. **Config** — copies dataset Drive → `/content/data/...` once per session (faster I/O); keeps `EXPERIMENTS_DIR` on Drive; uses `make_run_name(...)`.
3. **Run** — `run_experiment(...)`.
4. **Show** — timing + plots.

Enable a **GPU** runtime for full training.

Suggested first test after upload:

```python
cfg = load_config(epochs=1, run_name=make_run_name("smoke"))
```

## Experiment outputs

Each run writes to `experiments/<run_name>/`:

- `config.yaml`
- `best_model.keras` / `last_model.keras`
- `history.csv` / `history.json`
- `history_curves.png`
- `confusion_matrix.png`
- `f1_per_class.png`
- `metrics.json` / `classification_report.txt`
- `timing.json` / `timing.txt`
- `notes.md` / `run_meta.json`

## Transfer learning runs

1. Keep the same `data/splits/split_seed42.json`.
2. `load_config(model_type="mobilenet_v2", run_name=make_run_name("tl_mobilenet_v2"))`.
3. Compare `metrics.json` and plots across run folders.

## Notes

- Do not commit `data/raw/`, `.venv/`, or large checkpoints.
- `web/` is unused for now.
