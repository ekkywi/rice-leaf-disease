# rice-leaf-disease

Image classification for rice leaf diseases (10 classes) using TensorFlow/Keras.

- **Baseline:** custom CNN  
- **Transfer learning:** MobileNetV2, ResNet50 (ImageNet, frozen backbone by default)  
- Notebooks are thin runners; training logic lives in `src/` (`src/run.py`)

## Project layout

```text
rice-leaf-disease/
├── configs/baseline.yaml
├── data/
│   ├── raw/rice_leaf_diseases/   # images (not committed)
│   └── splits/                   # split manifests
├── notebooks/
│   ├── 01_train_baseline.ipynb      # custom CNN
│   ├── 02_train_mobilenet_v2.ipynb  # TL MobileNetV2
│   └── 03_train_resnet50.ipynb      # TL ResNet50
├── src/
│   ├── config.py
│   ├── paths.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── run.py                    # run_experiment(...)
├── experiments/                  # run outputs
└── web/
    ├── api/                      # FastAPI prediction service
    └── frontend/                 # Next.js UI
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

A reproducible split is stored at `data/splits/split_seed42.json` (shared by all experiments).

## Configuration

Edit `configs/baseline.yaml` for defaults. In notebooks, override per experiment and always use a unique run name:

```python
from src.config import load_config, make_run_name

# Baseline
cfg = load_config(run_name=make_run_name("baseline_custom_cnn"))

# MobileNetV2 TL (frozen backbone)
cfg = load_config(
    model_type="mobilenet_v2",
    pretrained=True,
    freeze_backbone=True,
    run_name=make_run_name("tl_mobilenet_v2"),
)

# ResNet50 TL (frozen backbone)
cfg = load_config(
    model_type="resnet50",
    pretrained=True,
    freeze_backbone=True,
    run_name=make_run_name("tl_resnet50"),
)
```

## Local usage

```bash
source .venv/bin/activate
```

One-shot experiment:

```bash
python - <<'PY'
from src.config import load_config, make_run_name
from src.paths import resolve_data_root, resolve_experiments_dir
from src.run import run_experiment

cfg = load_config(epochs=1, run_name=make_run_name("smoke"))
result = run_experiment(cfg, resolve_data_root(), resolve_experiments_dir())
print(result["run_dir"], result["metrics"]["accuracy"])
PY
```

Or open the matching notebook under `notebooks/` (Setup → Config → Run → Show).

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
```

Notebook Config copies dataset Drive → `/content/data/...` once per session (faster I/O) and keeps `EXPERIMENTS_DIR` on Drive. Use a **GPU** runtime.

## Experiment outputs

Each run writes to `experiments/<run_name>/`:

- `config.yaml`, `best_model.keras`, `last_model.keras`
- `history.csv` / `history.json`, `history_curves.png`
- `confusion_matrix.png`, `f1_per_class.png`
- `metrics.json`, `classification_report.txt`
- `timing.json` / `timing.txt`, `notes.md`, `run_meta.json`

Prefer **`best_model.keras`** for evaluation and reporting.

## Results snapshot (same split)

| Model | Test accuracy (approx.) | Example run folder |
|-------|-------------------------|--------------------|
| Custom CNN | 90.2% | `baseline_custom_cnn_20261214_080920` |
| MobileNetV2 (freeze) | 91.8% | `tl_mobilenet_v2_20261215_030259` |
| ResNet50 (freeze) | 95.9% | `tl_resnet50_20261215_042029` |

Numbers may vary slightly on re-runs; compare folders via `metrics.json`.

## Web demo

FastAPI prediction API + Next.js UI. Details: `web/README.md`.

Default model for demo: ResNet50  
`experiments/tl_resnet50_20261215_042029/best_model.keras`

```bash
# Terminal 1 — API (from repo root, venv with TensorFlow)
source .venv/bin/activate
pip install -r web/api/requirements.txt
cd web/api
cp .env.example .env   # set MODEL_PATH, CORS_ORIGINS
uvicorn app.main:app --reload --port 8000

# Terminal 2 — UI
cd web/frontend
cp .env.local.example .env.local   # NEXT_PUBLIC_API_URL=http://127.0.0.1:8000
npm install
npm run dev
```

- API docs: http://127.0.0.1:8000/docs  
- UI: http://localhost:3000  

## Notes

- Do not commit `data/raw/`, `.venv/`, large checkpoints, `.env`, or `.env.local`.
- Do not commit `web/frontend/node_modules/` or `.next/`.


