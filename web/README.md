# Web demo

Prediction service (FastAPI) + UI (Next.js) for the rice leaf disease classifier.

```text
web/
├── api/          # FastAPI — /health, /predict
└── frontend/     # Next.js — upload + results
```

## Prerequisites

- Repo `.venv` with TensorFlow (same as training)
- Node.js 20+
- Checkpoint on disk, e.g.  
  `experiments/tl_resnet50_20261215_042029/best_model.keras`

## API (`web/api`)

```bash
source ../../.venv/bin/activate   # from web/api, or activate from repo root
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env`:

```bash
MODEL_PATH=/absolute/path/to/best_model.keras
CORS_ORIGINS=http://localhost:3000,http://127.0.0.1:3000
IMAGE_SIZE=224
```

Run (cwd must be `web/api`):

```bash
uvicorn app.main:app --reload --port 8000
```

| Endpoint | Notes |
|----------|--------|
| `GET /health` | Model load status |
| `POST /predict` | Multipart field `file` → `{ class, confidence, top_k }` |
| `/docs` | Swagger UI |

Load strategy: rebuild ResNet50 via `src.model.build_resnet50` then `load_weights` (full `load_model` can segfault on this environment because of Keras `Lambda` layers).

## Frontend (`web/frontend`)

```bash
cp .env.local.example .env.local
npm install
npm run dev
```

`.env.local`:

```bash
NEXT_PUBLIC_API_URL=http://127.0.0.1:8000
```

Open http://localhost:3000

## Notes

- Do not commit `.env`, `.env.local`, `node_modules/`, or `.keras` weights.
- Keep API and UI running together for local demo.
