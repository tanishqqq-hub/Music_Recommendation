# Musify

Musify is a production-style end-to-end music recommendation system: offline feature engineering, matrix factorization, content-based retrieval, a FastAPI serving layer, and a TanStack Start frontend.

It combines Last.fm 360K listening behavior with Spotify audio features to generate personalized, cold-start, and similar-artist recommendations through an interactive web interface.

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Repository Structure](#repository-structure)
- [Setup](#setup)
- [Run the API](#run-the-api)
- [API Endpoints](#api-endpoints)
- [Recommendation Pipeline](#recommendation-pipeline)
- [Evaluation](#evaluation)
- [Testing](#testing)
- [Data and Artifacts](#data-and-artifacts)
- [Deployment](#deployment)

## Overview

This project is an end-to-end recommendation system rather than a notebook-only prototype. The pipeline is built around precomputed artifacts and a startup routine that loads models once at application launch, which keeps inference fast and predictable.

The system addresses the main recommender-system problems expected in real projects:

- personalized recommendations for known users
- cold-start fallback for new users
- item-to-item similarity for discovery experiences
- candidate ranking with novelty and diversity controls
- offline evaluation with standard ranking metrics

## Key Features

- Hybrid recommendation engine blending popularity, SVD, and content-based signals
- Novelty + diversity (MMR) + dedup re-ranking layer on top of the hybrid scorer
- FastAPI service with typed request/response schemas and config-driven startup
- Slim inference artifacts (~145 MB) downloaded at boot — no model pickles in git
- Memory-conscious serving design: mmap'd factor files, no sklearn/scipy in the
  serving import chain, steady-state RSS ≈ 450 MB (fits a 512 MB free host)
- TanStack Start frontend integrated with the FastAPI backend
- Offline evaluation pipeline with ranking and catalog metrics
- CI (lint + tests + frontend build), `render.yaml`, and Vercel-ready frontend

## Architecture

```mermaid
flowchart LR
    A[Last.fm interactions] --> B[Interaction matrix]
    C[Spotify audio features] --> D[Content feature table]
    B --> E[Popularity model]
    B --> F[SVD matrix factorization]
    D --> G[Content-based similarity]
    E --> H[Hybrid scorer]
    F --> H
    G --> H
    H --> I[Re-ranking layer\nnovelty + diversity + dedup]
    I --> J[FastAPI API]
    J --> K[TanStack Start Frontend]
```

The production flow is intentionally layered:

1. Popularity handles global ranking and cold-start fallback.
2. SVD captures latent user and artist preferences.
3. Content-based similarity covers artists with audio features.
4. The hybrid scorer merges candidate pools with weighted scoring.
5. The ranker improves the final list with novelty and diversity controls.

## Tech Stack

| Area | Tools |
|---|---|
| Backend API | FastAPI, Uvicorn, Pydantic |
| Frontend | TanStack Start, React, TypeScript, Tailwind CSS |
| Data | pandas, NumPy, PyArrow |
| Modeling | SciPy, scikit-learn (training only) |
| Config | PyYAML |
| Evaluation | leave-one-out split, custom ranking metrics |
| Quality | ruff, pytest, GitHub Actions |

## Repository Structure

```text
Music_recommendation/
├── .github/workflows/ci.yml   # lint + test + frontend build
├── configs/config.yaml        # paths, model weights, sampling config
├── data/                      # raw/interim/processed (gitignored, .gitkeep'd)
├── frontend/                  # TanStack Start app (Vercel preset)
├── notebooks/                 # exploratory analysis (outputs stripped)
├── scripts/train_pipeline.py  # full retrain + slim bundle packaging
├── src/
│   ├── api/                   # FastAPI app, schemas, artifact bootstrap
│   ├── data/                  # loaders, preprocessor, features, sampler
│   ├── evaluation/            # leave-one-out eval + ranking metrics
│   └── recommenders/          # popularity, content, SVD, hybrid, ranker
├── tests/                     # pytest suite (synthetic mini-artifacts)
├── render.yaml                # Render blueprint (free tier, 512 MB)
├── requirements.txt           # runtime (API host)
├── requirements-train.txt     # + training/notebook deps
├── requirements-dev.txt       # + pytest, httpx, ruff
└── pyproject.toml             # ruff + pytest configuration
```

## Setup

```bash
# API (from repo root; use Python 3.11 for every command)
py -3.11 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\venv\Scripts\python.exe -m pip install -r requirements-train.txt

# Frontend
cd frontend && npm install && cd ..
```

The repository pins local development to Python 3.11 in `.python-version`.
In VS Code, the workspace defaults to the `venv` environment and activates it
in new terminals. Use its Python executable explicitly in commands rather than
the system `python` or `uvicorn`, which may resolve to an incompatible version.

## Run the API

The API needs the slim inference artifacts in `data/processed/`. Either:

- download them automatically by setting `ARTIFACTS_URL` (see [Deployment](#deployment)), or
- generate them locally: `python scripts/train_pipeline.py` (writes them to
  `data/processed/` and packages `artifacts/musify-artifacts-<v>.tar.gz`).

Start the service from the repository root:

```bash
.\venv\Scripts\python.exe -m uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

In VS Code, run **Terminal → Run Task → Run backend (Python 3.11)** to start
the same command with the project's pinned environment.

Interactive docs:

- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

The frontend connects to the FastAPI backend at http://localhost:8000
(`cd frontend && npm run dev`).

## API Endpoints

The FastAPI app is implemented in [src/api/main.py](src/api/main.py).

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Service status and model load state |
| POST | `/recommend/user` | Recommend artists for a known user |
| POST | `/recommend/similar` | Find artists similar to an input artist |
| POST | `/recommend/cold-start` | Popular artists for new users |
| GET | `/artists/{artist_name}/similar?k=10` | Browser-friendly similar-artist lookup |

### Request Contracts

- `user_id` is required for user recommendations.
- `artist_name` is required for artist similarity.
- `k` is constrained to the range 1 to 50.
- `mode` supports `hybrid`, `svd`, `content`, and `popularity`.

### Example Request

```powershell
Invoke-RestMethod -Method Post `
  -Uri "http://localhost:8000/recommend/user" `
  -ContentType "application/json" `
  -Body '{"user_id":"some_user","k":10,"mode":"hybrid"}'
```

## Recommendation Pipeline

The core serving logic lives in [src/api/recommender.py](src/api/recommender.py)
and is backed by the modules under [src/recommenders](src/recommenders).

1. **Popularity baseline** — global artist popularity; universal fallback and
   cold-start strategy.
2. **SVD matrix factorization** — latent user/artist embeddings for
   personalized recommendations of users seen in training.
3. **Content-based retrieval** — Spotify audio-feature similarity; user
   profiles built from listening history.
4. **Hybrid scoring** — merges the three candidate pools with config-driven
   weights (min-max normalized per engine).
5. **Final re-ranking** — novelty scoring, MMR diversity, and near-duplicate
   suppression before the final list.

## Evaluation

[src/evaluation/evaluator.py](src/evaluation/evaluator.py) supports
leave-one-out testing and standard ranking metrics:

- Precision@K, Recall@K, MAP@K, NDCG@K, MRR
- Catalog coverage, intra-list diversity, novelty

Run it as part of the training pipeline:

```bash
.\venv\Scripts\python.exe scripts\train_pipeline.py --eval-users 500
```

## Testing

```bash
.\venv\Scripts\python.exe -m ruff check .
.\venv\Scripts\python.exe -m pytest
```

Tests build tiny synthetic artifacts on the fly — no dataset needed.
CI runs lint + tests + the frontend build on every push
(`.github/workflows/ci.yml`).

## Data and Artifacts

The service loads precomputed artifacts from `data/processed/` using
`configs/config.yaml`. Artifacts are gitignored; the API downloads a slim
tarball via `ARTIFACTS_URL` when they are missing, verifies `ARTIFACTS_SHA256`
(optional), and extracts it at startup.

Slim bundle contents (~145 MB):

| File | Purpose |
|---|---|
| `svd_meta.pkl` | format version, `n_factors`, encoder class arrays |
| `user_factors.npy` | float32, memory-mapped (file-backed, reclaimable) |
| `artist_factors.npy` | float32, memory-mapped |
| `artist_popularity.parquet` | popularity table |
| `content_features.parquet` | audio-feature table |
| `interactions.parquet` | dictionary-encoded listening history |

No sklearn objects are pickled — encoders are rebuilt from plain class
arrays at load time, which also keeps sklearn/scipy out of the serving
import chain.

Dataset summary:

- Last.fm 360K: 17.5M user-artist interactions, 360K users
- Spotify Tracks: 114K tracks with audio features
- Configured sample size: 75K users (145K artists after filtering)

### Regenerating artifacts

```bash
.\venv\Scripts\python.exe -m pip install -r requirements-train.txt
.\venv\Scripts\python.exe scripts\train_pipeline.py            # train + package bundle
.\venv\Scripts\python.exe scripts\train_pipeline.py --no-eval  # skip evaluation stage
```

This writes `artifacts/musify-artifacts-v<version>.tar.gz` plus
`artifacts/SHA256SUMS.txt` — upload both to a GitHub Release to make them
downloadable by the deployed API.

## Deployment

Three pieces: **artifacts** (GitHub Release), **API** (Render free tier),
**frontend** (Vercel).

### 1. Publish artifacts (GitHub Release)

```bash
python scripts/train_pipeline.py
gh release create artifacts-v1.0.0 \
  artifacts/musify-artifacts-v1.0.0.tar.gz \
  artifacts/SHA256SUMS.txt \
  --title "Inference artifacts v1.0.0"
```

Note the sha256 from `SHA256SUMS.txt` for the next step.

### 2. API on Render

`render.yaml` defines the service (free tier, 512 MB — the service holds a
steady ≈450 MB RSS). Create the service from the repo root, then set:

| Env var | Value |
|---|---|
| `ARTIFACTS_URL` | release asset URL from step 1 |
| `ARTIFACTS_SHA256` | sha256 from `SHA256SUMS.txt` |
| `ALLOWED_ORIGINS` | your Vercel frontend origin(s), comma-separated |

Or with the Render CLI:

```bash
render blueprint apply
```

### 3. Frontend on Vercel

```bash
cd frontend
npm ci
npm run build        # Nitro preset is pinned to "vercel" in vite.config.ts
```

Import the `frontend/` directory in Vercel (framework: Vite) and set
`VITE_API_URL=https://<your-render-service>.onrender.com`.
Add the Vercel domain to `ALLOWED_ORIGINS` on Render.

## License

MIT — see [LICENSE](LICENSE).
