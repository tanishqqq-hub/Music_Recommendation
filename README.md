# Musify

> A full-stack music discovery app that combines collaborative filtering,
> audio-feature similarity, popularity, and diversity-aware ranking.

[Open the app](https://music-recommendation-mauve.vercel.app) · [API health](https://musify-api-xsu3.onrender.com/health) · [API reference](https://musify-api-xsu3.onrender.com/docs) · [Inference artifacts](https://github.com/tanishqqq-hub/Music_Recommendation/releases/tag/artifacts-v1.0.0)

[![CI](https://github.com/tanishqqq-hub/Music_Recommendation/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/tanishqqq-hub/Music_Recommendation/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688?logo=fastapi&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

## Overview

Musify turns listening interactions and Spotify audio features into useful artist
recommendations. It supports personalized results for known users,
similar-artist search, and popularity-based discovery for listeners without
history. A React application provides the experience; a FastAPI service loads
the compact inference bundle and serves typed JSON endpoints.

## Contents

- [Product tour](#product-tour)
- [Features](#features)
- [Architecture](#architecture)
- [Recommendation strategy](#recommendation-strategy)
- [Data and model footprint](#data-and-model-footprint)
- [API](#api)
- [Run locally](#run-locally)
- [Deployment](#deployment)
- [Repository structure](#repository-structure)
- [Quality checks](#quality-checks)

## Product tour

The screenshots below follow the application navigation in order.

| Step | Screen | What it shows |
|---:|---|---|
| 1 | Home | Entry points to each recommendation experience and a trending preview. |
| 2 | For You | Personalized results for a known user with hybrid, SVD, content, and popularity modes. |
| 3 | Similar Artists | Latent-space artist search with an audio-feature fallback. |
| 4 | Discover | Popularity-ranked results for cold-start listeners. |
| 5 | API Health | Live service status, model readiness, and catalog counts. |

### 1. Home

![Home page with recommendation entry points and trending artists](docs/images/product-01-home.png)

### 2. For You

![Personalized hybrid artist recommendations](docs/images/product-02-for-you.png)

### 3. Similar Artists

![Similar artist search results](docs/images/product-03-similar-artists.png)

### 4. Discover

![Cold-start popularity recommendations](docs/images/product-04-discover.png)

### 5. API Health

![API health screen with service and model status](docs/images/product-05-api-health.png)

## Features

- **Personalized recommendations:** choose hybrid, SVD, content-based, or
  popularity ranking for a known user.
- **Similar-artist discovery:** compare artists in SVD latent space; use audio
  features when no latent representation is available.
- **Cold-start discovery:** return globally popular artists for new listeners.
- **Diversity-aware delivery:** re-rank hybrid candidates using novelty,
  diversity, and near-duplicate suppression.
- **Operational visibility:** expose API status, loaded models, artist count,
  and user count in the UI and `/health` endpoint.

## Architecture

```mermaid
flowchart LR
  subgraph Offline[Offline training]
    LFM[Last.fm listening data] --> Prep[Clean, aggregate, and sample]
    Spotify[Spotify audio features] --> Features[Build content features]
    Prep --> Interactions[(Interaction data)]
    Features --> Content[(Content features)]
    Interactions --> SVD[Truncated SVD]
    Interactions --> Popularity[Popularity model]
    Content --> ContentModel[Content model]
    SVD --> Hybrid[Hybrid candidate scoring]
    Popularity --> Hybrid
    ContentModel --> Hybrid
    Hybrid --> Ranker[Novelty and diversity ranker]
    Ranker --> Bundle[Versioned inference bundle]
  end

  subgraph Delivery[Model delivery]
    Bundle --> Release[GitHub Release asset]
  end

  subgraph Serving[Online serving]
    Release --> API[FastAPI on Render]
    API --> Service[Recommender service]
    Service --> Models[(Memory-mapped factors and parquet data)]
  end

  subgraph Experience[Web experience]
    Browser[Listener browser] --> Web[React app on Vercel]
    Web -->|JSON requests| API
    API -->|Ranked artists and health| Web
  end
```

### Request lifecycle

1. The browser requests personalized, similar-artist, cold-start, or health data.
2. FastAPI validates the payload and dispatches it to one shared
   `RecommenderService` instance.
3. The service selects the requested recommendation path, then applies the
   diversity ranker for hybrid recommendations.
4. The API returns validated JSON, which the frontend renders as ranked artist cards.

### Artifact-aware serving

Training produces a slim inference bundle rather than shipping full training
objects. At startup, the API downloads the bundle when local artifacts are
missing, optionally verifies its SHA-256 checksum, loads compact metadata, and
memory-maps SVD factor arrays. This keeps the deployed service suitable for
Render's 512 MB free-tier memory limit.

## Recommendation strategy

| Component | Role |
|---|---|
| Popularity | Global baseline and cold-start fallback. |
| Truncated SVD | Learns user and artist factors from implicit listening interactions. |
| Content-based model | Uses Spotify audio features for artist similarity and user profiles. |
| Hybrid scorer | Combines SVD, content, and popularity candidate scores. |
| Ranker | Promotes novelty and diversity while suppressing near-duplicate results. |

The hybrid weights are configured in `configs/config.yaml` (currently 0.6 SVD,
0.3 content, and 0.1 popularity).

## Data and model footprint

| Measure | Value |
|---|---:|
| Raw Last.fm interactions | 17.5 million |
| Sampled training interactions | 3.66 million |
| Sampled users | 74,999 |
| Artists in the served catalog | 145,778 |
| Artists with matched audio features | 7,505 |
| SVD latent factors | 100 |

The training pipeline performs preprocessing, feature engineering, model
training, optional leave-one-out evaluation, and inference-bundle packaging.
Evaluation supports Precision@K, Recall@K, MAP@K, NDCG@K, MRR, catalog
coverage, intra-list diversity, and novelty.

## API

All endpoints return validated JSON. `k` must be from 1 to 50.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Service readiness, loaded models, and catalog counts. |
| `POST` | `/recommend/user` | Personalized recommendations for a known user. |
| `POST` | `/recommend/similar` | Similar artists for an artist name. |
| `POST` | `/recommend/cold-start` | Popular artists for a new listener. |
| `GET` | `/artists/{artist_name}/similar?k=10` | Browser-friendly similar-artist lookup. |

Example:

```bash
curl -X POST "https://musify-api-xsu3.onrender.com/recommend/user" \
  -H "Content-Type: application/json" \
  -d '{"user_id":"1","k":10,"mode":"hybrid"}'
```

`mode` accepts `hybrid`, `svd`, `content`, or `popularity`. See the deployed
[Swagger UI](https://musify-api-xsu3.onrender.com/docs) for full schemas.

## Run locally

### Prerequisites

- Python 3.10 or later (3.11 is used in deployment)
- Node.js 22 or later
- Inference artifacts, or the raw datasets if you plan to retrain models

### 1. Install the API

```powershell
git clone https://github.com/tanishqqq-hub/Music_Recommendation.git
cd Music_Recommendation

py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

### 2. Provide inference artifacts

The API reads its inference files from `data/processed/`. You can either train
them locally or set `ARTIFACTS_URL` to the direct `.tar.gz` asset from the
[inference-artifacts release](https://github.com/tanishqqq-hub/Music_Recommendation/releases/tag/artifacts-v1.0.0).
Set `ARTIFACTS_SHA256` as well to verify the download during startup.

### 3. Start the API

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

### 4. Start the frontend

In a second terminal:

```powershell
cd frontend
npm ci
npm run dev
```

The frontend uses `http://localhost:8000` by default. Override it with
`VITE_API_URL` when connecting to another API instance.

### Train and package models

Place raw datasets at the paths in `configs/config.yaml`, then run:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-train.txt
.\.venv\Scripts\python.exe scripts\train_pipeline.py
```

Use `--no-eval` to skip evaluation. The pipeline creates processed inference
files and a versioned bundle under `artifacts/`.

## Deployment

| Service | Platform | Configuration |
|---|---|---|
| Frontend | Vercel | Deploy `frontend/`; set `VITE_API_URL` to the API URL. |
| API | Render | Deploy from `render.yaml`; set `ARTIFACTS_URL`, optional `ARTIFACTS_SHA256`, and `ALLOWED_ORIGINS`. |
| Model bundle | GitHub Releases | Publish the `.tar.gz` inference bundle and checksum. |

## Repository structure

```text
.
|- configs/                  # Training, model, and artifact configuration
|- data/                     # Raw and processed datasets (not committed)
|- docs/images/              # README product screenshots
|- frontend/                 # React, TanStack Router, and Tailwind application
|- scripts/train_pipeline.py # End-to-end preparation, training, evaluation, packaging
|- src/
|  |- api/                   # FastAPI routes, schemas, and inference service
|  |- data/                  # Loading, preprocessing, sampling, features
|  |- evaluation/            # Offline ranking and catalog metrics
|  `- recommenders/          # SVD, content, popularity, hybrid, and ranker
|- tests/                    # API, recommender, and artifact tests
|- artifacts/                # Generated release bundles (not committed)
|- render.yaml               # Render service blueprint
`- pyproject.toml            # Python project metadata and tool configuration
```

## Quality checks

```powershell
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m pytest

cd frontend
npm run lint
npm run build
```

GitHub Actions runs backend linting and tests, plus frontend linting and a
production build, for pushes to `main` and pull requests.

## License

Distributed under the [MIT License](LICENSE).
