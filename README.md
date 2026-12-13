<h1 align="center">Musify</h1>

<p align="center">
  <strong>Discover music you'll actually love.</strong><br />
  A full-stack music discovery product powered by personalized recommendations,
  artist similarity, and cold-start ranking.
</p>

<p align="center">
  <a href="https://music-recommendation-mauve.vercel.app"><strong>Open the live app</strong></a>
  · <a href="https://musify-api-xsu3.onrender.com/health">API health</a>
  · <a href="https://musify-api-xsu3.onrender.com/docs">API docs</a>
  · <a href="https://github.com/tanishqqq-hub/Music_Recommendation/releases/tag/artifacts-v1.0.0">Inference artifacts</a>
</p>

<p align="center">
  <a href="https://github.com/tanishqqq-hub/Music_Recommendation/actions/workflows/ci.yml">
    <img src="https://github.com/tanishqqq-hub/Music_Recommendation/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI status" />
  </a>
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python 3.11" />
  <img src="https://img.shields.io/badge/TypeScript-React-3178C6?logo=typescript&logoColor=white" alt="TypeScript and React" />
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License" />
</p>

Musify is an end-to-end recommendation system and deployed web application. It
turns Last.fm listening history and Spotify audio features into personalized
artist recommendations, similar-artist discovery, and useful picks for new
listeners. The project includes the data and model pipeline, an optimized
inference service, a typed REST API, and a responsive React frontend.

## Live deployments

| Service | Deployment |
|---|---|
| Web application | [music-recommendation-mauve.vercel.app](https://music-recommendation-mauve.vercel.app) |
| Backend API | [musify-api-xsu3.onrender.com](https://musify-api-xsu3.onrender.com) |
| API health and loaded models | [Open `/health`](https://musify-api-xsu3.onrender.com/health) |
| Interactive API reference | [Open Swagger UI](https://musify-api-xsu3.onrender.com/docs) |
| Versioned inference bundle | [GitHub Release: artifacts-v1.0.0](https://github.com/tanishqqq-hub/Music_Recommendation/releases/tag/artifacts-v1.0.0) |

The health endpoint currently reports **5 loaded models**, **145,778 artists**,
and **74,999 users**.

## Product capabilities

- **Personalized recommendations** for a known user, with selectable hybrid,
  SVD, content-based, or popularity modes.
- **Similar-artist discovery** using latent-factor similarity, with an
  audio-feature fallback.
- **Cold-start recommendations** for listeners without history.
- **Diversity-aware ranking** with novelty scoring, MMR re-ranking, and
  near-duplicate suppression.
- **Live service health** showing model readiness and catalog statistics.

## System architecture

```mermaid
flowchart LR
  subgraph Offline["Offline data and training"]
    L[Last.fm listening history] --> P[Preprocessing and sampling]
    S[Spotify audio features] --> F[Content feature engineering]
    P --> I[User-artist interaction matrix]
    I --> V[Truncated SVD]
    I --> POP[Popularity model]
    F --> CB[Content-based model]
    V --> H[Hybrid scorer and ranker]
    POP --> H
    CB --> H
    H --> B[Versioned inference bundle]
  end

  B --> R[Render FastAPI service]
  R <-->|JSON API| W[Vercel web application]
```

### Recommendation flow

1. **Popularity** provides a global baseline and cold-start fallback.
2. **Truncated SVD** learns user and artist factors from implicit listening
   interactions.
3. **Content-based retrieval** uses available audio features for artist
   similarity and user profiles.
4. **Hybrid scoring** combines popularity, SVD, and content candidates.
5. **Re-ranking** applies novelty, diversity, and duplicate suppression before
   results are returned.

## Deployment-aware model serving

The earlier full-model pickle artifacts exceeded **1 GB** on disk; the hybrid
model pickle alone was approximately **1.18 GB**. The deployed API uses a slim
inference bundle of approximately **145 MB** instead of loading those full
training objects.

The serving path memory-maps the SVD factor arrays, rebuilds lightweight
encoders from stored class arrays, and keeps training-only dependencies out of
the serving import path. This brings the backend's steady-state memory target
to approximately **450 MB RSS**—under **500 MB** and within Render's **512 MB**
free-instance budget.

## Data and scale

| Measure | Value |
|---|---:|
| Raw Last.fm user-artist interactions | 17.5 million |
| Sampled training interactions | 3.66 million |
| Users in the deployed catalog | 74,999 |
| Artists in the deployed catalog | 145,778 |
| Artists matched to audio features | 7,505 |

The training pipeline prepares interaction and popularity tables, engineers
content features, fits the recommenders, evaluates ranking quality, and
packages the compact inference artifacts. Offline evaluation supports
Precision@K, Recall@K, MAP@K, NDCG@K, MRR, catalog coverage, intra-list
diversity, and novelty.

## API

All recommendation endpoints accept and return validated JSON payloads.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Service and model readiness |
| `POST` | `/recommend/user` | Personalized recommendations for a known user |
| `POST` | `/recommend/similar` | Similar artists for an artist name |
| `POST` | `/recommend/cold-start` | Popular artists for a new listener |
| `GET` | `/artists/{artist_name}/similar?k=10` | Browser-friendly similar-artist lookup |

Example request:

```bash
curl -X POST "https://musify-api-xsu3.onrender.com/recommend/user" \
  -H "Content-Type: application/json" \
  -d '{"user_id":"<known-user-id>","k":10,"mode":"hybrid"}'
```

`k` supports values from 1 to 50. The `mode` field accepts `hybrid`, `svd`,
`content`, or `popularity`. Browse the deployed [Swagger UI](https://musify-api-xsu3.onrender.com/docs)
for request and response schemas.

## Technology

| Layer | Stack |
|---|---|
| Frontend | React, TypeScript, TanStack Start/Router, TanStack Query, Tailwind CSS |
| API | Python 3.11, FastAPI, Uvicorn, Pydantic |
| Data and features | pandas, NumPy, PyArrow, PyYAML |
| Recommendation models | Truncated SVD, popularity, content-based, hybrid ranking |
| Hosting | Vercel (frontend), Render (API), GitHub Releases (model artifacts) |
| Quality | pytest, Ruff, ESLint, GitHub Actions |

## Run locally

### Prerequisites

- Python 3.11
- Node.js 22+
- Inference artifacts, or raw training data if you plan to retrain

### Install

From the repository root in PowerShell:

```powershell
git clone https://github.com/tanishqqq-hub/Music_Recommendation.git
cd Music_Recommendation

py -3.11 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

The API needs the files in `data/processed/`. If they are not present, set
`ARTIFACTS_URL` to the **direct `.tar.gz` asset URL** from the
[inference-artifacts release](https://github.com/tanishqqq-hub/Music_Recommendation/releases/tag/artifacts-v1.0.0).
Optionally set `ARTIFACTS_SHA256` to the checksum published with the release.
The API downloads and verifies the bundle at startup.

### Start the backend

```powershell
.\venv\Scripts\python.exe -m uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

### Start the frontend

In a second terminal:

```powershell
cd frontend
npm ci
npm run dev
```

The frontend defaults to `http://localhost:8000` for the API. Open the Vite
development URL printed in the terminal.

### Train and package models

Training requires the raw datasets at the paths configured in
`configs/config.yaml`.

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements-train.txt
.\venv\Scripts\python.exe scripts\train_pipeline.py
```

Use `--no-eval` to skip offline evaluation. The pipeline writes processed
artifacts and a versioned slim bundle under `artifacts/`.

## Deployments and configuration

The production frontend is hosted on Vercel and the FastAPI service on Render.
The Render blueprint is defined in [`render.yaml`](render.yaml).

| Platform | Configuration |
|---|---|
| Vercel | Deploy the `frontend/` directory; set `VITE_API_URL=https://musify-api-xsu3.onrender.com` |
| Render | Deploy from the repository blueprint; set `ARTIFACTS_URL`, optional `ARTIFACTS_SHA256`, and `ALLOWED_ORIGINS=https://music-recommendation-mauve.vercel.app` |
| GitHub Releases | Publish the versioned `.tar.gz` bundle and its checksum for API startup downloads |

## Quality checks

```powershell
.\venv\Scripts\python.exe -m ruff check .
.\venv\Scripts\python.exe -m pytest

cd frontend
npm run lint
npm run build
```

GitHub Actions runs backend lint and tests, plus frontend lint and production
build, on pushes to `main` and pull requests.

## Repository layout

```text
.
├── configs/                  # Training and artifact configuration
├── data/                     # Raw and processed datasets (not committed)
├── frontend/                 # TanStack Start application
├── scripts/train_pipeline.py # Data, training, evaluation, and packaging pipeline
├── src/
│   ├── api/                  # FastAPI app, schemas, inference service
│   ├── data/                 # Loading, preprocessing, feature engineering
│   ├── evaluation/            # Ranking and catalog metrics
│   └── recommenders/         # SVD, content, popularity, hybrid, ranker
├── tests/                    # API, recommender, and artifact tests
├── artifacts/                # Generated release bundles (not committed)
└── render.yaml               # Render service blueprint
```

## License

[MIT](LICENSE)
