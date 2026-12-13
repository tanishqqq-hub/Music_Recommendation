# Architecture Diagram

Musify separates offline model preparation from online recommendation serving.
The browser calls a Vercel-hosted frontend, which communicates with the
FastAPI service on Render; the service loads a versioned inference bundle from
GitHub Releases.

## Application Architecture

<!-- mermaid-checked: no \n, no em-dash/en-dash, no {} in labels, subgraphs are id["label"], arrows are -->|"label"|, all subgraphs closed by end, ids unique -->
```mermaid
flowchart TD
    subgraph Inputs["Offline data sources"]
        LastFM["Last.fm listening history"]
        Spotify["Spotify audio features"]
    end

    subgraph Preparation["Data preparation"]
        Prep["Sampling and preprocessing"]
        Interactions[("User-artist interactions")]
        Features[("Artist content features")]
    end

    subgraph Models["Recommendation models"]
        SVD["Truncated SVD"]
        Popularity["Popularity recommender"]
        Content["Content-based recommender"]
        Hybrid["Hybrid scoring"]
        Ranker["Novelty and diversity ranker"]
    end

    subgraph Artifacts["Artifact delivery"]
        Bundle["Slim inference bundle"]
        Release["GitHub Release"]
        LocalFiles[("Parquet, NPY, and metadata files")]
    end

    subgraph Serving["Online serving"]
        API["FastAPI and Uvicorn on Render"]
        Service["Recommender service"]
    end

    subgraph Web["Web experience"]
        Browser["Listener browser"]
        Frontend["React and TanStack Start on Vercel"]
    end

    LastFM -->|"clean and sample"| Prep
    Spotify -->|"engineer features"| Prep
    Prep -->|"build"| Interactions
    Prep -->|"build"| Features
    Interactions -->|"fit"| SVD
    Interactions -->|"aggregate"| Popularity
    Features -->|"fit"| Content
    SVD -->|"candidate scores"| Hybrid
    Popularity -->|"candidate scores"| Hybrid
    Content -->|"candidate scores"| Hybrid
    Hybrid -->|"rank candidates"| Ranker
    Ranker -->|"package model state"| Bundle
    Bundle -->|"publish version"| Release
    Release -->|"download at startup"| LocalFiles
    LocalFiles -->|"load and memory-map"| Service
    API -->|"dispatch request"| Service
    Browser -->|"browse"| Frontend
    Frontend -->|"JSON requests"| API
    API -->|"recommendations and health"| Frontend
```

### Technology Stack Summary

| Layer | Technology | Version | Purpose |
|---|---|---|---|
| Web client | React, TypeScript, TanStack Start and Router | React 19, TypeScript 5.8 | Interactive product UI and client-side routing |
| API | FastAPI, Uvicorn, Pydantic | Python 3.11 | Typed HTTP endpoints and model serving |
| Data preparation | pandas, NumPy, PyArrow, PyYAML | Python runtime dependencies | Clean, transform, and persist recommendation data |
| Model training | SciPy, scikit-learn | Training dependencies | Sparse truncated SVD and offline model fitting |
| Artifact storage | GitHub Releases, Parquet, NumPy NPY | Versioned bundles | Distribute compact inference state to the API |
| Hosting | Vercel, Render | Managed platforms | Serve the frontend and backend independently |

### Data Storage & External Services

There is no online relational database, cache, or message broker. Last.fm
listening history and Spotify audio features are used as offline training
inputs. Generated Parquet tables, NumPy factor arrays, and model metadata are
packaged as a release asset; the Render service downloads the bundle at startup
and loads it from its local filesystem. The browser and API communicate over
JSON and HTTPS.

### Key Architectural Decisions

- Keep training and serving separate; the production API loads compact
  inference artifacts instead of full training objects.
- Memory-map SVD factor arrays and rebuild lightweight encoders from stored
  classes to control serving memory.
- Download and optionally checksum-verify versioned artifacts at API startup,
  so model files do not need to be committed with source code.

## Component Relationships

<!-- mermaid-checked: no \n, no em-dash/en-dash, no {} in labels, subgraphs are id["label"], arrows are -->|"label"|, all subgraphs closed by end, ids unique -->
```mermaid
flowchart LR
    subgraph cPresentation["Presentation"]
        cRoutes["TanStack page routes"]
        cApiClient["Typed frontend API client"]
    end

    subgraph cHTTP["HTTP API"]
        cFastAPI["FastAPI route handlers"]
        cSchemas["Pydantic request and response schemas"]
        cCORS["CORS middleware"]
    end

    subgraph cOrchestration["Recommendation orchestration"]
        cService["RecommenderService"]
        cSVD["SVDRecommender"]
        cContent["ContentBasedRecommender"]
        cPopularity["PopularityRecommender"]
        cHybrid["HybridRecommender"]
        cRanker["RecommendationRanker"]
    end

    subgraph cArtifactFlow["Artifact bootstrap"]
        cBootstrap["Artifact download and loader"]
        cRelease["GitHub Release bundle"]
        cFiles[("Parquet and NPY files")]
    end

    cRoutes -->|"call"| cApiClient
    cApiClient -->|"HTTPS JSON"| cFastAPI
    cFastAPI -->|"validate"| cSchemas
    cFastAPI -->|"dispatch"| cService
    cCORS -.->|"cross-origin policy"| cFastAPI
    cService -->|"personalized candidates"| cSVD
    cService -->|"similarity candidates"| cContent
    cService -->|"cold-start candidates"| cPopularity
    cSVD -->|"candidate scores"| cHybrid
    cContent -->|"candidate scores"| cHybrid
    cPopularity -->|"candidate scores"| cHybrid
    cHybrid -->|"rank hybrid results"| cRanker
    cService -->|"load at startup"| cBootstrap
    cRelease -->|"download"| cBootstrap
    cBootstrap -->|"extract and verify"| cFiles
    cFiles -->|"read and memory-map"| cService
```

### Component Inventory

| Component | Layer | Type | Responsibility |
|---|---|---|---|
| Home, For You, Similar Artists, Discover, API Health | Presentation | TanStack routes | Render the product flows and collect recommendation inputs |
| Frontend API client | Presentation | TypeScript service | Send typed requests to the configured API base URL |
| FastAPI route handlers | HTTP API | REST controllers | Expose health and recommendation endpoints |
| Pydantic schemas | HTTP API | Request and response models | Validate inputs and shape JSON responses |
| CORS middleware | HTTP API | Cross-cutting middleware | Restrict browser origins using deployment configuration |
| RecommenderService | Orchestration | Application service | Load engines once and dispatch recommendation requests |
| SVDRecommender | Recommendation | Model component | Personalized and latent-space similarity candidates |
| ContentBasedRecommender | Recommendation | Model component | Audio-feature similarity and content recommendations |
| PopularityRecommender | Recommendation | Model component | Global popularity and cold-start results |
| HybridRecommender | Recommendation | Model component | Combine candidate scores from multiple recommenders |
| RecommendationRanker | Recommendation | Ranking component | Apply novelty, diversity, and duplicate controls |
| Artifact bootstrap | Artifact loading | Startup component | Download, optionally verify, and extract missing model files |
| Parquet and NPY artifacts | Data | Files | Store interactions, catalog features, and memory-mapped factors |
