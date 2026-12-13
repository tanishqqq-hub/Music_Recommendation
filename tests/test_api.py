# tests/test_api.py
"""End-to-end API tests against the tiny synthetic artifact set."""


def test_health_ok(api_client):
    resp = api_client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "hybrid" in body["models_loaded"]
    assert body["total_artists"] == 12


def test_health_503_when_models_missing(api_client):
    import src.api.main as api_main

    api_main.service = None
    resp = api_client.get("/health")
    assert resp.status_code == 503


def test_recommend_user_all_modes(api_client):
    user_id = "user_00"
    for mode in ("hybrid", "svd", "content", "popularity"):
        resp = api_client.post(
            "/recommend/user",
            json={"user_id": user_id, "k": 5, "mode": mode},
        )
        assert resp.status_code == 200, f"mode={mode} -> {resp.text}"
        body = resp.json()
        assert body["model_used"]
        assert 1 <= len(body["recommendations"]) <= 5
        assert all(r["score"] is not None for r in body["recommendations"])


def test_recommend_user_unknown_mode_rejected(api_client):
    resp = api_client.post(
        "/recommend/user",
        json={"user_id": "user_00", "k": 5, "mode": "deep-learning"},
    )
    assert resp.status_code == 422


def test_recommend_user_unknown_user_404(api_client):
    resp = api_client.post(
        "/recommend/user",
        json={"user_id": "no_such_user", "k": 5, "mode": "svd"},
    )
    assert resp.status_code == 404


def test_cold_start(api_client):
    resp = api_client.post("/recommend/cold-start", json={"k": 5})
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_used"] == "popularity_cold_start"
    assert len(body["recommendations"]) == 5


def test_similar_artists_post_and_get(api_client):
    resp = api_client.post(
        "/recommend/similar", json={"artist_name": "artist_0", "k": 4}
    )
    assert resp.status_code == 200
    assert len(resp.json()["recommendations"]) == 4

    resp = api_client.get("/artists/artist_0/similar?k=3")
    assert resp.status_code == 200
    assert len(resp.json()["recommendations"]) == 3


def test_similar_artists_unknown_404(api_client):
    resp = api_client.get("/artists/definitely_missing/similar?k=3")
    assert resp.status_code == 404
