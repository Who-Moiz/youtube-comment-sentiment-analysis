import json
from pathlib import Path

from fastapi.testclient import TestClient

import api as sentiment_api
from main import analyze_video, extract_video_id


def test_extract_video_id_variants():
    assert extract_video_id("https://www.youtube.com/watch?v=RE3_PGwDwhw") == "RE3_PGwDwhw"
    assert extract_video_id("https://youtu.be/RE3_PGwDwhw?si=abc") == "RE3_PGwDwhw"
    assert extract_video_id("https://youtube.com/shorts/RE3_PGwDwhw") == "RE3_PGwDwhw"
    assert extract_video_id("RE3_PGwDwhw") == "RE3_PGwDwhw"


def test_analyze_video_dry_run_exports_contract(tmp_path: Path):
    result = analyze_video(
        "https://www.youtube.com/watch?v=PKLAWN00001",
        campaign="youtube_campaign_01",
        product_id="PK-SKU-001",
        output_dir=tmp_path,
        dry_run=True,
    )
    summary = result["summary"]
    assert summary["video_id"] == "PKLAWN00001"
    assert summary["campaign"] == "youtube_campaign_01"
    assert summary["product_id"] == "PK-SKU-001"
    assert (tmp_path / "youtube_comments.csv").exists()
    assert (tmp_path / "youtube_sentiment_results.csv").exists()
    assert (tmp_path / "sentiment_distribution.png").exists()
    assert (tmp_path / "sentiment_percentages.png").exists()
    assert (tmp_path / "sentiment_report.md").exists()
    saved_summary = json.loads((tmp_path / "sentiment_summary.json").read_text(encoding="utf-8"))
    assert saved_summary["comments_analyzed"] == len(result["df"])


def test_fastapi_bridge_dry_run(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(sentiment_api, "DEFAULT_OUTPUT_DIR", tmp_path)
    client = TestClient(sentiment_api.app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["project"] == "Project 1 / Phase 2"

    resp = client.post(
        "/api/analyze-video",
        json={
            "url_or_id": "PKLAWN00002",
            "campaign": "youtube_campaign_02",
            "product_id": "PK-SKU-002",
            "dry_run": True,
        },
    )
    assert resp.status_code == 200
    assert resp.json()["summary"]["video_id"] == "PKLAWN00002"

    latest = client.get("/api/results/latest")
    assert latest.status_code == 200
    assert latest.json()["campaign"] == "youtube_campaign_02"

    comments = client.get("/api/results/comments?limit=5")
    assert comments.status_code == 200
    assert len(comments.json()["comments"]) == 5
