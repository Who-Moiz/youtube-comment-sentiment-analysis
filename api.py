"""Optional FastAPI bridge for Project 1 / Phase 2 (port 8001)."""

import json
import os
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from main import DEFAULT_OUTPUT_DIR, analyze_video

app = FastAPI(
    title="YouTube Comment Sentiment Analysis API",
    description="Project 1 / Phase 2 — Listen & Score Audience Reaction",
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalyzeVideoRequest(BaseModel):
    url_or_id: str = Field(..., description="YouTube URL or 11-char video ID")
    campaign: Optional[str] = Field(default=None, description="Campaign key from Phase 1")
    product_id: Optional[str] = Field(default=None, description="Product SKU from Phase 1")
    video_title: Optional[str] = None
    max_comments: int = Field(default=5000, ge=1, le=20000)
    sample_size: int = Field(default=2000, ge=1, le=5000)
    dry_run: bool = Field(default=False, description="Skip live YouTube API when true")


def _build_fallback_summary(output_dir: Path) -> dict:
    results_csv = output_dir / "youtube_sentiment_results.csv"
    if not results_csv.exists():
        raise HTTPException(
            status_code=404,
            detail="No sentiment results found yet. Run /api/analyze-video or main.py first.",
        )
    df = pd.read_csv(results_csv)
    counts = (
        df["sentiment"]
        .value_counts()
        .reindex(["Positive", "Neutral", "Negative"], fill_value=0)
    )
    total = max(len(df), 1)
    return {
        "project": "Project 1 / Phase 2 — YouTube Comment Sentiment Analysis",
        "video_id": "RE3_PGwDwhw",
        "video_title": "Existing Local Run",
        "video_url": "https://www.youtube.com/watch?v=RE3_PGwDwhw",
        "campaign": None,
        "product_id": None,
        "analyzed_at": "2026-10-24",
        "mode": "existing_csv",
        "unique_comments_collected": int(len(df)),
        "comments_analyzed": int(len(df)),
        "positive_count": int(counts["Positive"]),
        "neutral_count": int(counts["Neutral"]),
        "negative_count": int(counts["Negative"]),
        "positive_pct": round(float(counts["Positive"]) / total * 100, 2),
        "neutral_pct": round(float(counts["Neutral"]) / total * 100, 2),
        "negative_pct": round(float(counts["Negative"]) / total * 100, 2),
        "avg_compound_score": round(float(df["compound_score"].mean()), 4),
        "comments_csv": str(output_dir / "youtube_comments.csv"),
        "sentiment_csv": str(results_csv),
        "report_md": str(output_dir / "sentiment_report.md"),
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "project": "Project 1 / Phase 2",
        "service": "youtube-comment-sentiment-analysis",
        "dry_run_env": os.getenv("SENTIMENT_DRY_RUN", "false").lower() == "true",
    }


@app.post("/api/analyze-video")
def run_analysis(payload: AnalyzeVideoRequest):
    try:
        result = analyze_video(
            payload.url_or_id,
            campaign=payload.campaign,
            product_id=payload.product_id,
            video_title=payload.video_title,
            max_comments=payload.max_comments,
            sample_size=payload.sample_size,
            output_dir=DEFAULT_OUTPUT_DIR,
            dry_run=payload.dry_run,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Analysis failed: {exc}") from exc

    records = result["df"].head(50).to_dict(orient="records")
    return {"summary": result["summary"], "sample_comments": records}


@app.get("/api/results/latest")
def get_latest_summary():
    summary_file = DEFAULT_OUTPUT_DIR / "sentiment_summary.json"
    if summary_file.exists():
        return json.loads(summary_file.read_text(encoding="utf-8"))
    return _build_fallback_summary(DEFAULT_OUTPUT_DIR)


@app.get("/api/results/comments")
def get_latest_comments(limit: int = Query(default=2000, ge=1, le=5000)):
    results_csv = DEFAULT_OUTPUT_DIR / "youtube_sentiment_results.csv"
    if not results_csv.exists():
        raise HTTPException(status_code=404, detail="youtube_sentiment_results.csv not found.")
    df = pd.read_csv(results_csv).head(limit)
    summary = get_latest_summary()
    return {
        "video_id": summary.get("video_id"),
        "campaign": summary.get("campaign"),
        "product_id": summary.get("product_id"),
        "count": len(df),
        "comments": df.to_dict(orient="records"),
    }


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("SENTIMENT_API_PORT", "8001"))
    uvicorn.run("api:app", host="127.0.0.1", port=port, reload=False)
