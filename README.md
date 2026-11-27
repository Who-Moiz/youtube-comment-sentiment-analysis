# YouTube Comment Sentiment Analysis

> **Ecosystem Role:** **Project 1 / Phase 2** — *Listen & Score Audience Reaction* in the 4-Phase Pakistani D2C Marketing Big Data Ecosystem (`Project 4 / Phase 1 Publisher` → `Project 1 / Phase 2 Sentiment` → `Project 3 / Phase 3 Audience Intelligence` → `Project 2 / Phase 4 Budget Optimizer`).

A Python CLI and FastAPI service that collects YouTube comments via **YouTube Data API v3** (or replays CSVs in dry-run mode) and classifies their sentiment as **Positive**, **Neutral**, or **Negative** using **VADER** sentiment analysis.

## Ecosystem Flow

1. **Upstream (`Project 4 / Phase 1` — `automated-product-video-youtube-publisher`):** Publishes product promo videos and provides `youtube_url` / `youtube_video_id`, `campaign`, and `product_id`.
2. **This Repo (`Project 1 / Phase 2`):** Collects top-level YouTube comments, deduplicates and samples them, scores VADER compound polarity, renders PNG charts + Markdown report, and exports `results/sentiment_summary.json` alongside `results/youtube_sentiment_results.csv`.
3. **Downstream (`Project 3 / Phase 3` — `pakistan-social-audience-intelligence`):** Ingests comment sentiment (`comment`, `compound_score`, `sentiment`) + `sentiment_summary.json` into its audience clustering and anomaly detection pipeline.

## Tools and Technologies

- **Python** — core scripting and data pipeline
- **YouTube Data API v3** — live comment retrieval
- **VADER Sentiment** — lexicon-based polarity scoring
- **Pandas & Matplotlib** — cleaning, aggregation, and charts
- **FastAPI & Uvicorn** — optional REST micro-bridge on port `8001`
- **python-dotenv & pytest** — environment config and automated dry-run testing

## Outputs (`results/`)

- `youtube_comments.csv` (`comment`)
- `youtube_sentiment_results.csv` (`comment,compound_score,sentiment`)
- `sentiment_summary.json` (additive ecosystem metadata & aggregate counts/percentages)
- `sentiment_distribution.png` & `sentiment_percentages.png`
- `sentiment_report.md`

## Setup & Run

### 1. Virtual Environment & Dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 2. Configure Environment

Copy `.env.example` to `.env`:

```text
YOUTUBE_API_KEY=your_youtube_api_key_here
SENTIMENT_DRY_RUN=false
SENTIMENT_API_PORT=8001
```

### 3. Run Standalone (Interactive CLI — Original Mode)

```powershell
python main.py
```

### 4. Run Non-Interactive / Ecosystem Mode

```powershell
# Analyze a specific video with campaign metadata
python main.py --url "https://www.youtube.com/watch?v=RE3_PGwDwhw" --campaign youtube_campaign_01 --product-id PK-SKU-001

# Offline dry-run (no YouTube API quota consumed)
python main.py --url PKLAWN00001 --campaign youtube_campaign_01 --dry-run

# Optional FastAPI bridge on http://127.0.0.1:8001
python -m uvicorn api:app --host 127.0.0.1 --port 8001
```

### 5. Run Tests

```powershell
python -m pytest -q
```

## Original Sample Run

**Video analyzed:** [Lose 150 Lbs Together, Win $250,000](https://youtu.be/RE3_PGwDwhw?si=vzwLxURj4xPMA6dJ) (1,139 unique comments: **51.98% Positive**, **32.66% Neutral**, **15.36% Negative**, average compound score `0.2489`).

![Sentiment distribution chart](results/sentiment_distribution.png)
![Sentiment percentages chart](results/sentiment_percentages.png)

## Author

Abdul Moiz
