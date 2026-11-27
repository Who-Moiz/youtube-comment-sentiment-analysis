import argparse
import json
import os
import random
import re
from datetime import datetime
from pathlib import Path

import matplotlib
import pandas as pd
from dotenv import load_dotenv
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Use non-interactive backend so chart generation works in CLI, tests, and FastAPI workers.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

load_dotenv()

MAX_COMMENTS_TO_COLLECT = 5000
TARGET_SAMPLE_SIZE = 2000
RANDOM_SEED = 42

DEFAULT_OUTPUT_DIR = Path(
    os.getenv("SENTIMENT_OUTPUT_DIR") or (Path(__file__).resolve().parent / "results")
)
# Keep module-level OUTPUT_DIR for backwards compatibility with callers/scripts.
OUTPUT_DIR = Path("results")

DRY_RUN_SAMPLE_COMMENTS = [
    "Price please? Looks gorgeous for Eid!",
    "Is this lawn suit available in Karachi and Lahore?",
    "Fabric quality looks super breathable for summer.",
    "Price bohat zyada hai, any 11.11 discount?",
    "Delivery kitne din mein hogi Islamabad mein?",
    "Ordered last week, still waiting for courier update.",
    "Inbox me details send kar dein, want to order 2 suits.",
    "Loved the embroidery on the dupatta, total value for money!",
    "Medium size available hai ya out of stock?",
    "Stitching finish is decent, colors match the reel.",
    "Cash on delivery available hai Rawalpindi ke liye?",
    "Too expensive compared to Sapphire and Khaadi sale.",
]


def _get_api_key() -> str:
    load_dotenv()
    api_key = os.getenv("YOUTUBE_API_KEY", "").strip()
    if not api_key or api_key == "your_youtube_api_key_here":
        raise ValueError(
            "YouTube API key missing. Add YOUTUBE_API_KEY to your .env file."
        )
    return api_key


# --------------------------------------------------
# 2. Extract the YouTube video ID
# --------------------------------------------------


def extract_video_id(url: str) -> str:
    candidate = url.strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", candidate):
        return candidate

    patterns = [
        r"(?:youtube\.com/watch\?.*?v=)([A-Za-z0-9_-]{11})",
        r"(?:youtu\.be/)([A-Za-z0-9_-]{11})",
        r"(?:youtube\.com/shorts/)([A-Za-z0-9_-]{11})",
        r"(?:youtube\.com/embed/)([A-Za-z0-9_-]{11})",
    ]

    for pattern in patterns:
        match = re.search(pattern, candidate)
        if match:
            return match.group(1)

    raise ValueError("Invalid YouTube URL. Please check the video link.")


# --------------------------------------------------
# 3. Collect YouTube comments
# --------------------------------------------------


def collect_comments(
    youtube,
    video_id: str,
    max_comments: int = MAX_COMMENTS_TO_COLLECT,
) -> list[str]:
    comments = []
    page_token = None

    while len(comments) < max_comments:
        request = youtube.commentThreads().list(
            part="snippet",
            videoId=video_id,
            maxResults=100,
            pageToken=page_token,
            textFormat="plainText",
            order="relevance",
        )

        response = request.execute()

        for item in response.get("items", []):
            snippet = item["snippet"]["topLevelComment"]["snippet"]
            comment_text = snippet.get("textOriginal", "").strip()

            if comment_text:
                comments.append(comment_text)

            if len(comments) >= max_comments:
                break

        print(f"Comments collected: {len(comments)}")

        page_token = response.get("nextPageToken")
        if not page_token:
            break

    # Remove duplicate comment text while preserving order.
    return list(dict.fromkeys(comments))


# --------------------------------------------------
# 4. Sentiment analysis
# --------------------------------------------------


def classify_sentiment(text: str, analyzer: SentimentIntensityAnalyzer):
    score = analyzer.polarity_scores(text)["compound"]

    if score >= 0.05:
        label = "Positive"
    elif score <= -0.05:
        label = "Negative"
    else:
        label = "Neutral"

    return score, label


# --------------------------------------------------
# 5. Generate visualizations
# --------------------------------------------------


def generate_charts(df: pd.DataFrame, output_dir: Path = OUTPUT_DIR):
    output_dir.mkdir(parents=True, exist_ok=True)
    categories = ["Positive", "Neutral", "Negative"]

    counts = df["sentiment"].value_counts().reindex(categories, fill_value=0)

    # Bar chart
    plt.figure(figsize=(8, 5))
    counts.plot(kind="bar")
    plt.title("YouTube Comment Sentiment Distribution")
    plt.xlabel("Sentiment")
    plt.ylabel("Number of Comments")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_dir / "sentiment_distribution.png", dpi=300)
    plt.close()

    # Pie chart
    plt.figure(figsize=(7, 7))
    plt.pie(
        counts,
        labels=categories,
        autopct="%1.1f%%",
        startangle=90,
    )
    plt.title("Sentiment Percentage Distribution")
    plt.tight_layout()
    plt.savefig(output_dir / "sentiment_percentages.png", dpi=300)
    plt.close()

    return counts


# --------------------------------------------------
# 6. Create a Markdown report
# --------------------------------------------------


def generate_report(
    title: str,
    url: str,
    video_id: str,
    collected_count: int,
    df: pd.DataFrame,
    counts: pd.Series,
    output_dir: Path = OUTPUT_DIR,
) -> str:
    output_dir.mkdir(parents=True, exist_ok=True)
    total = len(df)
    percentages = counts / total * 100
    average_score = df["compound_score"].mean()

    report = f"""# YouTube Comment Sentiment Analysis Report

## 1. Video Information

- Video title: {title}
- Video URL: {url}
- Video ID: {video_id}
- Analysis date: {datetime.now().strftime("%Y-%m-%d")}

## 2. Dataset

- Unique comments collected: {collected_count}
- Comments analyzed: {total}
- Sampling: Random sampling with fixed seed {RANDOM_SEED}
- Comment type: Top-level comments

## 3. Methodology

Comments were retrieved through YouTube Data API v3.
Duplicate comment text was removed before random sampling.

VADER was used to calculate compound sentiment scores.
Scores >= 0.05 were labeled Positive, scores <= -0.05
were labeled Negative, and intermediate scores were
labeled Neutral.

## 4. Results

| Sentiment | Count | Percentage |
|---|---:|---:|
| Positive | {counts["Positive"]} | {percentages["Positive"]:.2f}% |
| Neutral | {counts["Neutral"]} | {percentages["Neutral"]:.2f}% |
| Negative | {counts["Negative"]} | {percentages["Negative"]:.2f}% |

Average compound score: {average_score:.4f}

## 5. Interpretation

The largest sentiment category was {counts.idxmax()}.
The labels estimate the emotional polarity expressed
in the comments; they do not establish the quality of
the video or the opinions of every viewer.

## 6. Limitations

VADER is primarily designed for English social-media text.
Sarcasm, slang, context, and other languages can affect
classification quality. Results represent the analyzed
sample, not necessarily all viewers.

The final sample may contain fewer than 2,000 comments
if fewer unique accessible comments are available.

## 7. Conclusion

This project demonstrates data collection, random sampling,
sentiment analysis, visualization, and automated reporting
using Python.

## 8. Output Files

- youtube_comments.csv
- youtube_sentiment_results.csv
- sentiment_distribution.png
- sentiment_percentages.png
- sentiment_report.md
- sentiment_summary.json
"""

    (output_dir / "sentiment_report.md").write_text(report, encoding="utf-8")
    return report


# --------------------------------------------------
# 7. Ecosystem-ready reusable runner
# --------------------------------------------------


def _load_offline_comments(
    input_csv: str | Path | None, default_dir: Path
) -> tuple[list[str], str]:
    if input_csv:
        csv_path = Path(input_csv)
        frame = pd.read_csv(csv_path)
        if "comment" not in frame.columns:
            raise ValueError("Input CSV must contain a 'comment' column.")
        comments = [
            str(text).strip()
            for text in frame["comment"].dropna().tolist()
            if str(text).strip()
        ]
        return list(dict.fromkeys(comments)), "csv_replay"

    existing_comments = default_dir / "youtube_comments.csv"
    if existing_comments.exists():
        frame = pd.read_csv(existing_comments)
        if "comment" in frame.columns and not frame.empty:
            comments = [
                str(text).strip()
                for text in frame["comment"].dropna().tolist()
                if str(text).strip()
            ]
            if comments:
                return list(dict.fromkeys(comments)), "dry_run_existing_csv"

    return list(DRY_RUN_SAMPLE_COMMENTS), "dry_run_fixture"


def analyze_video(
    url_or_id: str,
    *,
    campaign: str | None = None,
    product_id: str | None = None,
    video_title: str | None = None,
    max_comments: int = MAX_COMMENTS_TO_COLLECT,
    sample_size: int = TARGET_SAMPLE_SIZE,
    seed: int = RANDOM_SEED,
    output_dir: str | Path = OUTPUT_DIR,
    dry_run: bool | None = None,
    input_csv: str | Path | None = None,
) -> dict:
    """Run comment collection/loading, VADER scoring, chart generation, and sidecar JSON export."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    video_id = extract_video_id(url_or_id)
    normalized_url = (
        url_or_id.strip()
        if url_or_id.strip().startswith("http")
        else f"https://www.youtube.com/watch?v={video_id}"
    )

    if dry_run is None:
        dry_run = os.getenv("SENTIMENT_DRY_RUN", "false").lower() == "true"

    if input_csv is not None or dry_run:
        comments, mode = _load_offline_comments(input_csv, out_path)
        title = video_title or f"Dry-Run Product Video ({video_id})"
    else:
        api_key = _get_api_key()
        youtube = build("youtube", "v3", developerKey=api_key)

        video_response = youtube.videos().list(part="snippet", id=video_id).execute()
        if not video_response.get("items"):
            raise ValueError("Video not found or unavailable through the API.")

        title = video_title or video_response["items"][0]["snippet"]["title"]
        comments = collect_comments(youtube, video_id, max_comments=max_comments)
        mode = "live"

    if not comments:
        raise ValueError(
            "No accessible comments found. Check whether comments "
            "are enabled and the video is accessible."
        )

    effective_sample = min(sample_size, len(comments))
    rng = random.Random(seed)
    sampled_comments = rng.sample(comments, effective_sample)

    comments_df = pd.DataFrame({"comment": sampled_comments})
    comments_csv_path = out_path / "youtube_comments.csv"
    comments_df.to_csv(comments_csv_path, index=False, encoding="utf-8-sig")

    analyzer = SentimentIntensityAnalyzer()
    scores = [classify_sentiment(comment, analyzer) for comment in sampled_comments]

    df = pd.DataFrame(
        {
            "comment": sampled_comments,
            "compound_score": [s[0] for s in scores],
            "sentiment": [s[1] for s in scores],
        }
    )
    sentiment_csv_path = out_path / "youtube_sentiment_results.csv"
    df.to_csv(sentiment_csv_path, index=False, encoding="utf-8-sig")

    counts = generate_charts(df, output_dir=out_path)
    report = generate_report(
        title,
        normalized_url,
        video_id,
        len(comments),
        df,
        counts,
        output_dir=out_path,
    )

    total = len(df)
    avg_score = round(float(df["compound_score"].mean()), 4)
    summary = {
        "project": "Project 1 / Phase 2 — YouTube Comment Sentiment Analysis",
        "video_id": video_id,
        "video_title": title,
        "video_url": normalized_url,
        "campaign": campaign,
        "product_id": product_id,
        "analyzed_at": datetime.now().strftime("%Y-%m-%d"),
        "mode": mode,
        "unique_comments_collected": len(comments),
        "comments_analyzed": total,
        "positive_count": int(counts["Positive"]),
        "neutral_count": int(counts["Neutral"]),
        "negative_count": int(counts["Negative"]),
        "positive_pct": round(float(counts["Positive"]) / total * 100, 2),
        "neutral_pct": round(float(counts["Neutral"]) / total * 100, 2),
        "negative_pct": round(float(counts["Negative"]) / total * 100, 2),
        "avg_compound_score": avg_score,
        "comments_csv": str(comments_csv_path),
        "sentiment_csv": str(sentiment_csv_path),
        "report_md": str(out_path / "sentiment_report.md"),
    }
    (out_path / "sentiment_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    return {"summary": summary, "counts": counts, "report": report, "df": df}


def _resolve_publisher_target(publisher_json: str, index: int = 0) -> dict:
    payload = json.loads(Path(publisher_json).read_text(encoding="utf-8"))
    items = payload if isinstance(payload, list) else payload.get("videos", [payload])
    if not items:
        raise ValueError("Publisher manifest JSON contains no videos.")
    return items[index]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Project 1 / Phase 2: YouTube Comment Sentiment Analysis"
    )
    parser.add_argument("--url", help="YouTube video URL or 11-character video ID")
    parser.add_argument("--campaign", help="Optional campaign tag (e.g. youtube_campaign_01)")
    parser.add_argument("--product-id", help="Optional product SKU from Phase 1 Publisher")
    parser.add_argument("--video-title", help="Optional title override for dry-run mode")
    parser.add_argument("--from-publisher-json", help="Path to Phase 1 published video JSON")
    parser.add_argument("--publisher-index", type=int, default=0)
    parser.add_argument("--max-comments", type=int, default=MAX_COMMENTS_TO_COLLECT)
    parser.add_argument("--sample-size", type=int, default=TARGET_SAMPLE_SIZE)
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    parser.add_argument("--input-csv", help="Offline CSV with 'comment' column to score")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run without calling live YouTube Data API v3",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    url = args.url
    campaign = args.campaign
    product_id = args.product_id
    video_title = args.video_title

    if args.from_publisher_json:
        record = _resolve_publisher_target(args.from_publisher_json, args.publisher_index)
        url = url or record.get("youtube_url") or record.get("youtube_video_id")
        campaign = campaign or record.get("campaign")
        product_id = product_id or record.get("product_id")
        video_title = video_title or record.get("product_name")

    if not url:
        url = input("Paste a YouTube video URL: ").strip()

    result = analyze_video(
        url,
        campaign=campaign,
        product_id=product_id,
        video_title=video_title,
        max_comments=args.max_comments,
        sample_size=args.sample_size,
        output_dir=args.output_dir,
        dry_run=True if args.dry_run else None,
        input_csv=args.input_csv,
    )

    df = result["df"]
    counts = result["counts"]
    summary = result["summary"]

    print(f"\nVideo: {summary['video_title']} ({summary['mode']})")
    print("\n--- Sentiment Results ---")
    print(counts)
    print("\nSentiment percentages:")
    print((counts / len(df) * 100).round(2))
    print(f"\nComments analyzed: {len(df)}")
    print(f"\nResults saved in: {Path(args.output_dir).resolve()}")
    print("\n--- Report ---")
    print(result["report"])


if __name__ == "__main__":
    try:
        main()
    except HttpError as error:
        print("\nYouTube API request failed.")
        print("Check your API key, quota, video URL, and comment access.")
        print(error)
    except (ValueError, RuntimeError, OSError) as error:
        print(f"\nError: {error}")
