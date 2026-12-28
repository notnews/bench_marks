#!/usr/bin/env python3
"""
Analyze judicial coverage in news transcripts using LLM Batch API.

Two-stage pipeline:
1. Decision Detection: Filter articles that cover actual court decisions
2. Appointment Mention Detection: Find all mentions of who appointed judges

Uses Anthropic's Message Batches API for 50% cost reduction.
Batches process within 24 hours (often much faster).

Usage:
    python analyze_judicial_coverage.py --pilot 5  # Run pilot (sync mode)
    python analyze_judicial_coverage.py --batch-submit --source cnn  # Submit batch
    python analyze_judicial_coverage.py --batch-status BATCH_ID  # Check status
    python analyze_judicial_coverage.py --batch-retrieve BATCH_ID  # Get results
"""

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import anthropic
import pandas as pd
from config import DATA_DIR, DATA_SOURCES, MAX_BATCH_SIZE, MODEL, RESULTS_DIR
from coverage_results import (
    keyed,
    merge_stages,
    ordered_articles,
    share,
    stage_one,
    stage_two,
    summarize,
    summary_sections,
    text_hash,
)
from prompts import APPOINTMENT_DETECTION_PROMPT, DECISION_DETECTION_PROMPT
from tqdm.auto import tqdm


def get_client() -> anthropic.Anthropic:
    """Get Anthropic client."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY environment variable not set")
    return anthropic.Anthropic(api_key=api_key)


def save_json(path, rows):
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(rows, f, indent=2, allow_nan=False)
    Path(f.name).replace(path)


def load_judicial_articles(source="cnn", articles_file=None):
    candidates = [DATA_DIR / f"{source}_judicial_articles.csv"]
    if source == "cnn":
        candidates.append(DATA_DIR / "judicial_articles.csv")
    for path in [Path(articles_file)] if articles_file else candidates:
        if path.exists():
            return pd.read_csv(path, keep_default_na=False)

    raise FileNotFoundError(
        f"No filtered data found for {source}. Run filter_data.py first.\n"
        f"Download raw data from: {DATA_SOURCES[source]['dataverse_url']}"
    )


def truncate_text(text: str, max_chars: int = 100000) -> str:
    """Truncate text to fit within token limits."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n[... text truncated ...]"


def parse_llm_response(content: str) -> dict:
    """A partial response can contain a complete nested object."""
    value = content.strip()
    if value.startswith("```") and value.endswith("```"):
        value = value[3:-3].removeprefix("json").strip()
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return {"error": "Invalid JSON"}
    return parsed if isinstance(parsed, dict) else {"error": "Expected a JSON object"}


def parse_message(message):
    if message.stop_reason not in ("end_turn", "stop_sequence"):
        return {"error": f"Incomplete response: {message.stop_reason}"}
    return parse_llm_response(
        "".join(b.text for b in message.content if b.type == "text")
    )


def call_llm(client: anthropic.Anthropic, prompt: str, text: str) -> dict:
    try:
        response = client.messages.create(
            model=MODEL,
            max_tokens=2000,
            messages=[
                {"role": "user", "content": prompt.format(text=truncate_text(text))}
            ],
        )
    except anthropic.APIError as exc:
        return {"error": type(exc).__name__}
    return parse_message(response)


def response_record(uid, stage, data, article, source):
    record = {"uid": uid, "text_sha256": text_hash(article)}
    if stage == 2:
        return {**record, **stage_two(data, article["text"])}
    return {
        **record,
        "source": article.get("channel.name", source),
        "date": article.get("date", ""),
        "year": article.get("year", ""),
        "program": article.get("program.name", ""),
        **stage_one(data),
        "decision_type": data.get("decision_type"),
        "case_name": data.get("case_name"),
        "decision_evidence": data.get("evidence_quotes", []),
        "decision_summary": data.get("brief_summary"),
    }


def create_batch_requests(
    df: pd.DataFrame,
    stage: int,
    decision_results: dict | None = None,
) -> list[dict]:
    """Create batch request objects for the Anthropic Batch API."""
    if stage not in (1, 2):
        raise ValueError(f"Invalid stage: {stage}")
    if stage == 2 and decision_results is None:
        raise ValueError("Stage 2 requires stage 1 results")
    requests = []
    for uid, article in ordered_articles(df).items():
        digest = text_hash(article)
        template = DECISION_DETECTION_PROMPT
        if stage == 2:
            decision = decision_results.get(uid, {})
            if decision.get("text_sha256", digest) != digest:
                raise ValueError(f"Different source texts for {uid}")
            if not stage_one(decision)["covers_court_decision"]:
                continue
            template = APPOINTMENT_DETECTION_PROMPT
        prompt = template.format(text=truncate_text(article["text"]))
        custom_id = f"stage{stage}_{uid}"

        requests.append(
            {
                "custom_id": custom_id,
                "params": {
                    "model": MODEL,
                    "max_tokens": 2000,
                    "messages": [{"role": "user", "content": prompt}],
                },
            }
        )

    return requests


def submit_batch(
    source: str = "cnn",
    stage: int = 1,
    limit: int | None = None,
    decision_results_file: str | None = None,
) -> str:
    """Submit a batch job and return the batch ID."""
    print(f"\n{'='*60}")
    print(f"BATCH SUBMISSION: {source.upper()} - Stage {stage}")
    print(f"{'='*60}\n")

    df = load_judicial_articles(source)

    if limit is not None:
        if limit <= 0:
            raise ValueError("Limit must be positive")
        df = df.head(limit)

    decision_results = None
    if stage == 2 and decision_results_file:
        with open(decision_results_file) as f:
            stage1_data = json.load(f)
            decision_results = keyed(stage1_data)
        if limit is None and decision_results.keys() - ordered_articles(df).keys():
            raise ValueError("Source CSV is missing rows from stage 1")
        print(f"Loaded {len(decision_results)} stage 1 results")

    requests = create_batch_requests(df, stage, decision_results)
    print(f"Created {len(requests)} batch requests")

    if len(requests) == 0:
        print("No requests to submit")
        return ""

    if len(requests) > MAX_BATCH_SIZE:
        raise ValueError(f"Batch exceeds the limit of {MAX_BATCH_SIZE} requests")
    articles = ordered_articles(df)
    fingerprints = {
        r["custom_id"]: text_hash(articles[r["custom_id"].split("_", 1)[1]])
        for r in requests
    }
    batch = get_client().messages.batches.create(requests=requests)
    batch_info = {
        "text_sha256": fingerprints,
        "batch_id": batch.id,
        "source": source,
        "stage": stage,
        "num_requests": len(requests),
        "created_at": str(batch.created_at),
        "processing_status": batch.processing_status,
    }

    batch_file = RESULTS_DIR / f"batch_{source}_stage{stage}_{batch.id}.json"
    save_json(batch_file, batch_info)

    print("\nBatch submitted successfully!")
    print(f"Batch ID: {batch.id}")
    print(f"Status: {batch.processing_status}")
    print(f"Batch info saved to: {batch_file}")

    return batch.id


def check_batch_status(batch_id: str) -> dict:
    """Check the status of a batch job."""
    client = get_client()
    batch = client.messages.batches.retrieve(batch_id)

    status = {
        "batch_id": batch.id,
        "processing_status": batch.processing_status,
        "created_at": str(batch.created_at),
        "ended_at": str(batch.ended_at) if batch.ended_at else None,
        "request_counts": {
            "processing": batch.request_counts.processing,
            "succeeded": batch.request_counts.succeeded,
            "errored": batch.request_counts.errored,
            "canceled": batch.request_counts.canceled,
            "expired": batch.request_counts.expired,
        },
    }

    print(f"\n{'='*60}")
    print(f"BATCH STATUS: {batch_id}")
    print(f"{'='*60}")
    print(f"Status: {status['processing_status']}")
    print(f"Created: {status['created_at']}")
    if status["ended_at"]:
        print(f"Ended: {status['ended_at']}")
    print("\nRequest counts:")
    for k, v in status["request_counts"].items():
        print(f"  {k}: {v}")

    return status


def retrieve_batch_results(
    batch_id: str,
    source: str = "cnn",
    stage: int = 1,
    articles_file: str | None = None,
) -> list:
    """Retrieve and process results from a completed batch."""
    client = get_client()

    batch = client.messages.batches.retrieve(batch_id)
    if batch.processing_status != "ended":
        print(f"Batch not complete. Status: {batch.processing_status}")
        return []

    print(f"\n{'='*60}")
    print(f"RETRIEVING BATCH RESULTS: {batch_id}")
    print(f"{'='*60}\n")

    articles = ordered_articles(load_judicial_articles(source, articles_file))
    manifest = RESULTS_DIR / f"batch_{source}_stage{stage}_{batch_id}.json"
    if not manifest.exists():
        raise ValueError(f"Missing local batch manifest: {manifest}")
    expected = json.loads(manifest.read_text())["text_sha256"]
    results = []
    seen = set()
    for result in client.messages.batches.results(batch_id):
        key = result.custom_id
        prefix, _, uid = key.partition("_")
        if prefix != f"stage{stage}" or uid not in articles or key in seen:
            raise ValueError(f"Unexpected or duplicate response ID: {key}")
        seen.add(key)
        if expected.get(key) != text_hash(articles[uid]):
            raise ValueError(f"Unexpected source text for {key}")
        if result.result.type == "succeeded":
            parsed = parse_message(result.result.message)
        else:
            parsed = {"error": f"Request failed: {result.result.type}"}
        results.append(response_record(uid, stage, parsed, articles[uid], source))

    if not seen or seen != expected.keys():
        raise ValueError("Batch is missing requested rows")
    output_file = RESULTS_DIR / f"{source}_stage{stage}_results.json"
    save_json(output_file, results)
    print(f"Retrieved {len(results)} results")
    print(f"Saved to: {output_file}")

    if stage == 1:
        summarize_stage1_results(results, source)

    return results


def merge_results(source: str = "cnn") -> list:
    """Merge stage 1 and stage 2 results into final output."""
    stage1_file = RESULTS_DIR / f"{source}_stage1_results.json"
    stage2_file = RESULTS_DIR / f"{source}_stage2_results.json"

    if not stage1_file.exists():
        raise FileNotFoundError(f"Stage 1 results not found: {stage1_file}")

    with open(stage1_file) as f:
        stage1_results = json.load(f)

    second = json.loads(stage2_file.read_text()) if stage2_file.exists() else []
    final_results = merge_stages(stage1_results, second)
    output_file = RESULTS_DIR / f"{source}_final_results.json"
    save_json(output_file, final_results)
    print(f"\n{'='*60}")
    print(f"MERGED RESULTS: {source.upper()}")
    print(f"{'='*60}")
    print(f"Total articles: {len(final_results)}")
    print(f"Saved to: {output_file}")

    summarize_results(final_results, source)

    return final_results


def summarize_stage1_results(results: list, source: str) -> None:
    flags = [stage_one(r)["covers_court_decision"] for r in results]
    positive = flags.count(True)
    complete = len(flags) - flags.count(None)
    print(f"{source.upper()} stage 1 unresolved: {flags.count(None)} of {len(flags)}")
    print(f"Decisions flagged: {positive}/{complete} ({share(positive, complete)})")


def summarize_results(results: list, source: str) -> None:
    print(f"{source.upper()} final summary")
    for title, lines in summary_sections(summarize(results)).items():
        print(title, *lines, sep="\n")


def analyze_article(client, article, source="cnn"):
    text_hash(article)
    uid = article["uid"]
    first = call_llm(client, DECISION_DETECTION_PROMPT, article["text"])
    decision = response_record(uid, 1, first, article, source)
    second = []
    if decision["covers_court_decision"]:
        response = call_llm(client, APPOINTMENT_DETECTION_PROMPT, article["text"])
        second.append(response_record(uid, 2, response, article, source))
    return merge_stages([decision], second)[0]


def run_pilot(n: int = 5, source="cnn") -> list:
    """Run pilot analysis on n articles with full output for validation."""
    print(f"\n{'='*60}")
    print(f"PILOT RUN (SYNC MODE): Analyzing {n} articles")
    print(f"{'='*60}\n")

    client = get_client()
    df = load_judicial_articles(source)

    sample = df.sample(n=min(n, len(df)), random_state=42)

    results = []
    for i, row in tqdm(sample.iterrows(), total=len(sample), desc="Analyzing"):
        article = row.to_dict()
        article["uid"] = f"row_{i}"
        result = analyze_article(client, article, source)
        results.append(result)

        print(f"\n{'─'*60}")
        print(f"Article UID: {result['uid']}")
        print(f"Date: {result['date']}")
        print(f"Covers Decision: {result['covers_court_decision']}")
        if result["covers_court_decision"]:
            print(f"Decision Type: {result['decision_type']}")
            print(f"Case: {result.get('case_name', 'N/A')}")
            print(f"Has Appointment Mentions: {result['has_appointment_mentions']}")
            if result["has_appointment_mentions"]:
                print(f"Total Mentions: {result['total_mentions']}")
                for i, mention in enumerate(result["mentions"], 1):
                    verified = "+" if mention.get("quote_verified") else "-"
                    print(
                        f"  {i}. [{verified}] {mention.get('type', 'unknown')}: "
                        f"{mention.get('quote', '')[:80]}..."
                    )
                    print(
                        f"      President: {mention.get('president', 'unknown')}, "
                        f"Judge: {mention.get('judge_name', 'N/A')}"
                    )

    output_file = RESULTS_DIR / "pilot_results.json"
    save_json(output_file, results)
    print(f"\n\nPilot results saved to {output_file}")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze judicial coverage in news transcripts (Batch API)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Workflow for batch processing:
  1. Submit stage 1 batch:
     python analyze_judicial_coverage.py --batch-submit --source cnn --stage 1

  2. Check status:
     python analyze_judicial_coverage.py --batch-status BATCH_ID

  3. Retrieve stage 1 results when complete:
     python analyze_judicial_coverage.py --batch-retrieve BATCH_ID --stage 1

  4. Submit stage 2 batch (only articles with decisions):
     python analyze_judicial_coverage.py --batch-submit --stage 2 \\
         --decision-results results/cnn_stage1_results.json

  5. Retrieve stage 2 results and merge:
     python analyze_judicial_coverage.py --batch-retrieve BATCH_ID --stage 2
     python analyze_judicial_coverage.py --merge --source cnn
        """,
    )

    parser.add_argument("--pilot", type=int, help="Run pilot on N articles (sync mode)")
    parser.add_argument(
        "--source", choices=["cnn", "fox", "msnbc", "nbc"], default="cnn"
    )
    parser.add_argument("--limit", type=int, help="Limit number of articles")

    parser.add_argument(
        "--batch-submit", action="store_true", help="Submit a batch job"
    )
    parser.add_argument(
        "--stage", type=int, choices=[1, 2], default=1, help="Pipeline stage"
    )
    parser.add_argument(
        "--decision-results", type=str, help="Stage 1 results file (for stage 2)"
    )

    parser.add_argument(
        "--batch-status", type=str, metavar="BATCH_ID", help="Check batch status"
    )
    parser.add_argument(
        "--batch-retrieve", type=str, metavar="BATCH_ID", help="Retrieve batch results"
    )
    parser.add_argument("--articles", type=str, help="Articles CSV file for enrichment")

    parser.add_argument(
        "--merge", action="store_true", help="Merge stage 1 and 2 results"
    )

    args = parser.parse_args()

    if args.pilot:
        run_pilot(args.pilot, args.source)
    elif args.batch_submit:
        submit_batch(
            source=args.source,
            stage=args.stage,
            limit=args.limit,
            decision_results_file=args.decision_results,
        )
    elif args.batch_status:
        check_batch_status(args.batch_status)
    elif args.batch_retrieve:
        retrieve_batch_results(
            batch_id=args.batch_retrieve,
            source=args.source,
            stage=args.stage,
            articles_file=args.articles,
        )
    elif args.merge:
        merge_results(args.source)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
