#!/usr/bin/env python3
"""Generate HTML report for judicial appointment analysis."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from html import escape
from urllib.parse import urlsplit

from analyze_judicial_coverage import load_judicial_articles
from config import RESULTS_DIR, verify_quote
from coverage_results import (
    merge_stages,
    ordered_articles,
    share,
    summarize,
    summary_sections,
    text_hash,
)

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Judicial Appointments in CNN Coverage</title>
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, sans-serif;
            line-height: 1.6;
            color: #333;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background: #f5f5f5;
        }}
        h1 {{ color: #1a1a2e; margin-bottom: 10px; }}
        h2 {{ color: #16213e; margin: 30px 0 15px;
            border-bottom: 2px solid #e94560; padding-bottom: 5px; }}
        h3 {{ color: #0f3460; margin: 20px 0 10px; }}
        .subtitle {{ color: #666; margin-bottom: 30px; }}

        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(min(100%, 310px), 1fr));
            gap: 20px;
            margin: 20px 0;
        }}
        .stats-grid section {{ background:white; padding:0 20px 20px; }}
        .stats-grid li {{ margin-left:1em; }}
        .quote-text {{ overflow-wrap:anywhere; }}
        .quotes-section {{
            background: white;
            padding: 20px;
            border-radius: 10px;
            margin: 20px 0;
        }}
        .quote-card {{
            border-left: 4px solid #e94560;
            padding: 15px 20px;
            margin: 15px 0;
            background: #fafafa;
            border-radius: 0 8px 8px 0;
        }}
        .quote-card.explicit, .quote-card.president {{ border-left-color: #28a745; }}
        .quote-card.implicit, .quote-card.ideological {{ border-left-color: #ffc107; }}
        .quote-card.party {{ border-left-color: #17a2b8; }}

        .quote-text {{
            font-style: italic;
            font-size: 1.1em;
            color: #333;
            margin-bottom: 10px;
        }}
        .quote-meta {{
            display: flex;
            gap: 10px;
            flex-wrap: wrap;
        }}
        .badge {{
            padding: 3px 10px;
            border-radius: 15px;
            font-size: 0.8em;
            font-weight: 500;
        }}
        .badge-explicit, .badge-president {{ background: #d4edda; color: #155724; }}
        .badge-implicit, .badge-ideological {{ background: #fff3cd; color: #856404; }}
        .badge-party {{ background: #d1ecf1; color: #0c5460; }}
        .quote-meta .badge:nth-child(2) {{ background: #e2e3e5; color: #383d41; }}
        .badge-verified {{ background: #cce5ff; color: #004085; }}
        .badge-unverified {{ background: #f8d7da; color: #721c24; }}

        .cases-list {{
            background: white;
            padding: 20px;
            border-radius: 10px;
        }}
        .case-item {{
            display: flex;
            justify-content: space-between;
            padding: 8px 0;
            border-bottom: 1px solid #eee;
        }}
        .case-name {{ font-weight: 500; }}
        .case-count {{ color: #e94560; font-weight: bold; }}

        .stats-grid .methodology {{ margin:0; padding:0 20px 20px; color:#444; }}
        .methodology p {{ margin-bottom:8px; }}
        .methodology {{
            background: #f0f0f0;
            padding: 20px;
            border-radius: 10px;
            margin-top: 30px;
            font-size: 0.9em;
            color: #666;
        }}
        .methodology h3 {{ color: #333; }}
    </style>
</head>
<body>
    <h1>Judicial Appointments in CNN Coverage</h1>
    <p class="subtitle">Model labels for CNN transcripts selected by judge titles</p>
    <div class="stats-grid">
{statistics}
    <section class="methodology">
        <h3>Reading the counts</h3>
        <p>Stage 1 screens for rulings by the Supreme Court or a federal circuit court.
        The range assigns every unresolved decision label first to no and then to yes.
        Classification mistakes could move the true share outside this range.</p>
        <p>Stage 2 applies only to flagged transcripts with a usable second response.
        The broad count includes indirect references like “conservative majority.”
        {note} A president assigned by the model need not appear in the quotation.</p>
        <p>Counts include repeated extracts. A verified badge indicates a match in
        the transcript after ignoring case and whitespace. It cannot establish who
        appointed a judge or whether the quote concerns the ruling.</p>
    </section>
    </div>
    <h2>Transcripts by case label (top ten)</h2>
    <div class="cases-list">
{case_items}
    </div>
    <h2>Extracted quotations ({quote_count})</h2>
    <div class="quotes-section">
{quote_cards}
    </div>
</body>
</html>
"""


def load_data(articles_file=None):
    first = json.loads((RESULTS_DIR / "cnn_stage1_results.json").read_text())
    second_file = RESULTS_DIR / "cnn_stage2_results.json"
    second = json.loads(second_file.read_text()) if second_file.exists() else []
    articles = ordered_articles(load_judicial_articles("cnn", articles_file))
    # The archived batch predates the per-request input hashes. Check the
    # original ordered texts before attaching any transcript metadata.
    if first and "text_sha256" not in first[0]:
        ordered = "".join(text_hash(row) for row in articles.values())
        digest = sha256(ordered.encode()).hexdigest()
        if digest != "5c75bbef943c11e098e5bc49176fa80880e0a4e5d646df858b205c3ddb34234a":
            raise ValueError("Archived results require the original ordered CNN CSV")
    return first, second, articles


def collect_all_quotes(stage2: list, articles: dict) -> list[dict]:
    """Collect all quotes with verification for audit."""
    all_quotes = []
    for r in stage2:
        uid = r.get("uid")
        article = articles[uid]
        if "text_sha256" in r and r["text_sha256"] != text_hash(article):
            raise ValueError(f"Different source texts for {uid}")
        text = str(article.get("text", ""))

        year = article.get("year")
        month = article.get("month")
        day = article.get("date")
        if year and month and day:
            date_str = (
                f"{int(float(year))}-{int(float(month)):02d}-{int(float(day)):02d}"
            )
        else:
            date_str = ""

        for m in r.get("mentions", []):
            quote = m.get("quote", "")
            if quote:
                all_quotes.append(
                    {
                        "uid": uid,
                        "url": article.get("url", ""),
                        "date": date_str,
                        "program": article.get("program.name", ""),
                        "quote": quote,
                        "type": m.get("type", "unknown"),
                        "president": m.get("president", "unknown"),
                        "judge": m.get("judge_name"),
                        "context": m.get("context", ""),
                        "verified": verify_quote(quote, text),
                    }
                )
    return all_quotes


def generate_reports(stage1, stage2, articles):
    rows = merge_stages(stage1, stage2)
    cases = Counter(
        str(r["case_name"])
        for r in rows
        if r["covers_court_decision"] and r.get("case_name")
    )
    all_quotes = collect_all_quotes(rows, articles)
    summary = summarize(rows)
    sections = summary_sections(summary)
    matched = sum(q["verified"] for q in all_quotes)
    total = len(all_quotes)
    sections["Extracted references"].append(
        f"Text matches: {matched:,}/{total:,} ({share(matched, total)})"
    )
    note = (
        "The historical implicit label also included some named nominations."
        if summary["direct"] == "explicit"
        else "The ideological label is separate from president and party labels."
    )
    stats = []
    text_lines = ["CNN judicial coverage", ""]
    for title, lines in sections.items():
        text_lines.extend([title, *lines, ""])
        items = "".join(f"<li>{escape(line)}</li>" for line in lines)
        stats.append(f"        <section><h3>{title}</h3><ul>{items}</ul></section>")

    quote_cards = ""
    for quote in all_quotes:
        q = {
            k: escape(str(v)) if v and isinstance(v, str) else v
            for k, v in quote.items()
        }
        verified_badge = "badge-verified" if q["verified"] else "badge-unverified"
        verified_text = "Verified" if q["verified"] else "Unverified"
        judge_badge = (
            f'<span class="badge" style="background:#e0e0e0">Judge: {q["judge"]}</span>'
            if q["judge"]
            else ""
        )
        date_badge = (
            f'<span class="badge" style="background:#f0f0f0">{q["date"]}</span>'
            if q["date"]
            else ""
        )
        program_badge = (
            f'<span class="badge" style="background:#e8f4f8">{q["program"]}</span>'
            if q["program"]
            else ""
        )
        url_link = (
            f'<a href="{q["url"]}" target="_blank" '
            'style="font-size:0.8em;color:#0066cc;">Transcript</a>'
            if q["url"] and urlsplit(q["url"]).scheme in {"http", "https"}
            else ""
        )

        quote_cards += f"""        <div class="quote-card {q["type"]}">
            <div class="quote-text">"{q["quote"]}"</div>
            <div class="quote-meta">
                <span class="badge badge-{q["type"]}">{q["type"].capitalize()}</span>
                <span class="badge badge-president">{q["president"]}</span>
                <span class="badge {verified_badge}">{verified_text}</span>
                {judge_badge}
                {date_badge}
                {program_badge}
                {url_link}
            </div>
        </div>
"""

    case_items = ""
    for case, count in cases.most_common(10):
        case = escape(case)
        case_items += f"""        <div class="case-item">
            <span class="case-name">{case}</span>
            <span class="case-count">{count}</span>
        </div>
"""

    page = HTML_TEMPLATE.format(
        statistics="\n".join(stats),
        quote_cards=quote_cards,
        quote_count=len(all_quotes),
        case_items=case_items,
        note=note,
    )
    text_lines.extend(
        [
            "Only transcripts selected by judge titles are included.",
            "The range concerns missing labels, assuming completed labels are correct.",
            "The broad count includes indirect references. " + note,
            "A president assigned by the model need not be named in the quotation.",
            "Counts include repeats. Text matches ignore case and whitespace.",
            "A match cannot establish relevance or appointment accuracy.",
        ]
    )
    return (
        "\n".join(line.rstrip() for line in page.splitlines()) + "\n",
        "\n".join(text_lines) + "\n",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--articles", help="Original filtered CNN CSV in request order")
    args = parser.parse_args()
    page, summary = generate_reports(*load_data(args.articles))
    (RESULTS_DIR / "cnn_report.html").write_text(page)
    (RESULTS_DIR / "cnn_analysis_report.txt").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
