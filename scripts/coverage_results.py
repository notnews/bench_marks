"""Common validation and denominators for saved batches, pilots and reports."""

from collections import Counter
from hashlib import sha256

from config import verify_quote


def ordered_articles(frame):
    # The native CNN "uid" is reused across dates. Request IDs are positions
    # in this particular filtered CSV, independent of the pandas index.
    return {f"row_{i}": item for i, item in enumerate(frame.to_dict("records"))}


def text_hash(article):
    text = article.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Every transcript needs nonempty text")
    return sha256(text.encode("utf-8")).hexdigest()


def keyed(records):
    index = {}
    for record in records:
        uid = record.get("uid")
        if not uid or uid in index:
            raise ValueError(f"Missing or duplicate response ID: {uid}")
        index[uid] = record
    return index


def stage_one(data):
    decision = data.get("covers_court_decision")
    error = data.get("stage1_error") or data.get("error")
    if error or not isinstance(decision, bool):
        return {
            "covers_court_decision": None,
            "stage1_error": error or "Missing or invalid decision flag",
        }
    return {"covers_court_decision": decision}


def stage_two(data, text=None):
    flag = data.get("has_appointment_mentions")
    mentions = data.get("mentions")
    error = data.get("stage2_error") or data.get("error")
    if not error and (
        not isinstance(flag, bool)
        or not isinstance(mentions, list)
        or bool(mentions) != flag
    ):
        error = "Missing or inconsistent mention flag and list"
    if not error and any(
        not isinstance(m, dict)
        or m.get("type")
        not in ("explicit", "president", "party", "implicit", "ideological")
        or not isinstance(m.get("president"), (str, type(None)))
        or not isinstance(m.get("quote"), str)
        or not m["quote"].strip()
        for m in mentions
    ):
        error = "Missing or invalid mention type or quotation"
    if error:
        return {
            "stage2_error": error,
            "has_appointment_mentions": None,
            "mentions": [],
            "total_mentions": None,
        }

    # The archived prompt included some named nominations under implicit.
    # Preserve its taxonomy, distinct from today's president/ideological labels.
    legacy = (
        "explicit_mentions" in data
        or "total_explicit_mentions" in data
        or any(m["type"] in ("explicit", "implicit") for m in mentions)
    )
    if text is not None:
        mentions = [
            dict(m, quote_verified=verify_quote(m["quote"], text)) for m in mentions
        ]
    counts = Counter(m["type"] for m in mentions)
    labels = ("explicit", "implicit") if legacy else ("president", "ideological")
    if set(counts) - {*labels, "party"}:
        raise ValueError("Mixed mention taxonomies")
    return {
        "has_appointment_mentions": flag,
        "mentions": mentions,
        "total_mentions": len(mentions),
        **{f"{label}_mentions": counts[label] for label in (*labels, "party")},
    }


def merge_stages(first, second):
    decisions = keyed(first)
    extractions = keyed(second)
    eligible = {
        uid for uid, r in decisions.items() if stage_one(r)["covers_court_decision"]
    }
    if extractions.keys() - eligible:
        raise ValueError("Stage 2 contains unrequested IDs")
    rows = []
    for uid, record in decisions.items():
        row = {**record, **stage_one(record)}
        if uid in eligible:
            second_row = extractions.get(uid, {"error": "Missing stage 2 result"})
            if (
                record.get("text_sha256")
                and uid in extractions
                and (record["text_sha256"] != second_row.get("text_sha256"))
            ):
                raise ValueError(f"Different source texts for {uid}")
            row.update(stage_two(second_row))
        else:
            # Stage two was never asked about a negative or failed stage one.
            row.update(has_appointment_mentions=None, mentions=[], total_mentions=None)
        rows.append(row)
    if (
        len(
            {
                "explicit_mentions" in r
                for r in rows
                if r["has_appointment_mentions"] is not None
            }
        )
        > 1
    ):
        raise ValueError("Cannot pool different mention taxonomies")
    return rows


def share(k, n):
    return f"{100*k/n:.1f}%" if n else "N/A"


def summarize(rows):
    classified = [r for r in rows if r["covers_court_decision"] is not None]
    decisions = [r for r in classified if r["covers_court_decision"]]
    assessed = [r for r in decisions if r["has_appointment_mentions"] is not None]
    mentions = [m for r in assessed for m in r["mentions"]]
    types = Counter(m["type"] for m in mentions)
    schemas = {"explicit_mentions" in r for r in assessed}
    legacy = True in schemas
    direct, indirect = (
        ("explicit", "implicit") if legacy else ("president", "ideological")
    )
    any_signal = sum(bool(r["mentions"]) for r in assessed)
    direct_or_party = sum(
        any(m["type"] in (direct, "party") for m in r["mentions"]) for r in assessed
    )
    return dict(
        total=len(rows),
        classified=len(classified),
        decisions=len(decisions),
        assessed=len(assessed),
        broad=any_signal,
        direct_or_party=direct_or_party,
        direct=direct,
        indirect=indirect,
        types=types,
        total_mentions=len(mentions),
        courts=Counter(r.get("decision_type") for r in decisions),
        presidents=Counter(m.get("president") or "unknown" for m in mentions),
    )


def summary_sections(s):
    n, complete, decisions, assessed = (
        s[k] for k in ("total", "classified", "decisions", "assessed")
    )
    missing = n - complete
    direct = s["direct_or_party"]
    broad = s["broad"]
    decision_lines = [
        f"Filtered transcripts: {n:,}",
        f"Decision labels available: {complete:,}",
        f"Stage 1 unresolved: {missing:,} ({share(missing, n)})",
        f"Decisions flagged: {decisions:,}/{complete:,} ({share(decisions, complete)})",
        f"Range over all assignments of missing labels: {share(decisions, n)} "
        f"to {share(decisions + missing, n)}",
    ]
    courts = s["courts"]
    unknown = decisions - sum(
        courts[k] for k in ("supreme_court", "circuit_court", "both")
    )
    types = [f"Extracted records: {s['total_mentions']:,}"]
    for key in [s["direct"], "party", s["indirect"]]:
        count = s["types"][key]
        types.append(
            f"{key.capitalize()}: {count:,} ({share(count, s['total_mentions'])})"
        )
    return {
        "Decision detection": decision_lines,
        "Court type among flagged transcripts": [
            f"Supreme Court only: {courts['supreme_court']:,}",
            f"Circuit court only: {courts['circuit_court']:,}",
            f"Both: {courts['both']:,}",
            f"Unspecified or other: {unknown:,}",
        ],
        "References among assessed transcripts": [
            f"Stage 2 unresolved: {decisions-assessed:,} of {decisions:,}",
            f"Any coded reference: {broad:,}/{assessed:,} ({share(broad, assessed)})",
            f"{s['direct'].capitalize()} or party label: {direct:,}/{assessed:,} "
            f"({share(direct, assessed)})",
            f"{s['indirect'].capitalize()} only: {broad-direct:,}",
        ],
        "Extracted references": types,
        "President assigned by the model": [
            f"{name}: {n:,} ({share(n, s['total_mentions'])})"
            for name, n in s["presidents"].most_common()
        ],
    }
