"""Offline tests for the decision and reference denominators."""

import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_judicial_coverage as pipeline  # noqa: E402
import coverage_results as cr  # noqa: E402
import generate_report as report  # noqa: E402
from config import verify_quote  # noqa: E402


@pytest.fixture
def local(monkeypatch, tmp_path):
    client = Mock()
    monkeypatch.setattr(pipeline, "get_client", lambda: client)
    monkeypatch.setattr(pipeline, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(pipeline, "DATA_DIR", tmp_path)
    return client


def message(data, reason="end_turn"):
    return NS(stop_reason=reason, content=[NS(type="text", text=json.dumps(data))])


def response(key, data=None):
    result = (
        NS(type="errored")
        if data is None
        else NS(type="succeeded", message=message(data))
    )
    return NS(custom_id=key, result=result)


def test_archived_recount():
    first, second, final = [
        json.loads((ROOT / "results" / f"cnn_{name}_results.json").read_text())
        for name in ["stage1", "stage2", "final"]
    ]
    assert len(first) == len(final) == 2542
    assert len(second) == 565
    assert sum(bool(r.get("stage1_error")) for r in first) == 949
    assert len(cr.keyed(first)) == 2542
    assert cr.merge_stages(first, second) == final
    assert Counter(r["covers_court_decision"] for r in final) == {
        True: 565,
        False: 1028,
        None: 949,
    }
    assert Counter(r["has_appointment_mentions"] for r in final) == {
        True: 281,
        False: 284,
        None: 1977,
    }
    s = cr.summarize(final)
    assert s["types"] == {"explicit": 356, "implicit": 483, "party": 49}
    assert s["total_mentions"] == 888
    assert s["direct_or_party"] == 203
    assert s["presidents"]["Trump"] == 379
    for path in ["cnn_report.html", "cnn_analysis_report.txt"]:
        published = (ROOT / "results" / path).read_text()
        for lines in cr.summary_sections(s).values():
            assert all(line in published for line in lines)


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"covers_court_decision": "false"},
        {"error": "failed", "covers_court_decision": False},
    ],
)
def test_pilot_failures_are_missing(local, data):
    local.messages.create.return_value = message(data)
    row = pipeline.analyze_article(local, {"uid": "x", "text": "Court opinion"})
    assert row["stage1_error"]
    assert row["covers_court_decision"] is None
    assert row["has_appointment_mentions"] is None
    assert local.messages.create.call_count == 1


@pytest.mark.parametrize(
    "data",
    [
        {"has_appointment_mentions": True, "mentions": []},
        {"has_appointment_mentions": False},
        {
            "has_appointment_mentions": True,
            "mentions": [{"type": "party", "quote": " "}],
        },
        {
            "has_appointment_mentions": False,
            "mentions": [{"type": "party", "quote": "Yes"}],
        },
        {"stage2_error": "failed", "has_appointment_mentions": False, "mentions": []},
    ],
)
def test_stage_two_errors_are_not_negative(data):
    second = cr.stage_two(data)
    assert second["has_appointment_mentions"] is None
    assert second["total_mentions"] is None
    assert second["stage2_error"]


def test_incomplete_responses():
    assert "error" in pipeline.parse_llm_response('{"mentions":[{"quote":"a"}')
    assert "error" in pipeline.parse_llm_response("[]")
    assert "error" in pipeline.parse_message(
        message({"covers_court_decision": False}, "max_tokens")
    )
    assert not verify_quote("  ", "speech")


def test_stage_two_requires_valid_positives(local):
    df = pd.DataFrame({"text": ["A", "B", "C"]}, index=[9, 7, 8])
    with pytest.raises(ValueError, match="requires"):
        pipeline.create_batch_requests(df, 2)
    assert pipeline.create_batch_requests(df, 2, {}) == []
    decisions = {
        "row_1": {"covers_court_decision": True},
        "row_2": {"covers_court_decision": True, "stage1_error": "failed"},
    }
    requests = pipeline.create_batch_requests(df, 2, decisions)
    assert [r["custom_id"] for r in requests] == ["stage2_row_1"]
    decisions["row_1"]["text_sha256"] = cr.text_hash({"text": "wrong"})
    with pytest.raises(ValueError, match="Different source"):
        pipeline.create_batch_requests(df, 2, decisions)
    local.messages.batches.create.assert_not_called()


def test_batch_checks_response_order_source_and_missing_rows(local, tmp_path):
    df = pd.DataFrame(
        {
            "text": ["First text", "Second text"],
            "uid": [1, 1],
            "program.name": ["X", "Y"],
        }
    )
    path = tmp_path / "cnn_judicial_articles.csv"
    df.to_csv(path, index=False)
    batches = local.messages.batches
    batches.create.return_value = NS(
        id="test", created_at="", processing_status="in_progress"
    )
    batches.retrieve.return_value = NS(processing_status="ended")
    assert pipeline.submit_batch() == "test"
    results = [
        response("stage1_row_1", {"covers_court_decision": True}),
        response("stage1_row_0"),
    ]
    batches.results.return_value = results
    rows = pipeline.retrieve_batch_results("test")
    assert rows[0]["program"] == "Y"
    assert rows[1]["covers_court_decision"] is None
    first = tmp_path / "cnn_stage1_results.json"
    before = first.read_bytes()
    for bad in [results[:1], results * 2, [response("stage2_row_1")]]:
        batches.results.return_value = bad
        with pytest.raises(ValueError):
            pipeline.retrieve_batch_results("test")
    batches.results.return_value = results
    df.iloc[::-1].to_csv(path, index=False)
    with pytest.raises(ValueError, match="source text"):
        pipeline.retrieve_batch_results("test")
    assert first.read_bytes() == before
    df.to_csv(path, index=False)
    assert pipeline.submit_batch(stage=2, decision_results_file=first) == "test"
    batches.results.return_value = [
        response(
            "stage2_row_1",
            {
                "has_appointment_mentions": True,
                "mentions": [{"type": "president", "quote": "second   TEXT"}],
                "total_president_mentions": 99,
            },
        )
    ]
    pipeline.retrieve_batch_results("test", stage=2)
    merged = pipeline.merge_results()
    assert merged[0]["mentions"][0]["quote_verified"]
    assert merged[0]["president_mentions"] == 1
    assert merged[1]["has_appointment_mentions"] is None


def test_missing_stage_two_and_multiple_references():
    first = [{"uid": str(i), "covers_court_decision": True} for i in range(4)]
    second = [
        {
            "uid": "1",
            "has_appointment_mentions": True,
            "mentions": [
                {"type": key, "quote": key}
                for key in ["president", "party", "ideological"]
            ],
        },
        {"uid": "2", "has_appointment_mentions": False, "mentions": []},
        {
            "uid": "3",
            "stage2_error": "error",
            "has_appointment_mentions": False,
            "mentions": [],
        },
    ]
    rows = cr.merge_stages(first, second)
    summary = cr.summarize(rows)
    assert rows[0]["stage2_error"] == "Missing stage 2 result"
    assert summary["assessed"] == 2
    assert summary["direct_or_party"] == summary["broad"] == 1
    assert summary["total_mentions"] == 3
    assert "1/2 (50.0%)" in str(cr.summary_sections(summary))
    with pytest.raises(ValueError, match="duplicate"):
        cr.merge_stages(first, second * 2)
    with pytest.raises(ValueError, match="unrequested"):
        cr.merge_stages([], second)


def test_empty_report_and_escaped_cards():
    assert "N/A" in report.generate_reports([], [], {})[0]
    assert (
        "N/A"
        in report.generate_reports(
            [{"uid": "x", "covers_court_decision": False}], [], {"x": {"text": "news"}}
        )[0]
    )
    page, _ = report.generate_reports(
        [{"uid": "x", "covers_court_decision": True}],
        [
            {
                "uid": "x",
                "has_appointment_mentions": True,
                "mentions": [{"type": "ideological", "quote": "<b>example</b>"}],
            }
        ],
        {"x": {"text": "<b>example</b>", "url": "javascript:invalid()"}},
    )
    assert "&lt;b&gt;" in page and "javascript:" not in page
    assert "Ideological only: 1" in page


def test_archived_input_mismatch(monkeypatch, tmp_path):
    path = tmp_path / "different.csv"
    pd.DataFrame({"text": ["not the archived transcript"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="original ordered"):
        report.load_data(path)


def test_stage_taxonomy_and_source_must_match():
    first = [
        {"uid": "a", "covers_court_decision": True, "text_sha256": "abc"},
        {"uid": "b", "covers_court_decision": True},
    ]
    second = [
        {
            "uid": "a",
            "has_appointment_mentions": False,
            "mentions": [],
            "text_sha256": "bad",
        },
        {
            "uid": "b",
            "has_appointment_mentions": True,
            "mentions": [{"type": "implicit", "quote": "the liberal wing"}],
        },
    ]
    with pytest.raises(ValueError, match="Different source"):
        cr.merge_stages(first, second)
    second[0]["text_sha256"] = "abc"
    with pytest.raises(ValueError, match="different mention taxonomies"):
        cr.merge_stages(first, second)
