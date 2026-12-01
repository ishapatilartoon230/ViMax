from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from utils import usage
from utils.usage import UsageCallbackHandler, UsageTracker, usage_tracker


class FakeSessionIndex:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict]] = []

    def append_log(self, name: str, payload: dict) -> None:
        self.events.append((name, payload))


@pytest.fixture()
def tracker() -> UsageTracker:
    usage._tracker = UsageTracker()
    usage._tracker.configure(
        pricing={
            "model-a": {"input_per_mtok": 0.30, "output_per_mtok": 2.50},
            "model-image": {"input_per_mtok": 0.30, "per_image": 0.039},
            "model-video": {"video_per_second": 0.35},
        }
    )
    return usage._tracker


def test_llm_cost_math(tracker: UsageTracker) -> None:
    cost = tracker.record(purpose="agent_chat", model="model-a", input_tokens=1_000_000, output_tokens=1_000_000)
    assert cost == pytest.approx(0.30 + 2.50)


def test_cached_tokens_billed_at_discount(tracker: UsageTracker) -> None:
    # 200k cached at 25% of input rate + 800k fresh + 1M output
    cost = tracker.record(purpose="agent_chat", model="model-a", input_tokens=1_000_000, output_tokens=1_000_000, cached_tokens=200_000)
    assert cost == pytest.approx(0.8 * 0.30 + 0.2 * 0.30 * 0.25 + 2.50)


def test_image_cost_is_per_image_plus_input_tokens(tracker: UsageTracker) -> None:
    cost = tracker.record(purpose="image_gen", model="model-image", input_tokens=1_000_000, images=1)
    assert cost == pytest.approx(0.30 + 0.039)


def test_video_cost_per_second_and_default_duration(tracker: UsageTracker) -> None:
    assert tracker.record(purpose="video_gen", model="model-video", video_seconds=8) == pytest.approx(2.80)
    # Unknown duration bills the configured default.
    tracker.default_video_seconds = 5
    usage.record_video_generation("model-video", None)
    assert tracker.totals()["total_usd"] == pytest.approx(2.80 + 1.75)


def test_unknown_model_counts_usage_without_cost(tracker: UsageTracker, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        cost = tracker.record(purpose="agent_chat", model="mystery-model", input_tokens=100, output_tokens=50)
    assert cost == 0.0
    assert "mystery-model" in caplog.text
    # Warning fires once, not per call.
    with caplog.at_level(logging.WARNING):
        tracker.record(purpose="agent_chat", model="mystery-model", input_tokens=100, output_tokens=50)
    assert caplog.text.count("No pricing configured") == 1


def test_model_name_suffix_matches_pricing_prefix(tracker: UsageTracker) -> None:
    cost = tracker.record(purpose="agent_chat", model="model-a-preview", input_tokens=1_000_000, output_tokens=0)
    assert cost == pytest.approx(0.30)


def test_sessions_and_totals_scoping(tracker: UsageTracker) -> None:
    tracker.set_active_session("s1")
    tracker.record(purpose="agent_chat", model="model-a", input_tokens=1_000_000, output_tokens=0)
    tracker.set_active_session("s2")
    tracker.record(purpose="agent_chat", model="model-a", input_tokens=1_000_000, output_tokens=0)
    assert tracker.totals("s1")["total_usd"] == pytest.approx(0.30)
    assert tracker.totals("s2")["total_usd"] == pytest.approx(0.30)
    assert tracker.totals()["total_usd"] == pytest.approx(0.60)


def test_render_scope_reports_only_calls_within_the_render(tracker: UsageTracker) -> None:
    tracker.set_active_session("s1")
    tracker.record(purpose="agent_chat", model="model-a", input_tokens=1_000_000, output_tokens=0)  # planning, before render
    tracker.begin_render()
    tracker.record(purpose="image_gen", model="model-image", input_tokens=0, images=2)
    tracker.record(purpose="video_gen", model="model-video", video_seconds=4)
    report = tracker.end_render()
    assert report["total_usd"] == pytest.approx(2 * 0.039 + 4 * 0.35)
    assert {(row["purpose"], row["model"]) for row in report["rows"]} == {("image_gen", "model-image"), ("video_gen", "model-video")}
    # Session total still includes the pre-render planning call.
    assert tracker.totals("s1")["total_usd"] == pytest.approx(0.30 + 2 * 0.039 + 4 * 0.35)
    # Scope closed: a second end_render yields nothing, and new calls land outside it.
    assert tracker.end_render() == {"rows": [], "total_usd": 0.0}


def test_budget_warnings_fire_once_per_threshold(tracker: UsageTracker, caplog: pytest.LogCaptureFixture) -> None:
    tracker.credit_budget_usd = 1.0
    with caplog.at_level(logging.WARNING):
        tracker.record(purpose="video_gen", model="model-video", video_seconds=1)  # $0.35 -> 35%
        assert "budget" not in caplog.text
        tracker.record(purpose="video_gen", model="model-video", video_seconds=1)  # $0.70 -> 70%: 50% crossed
        assert "50% of the credit budget" in caplog.text
        caplog.clear()
        tracker.record(purpose="video_gen", model="model-video", video_seconds=1)  # $1.05 -> 100%+
        assert "80% of the credit budget" in caplog.text
        assert "100% of the credit budget" in caplog.text


def test_jsonl_append_via_session_index(tracker: UsageTracker) -> None:
    fake_index = FakeSessionIndex()
    tracker.session_index = fake_index
    tracker.record(purpose="image_gen", model="model-image", input_tokens=1000, images=1)
    (name, payload), = fake_index.events
    assert name == "credit_usage"
    assert payload["model"] == "model-image"
    assert payload["images"] == 1
    assert payload["cost_usd"] == pytest.approx(0.039 + 0.0003, abs=1e-6)
    assert "timestamp" in payload


def test_record_openai_completion_reads_usage_object(tracker: UsageTracker) -> None:
    response = SimpleNamespace(usage=SimpleNamespace(prompt_tokens=2000, completion_tokens=500, prompt_tokens_details=SimpleNamespace(cached_tokens=500)))
    usage.record_openai_completion("model-a", response, purpose="agent_chat")
    row = tracker.totals()["rows"][0]
    assert row["input_tokens"] == 2000
    assert row["output_tokens"] == 500
    assert row["cached_tokens"] == 500
    assert row["calls"] == 1


def test_record_genai_image_reads_usage_metadata(tracker: UsageTracker) -> None:
    response = SimpleNamespace(usage_metadata=SimpleNamespace(prompt_token_count=800, candidates_token_count=1290, cached_content_token_count=0))
    usage.record_genai_image("model-image", response, images=1)
    row = tracker.totals()["rows"][0]
    assert row["images"] == 1
    assert row["input_tokens"] == 800


def test_callback_handler_reads_usage_metadata(tracker: UsageTracker) -> None:
    message = SimpleNamespace(usage_metadata={"input_tokens": 1500, "output_tokens": 300, "input_token_details": {"cached_tokens": 100}})
    generation = SimpleNamespace(message=message)
    response = SimpleNamespace(generations=[[generation]], llm_output=None)
    UsageCallbackHandler(model="model-a", purpose="script_planner").on_llm_end(response)
    row = tracker.totals()["rows"][0]
    assert row["purpose"] == "script_planner"
    assert row["input_tokens"] == 1500
    assert row["cached_tokens"] == 100


def test_callback_handler_ignores_responses_without_usage(tracker: UsageTracker) -> None:
    response = SimpleNamespace(generations=[[SimpleNamespace(message=SimpleNamespace())]], llm_output=None)
    UsageCallbackHandler(model="model-a", purpose="script_planner").on_llm_end(response)
    assert tracker.totals()["rows"] == []


def test_summary_table_contains_rows_and_total(tracker: UsageTracker) -> None:
    tracker.set_active_session("s1")
    tracker.record(purpose="agent_chat", model="model-a", input_tokens=1_234_567, output_tokens=89_012)
    tracker.record(purpose="video_gen", model="model-video", video_seconds=8)
    text = tracker.summary("s1")
    assert "model-a" in text and "model-video" in text
    assert "TOTAL" in text
    assert tracker.summary("s1").count("$") >= 3


def test_usage_tracker_accessor_is_singleton() -> None:
    assert usage_tracker() is usage._tracker
