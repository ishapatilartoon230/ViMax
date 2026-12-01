"""Credit usage tracking: how much $ each model burns per session.

Google's API bills in tokens / images / video-seconds and never returns
dollars, so this module computes cost from a pricing table and (a) logs one
line per successful call, (b) appends every event to
``.vimax/logs/credit_usage.jsonl`` (via SessionIndex.append_log), and
(c) prints a per-session summary table on demand.

Prices live in ``configs/agent.local.yaml`` under ``pricing:`` so they can
be corrected without touching code — VERIFY them against your account:
https://ai.google.dev/gemini-api/docs/pricing
"""

from __future__ import annotations

import logging
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

try:  # langchain_core ships with langchain; keep the import optional so
    # tools/ modules can use this module without a langchain install.
    from langchain_core.callbacks import BaseCallbackHandler
except ImportError:  # pragma: no cover - langchain always present in practice
    BaseCallbackHandler = object  # type: ignore[assignment]

logger = logging.getLogger("vimax.usage")

# Placeholder rates (paid tier guesses) — the defaults below only exist so
# the tracker works out of the box. Set the real numbers for YOUR account in
# configs/agent.local.yaml under ``pricing:``.
DEFAULT_PRICING: dict[str, dict[str, float]] = {
    "gemini-3.8-flash": {"input_per_mtok": 0.30, "output_per_mtok": 2.50},
    "gemini-3.1-flash-image": {"input_per_mtok": 0.30, "per_image": 0.039},
    "gemini-omni-1.1-flash": {"video_per_second": 0.35},
    "gemini-embedding-001": {"input_per_mtok": 0.15},
}
# Gemini implicit caching bills cached input tokens at a fraction of the
# normal input rate; the API only reports cached_content tokens it actually
# served from cache (and already discounted).
DEFAULT_CACHED_TOKEN_DISCOUNT = 0.25
# Omni interactions may not carry an explicit duration; bill a conservative
# default when the caller did not request one.
DEFAULT_VIDEO_SECONDS = 8.0

_ROW_FIELDS = ("calls", "input_tokens", "output_tokens", "cached_tokens", "images", "video_seconds", "cost_usd")


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


class UsageTracker:
    """Accumulates per-(purpose, model) usage and per-session cost totals."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pricing: dict[str, dict[str, float]] = {k: dict(v) for k, v in DEFAULT_PRICING.items()}
        self._rows: dict[str, dict[tuple[str, str], dict[str, float]]] = {}
        self._unknown_warned: set[str] = set()
        self._configured = False
        self.session_index: Any = None
        self.active_session: str = ""
        self.default_video_seconds = DEFAULT_VIDEO_SECONDS
        self.credit_budget_usd = 0.0  # 0 disables budget warnings
        self._budget_warned: set[int] = set()
        self._render_rows: dict[tuple[str, str], dict[str, float]] | None = None

    # -- configuration -------------------------------------------------

    def reset(self) -> None:
        """Clear all accumulated state (used by tests and fresh runs)."""
        with self._lock:
            self._rows.clear()
            self._unknown_warned.clear()
            self.active_session = ""
            self._budget_warned.clear()
            self._render_rows = None

    def configure(self, workspace_root: str | Path = ".", session_index: Any = None, pricing: dict[str, dict[str, Any]] | None = None) -> None:
        if session_index is not None:
            self.session_index = session_index
        overrides = pricing
        if overrides is None:
            try:
                path = Path(workspace_root) / "configs" / "agent.local.yaml"
                if path.exists():
                    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
                    section = payload.get("pricing") if isinstance(payload, dict) else None
                    if isinstance(section, dict):
                        overrides = section
            except (OSError, yaml.YAMLError):
                overrides = None
        if overrides:
            merged = {k: dict(v) for k, v in DEFAULT_PRICING.items()}
            for model, rates in overrides.items():
                if isinstance(rates, dict):
                    merged[str(model)] = {str(k): _to_float(v) for k, v in rates.items() if v is not None}
                elif str(model) == "default_video_seconds":
                    with self._lock:
                        self.default_video_seconds = max(1.0, _to_float(rates, DEFAULT_VIDEO_SECONDS))
                elif str(model) == "credit_budget_usd":
                    with self._lock:
                        self.credit_budget_usd = _to_float(rates)
            with self._lock:
                self._pricing = merged
        self._configured = True

    def set_active_session(self, session_id: str | None) -> None:
        with self._lock:
            self.active_session = str(session_id or "")

    def _ensure_configured(self) -> None:
        if not self._configured:
            self.configure()

    # -- pricing -------------------------------------------------------

    def _price_for(self, model: str) -> dict[str, float] | None:
        model = str(model or "unknown")
        exact = self._pricing.get(model)
        if exact is not None:
            return exact
        # Tolerate suffixes like "-preview" / "-001" on configured names.
        match = None
        for key in sorted(self._pricing, key=len, reverse=True):
            if model.startswith(key):
                match = self._pricing[key]
                break
        if match is None and model not in self._unknown_warned:
            self._unknown_warned.add(model)
            logging.warning(
                "[credit] No pricing configured for model '%s' — add a pricing.%s entry to configs/agent.local.yaml; "
                "usage is counted but its cost stays $0.00 until priced",
                model,
                model,
            )
        return match

    def _cost(
        self,
        model: str,
        *,
        input_tokens: float,
        output_tokens: float,
        cached_tokens: float,
        images: float,
        video_seconds: float,
    ) -> float:
        price = self._price_for(model)
        if not price:
            return 0.0
        input_rate = _to_float(price.get("input_per_mtok"))
        output_rate = _to_float(price.get("output_per_mtok"))
        cached_rate = _to_float(price.get("cached_input_per_mtok"), input_rate * DEFAULT_CACHED_TOKEN_DISCOUNT)
        cached_tokens = min(cached_tokens, input_tokens)
        fresh_input = input_tokens - cached_tokens
        cost = (fresh_input * input_rate + cached_tokens * cached_rate + output_tokens * output_rate) / 1_000_000.0
        cost += images * _to_float(price.get("per_image"))
        cost += video_seconds * _to_float(price.get("video_per_second"))
        return cost

    # -- recording -----------------------------------------------------

    def record(
        self,
        *,
        purpose: str,
        model: str,
        input_tokens: float = 0,
        output_tokens: float = 0,
        cached_tokens: float = 0,
        images: float = 0,
        video_seconds: float = 0,
        session_id: str | None = None,
    ) -> float:
        self._ensure_configured()
        session = str(session_id) if session_id is not None else self.active_session
        model = str(model or "unknown")
        cost = self._cost(
            model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
            images=images,
            video_seconds=video_seconds,
        )
        with self._lock:
            rows = self._rows.setdefault(session, {})
            row = rows.setdefault((purpose, model), {field: 0.0 for field in _ROW_FIELDS})
            row["calls"] += 1
            row["input_tokens"] += input_tokens
            row["output_tokens"] += output_tokens
            row["cached_tokens"] += cached_tokens
            row["images"] += images
            row["video_seconds"] += video_seconds
            row["cost_usd"] += cost
            session_total = sum(r["cost_usd"] for r in rows.values())
            if self._render_rows is not None:
                render_row = self._render_rows.setdefault((purpose, model), {field: 0.0 for field in _ROW_FIELDS})
                render_row["calls"] += 1
                render_row["input_tokens"] += input_tokens
                render_row["output_tokens"] += output_tokens
                render_row["cached_tokens"] += cached_tokens
                render_row["images"] += images
                render_row["video_seconds"] += video_seconds
                render_row["cost_usd"] += cost
            self._check_budget_locked()
        logging.info("[credit] %s %s%s%s | session total $%.4f", purpose, model, _usage_part(input_tokens, output_tokens, cached_tokens, images, video_seconds), _cost_part(cost), session_total)
        self._append_jsonl(
            {
                "session_id": session,
                "purpose": purpose,
                "model": model,
                "input_tokens": int(input_tokens),
                "output_tokens": int(output_tokens),
                "cached_tokens": int(cached_tokens),
                "images": int(images),
                "video_seconds": round(float(video_seconds), 2),
                "cost_usd": round(cost, 6),
                "session_total_usd": round(session_total, 6),
            }
        )
        return cost

    def _append_jsonl(self, payload: dict[str, Any]) -> None:
        index = self.session_index
        if index is None:
            return
        try:
            index.append_log("credit_usage", {"timestamp": datetime.now().isoformat(timespec="seconds"), **payload})
        except Exception:  # noqa: BLE001 - logging must never break generation
            logging.debug("credit_usage jsonl append failed", exc_info=True)

    def _check_budget_locked(self) -> None:
        """Warn once per threshold when cumulative spend crosses the budget.

        Caller must hold ``self._lock``.
        """
        budget = self.credit_budget_usd
        if budget <= 0:
            return
        spent = sum(row["cost_usd"] for rows in self._rows.values() for row in rows.values())
        ratio = spent / budget
        for threshold in (50, 80, 95, 100):
            if ratio >= threshold / 100.0 and threshold not in self._budget_warned:
                self._budget_warned.add(threshold)
                logging.warning(
                    "[credit] %d%% of the credit budget is used: $%.4f of $%.2f",
                    threshold,
                    spent,
                    budget,
                )

    # -- per-render (per-video) scope ----------------------------------

    def begin_render(self) -> None:
        """Start a fresh usage scope for the video being rendered."""
        with self._lock:
            self._render_rows = {}

    def end_render(self) -> dict[str, Any]:
        """Close the render scope and return its per-model rows + total cost."""
        with self._lock:
            rows, self._render_rows = self._render_rows, None
        if not rows:
            return {"rows": [], "total_usd": 0.0}
        report_rows = [
            {"purpose": purpose, "model": model, **{field: row[field] for field in _ROW_FIELDS}}
            for (purpose, model), row in sorted(rows.items())
        ]
        return {"rows": report_rows, "total_usd": round(sum(r["cost_usd"] for r in report_rows), 6)}

    # -- reporting -----------------------------------------------------

    def totals(self, session_id: str | None = None) -> dict[str, Any]:
        """Per-model rows and grand total, optionally scoped to one session."""
        with self._lock:
            if session_id is not None:
                sessions = [str(session_id)]
            else:
                sessions = sorted(self._rows)
            merged: dict[tuple[str, str], dict[str, float]] = {}
            for session in sessions:
                for key, row in self._rows.get(session, {}).items():
                    target = merged.setdefault(key, {field: 0.0 for field in _ROW_FIELDS})
                    for field in _ROW_FIELDS:
                        target[field] += row[field]
        rows = [
            {"purpose": purpose, "model": model, **{field: row[field] for field in _ROW_FIELDS}}
            for (purpose, model), row in sorted(merged.items())
        ]
        return {"rows": rows, "total_usd": round(sum(row["cost_usd"] for row in rows), 6)}

    def summary(self, session_id: str | None = None) -> str:
        data = self.totals(session_id)
        rows = data["rows"]
        header = f"=== Credit usage{f' (session {session_id})' if session_id else ' (all sessions)'} ==="
        if not rows:
            return f"{header}\n(no usage recorded yet)"
        lines = [
            header,
            f"{'purpose':<20} {'model':<26} {'calls':>6} {'in_tok':>10} {'out_tok':>9} {'cached':>9} {'images':>7} {'video_s':>8} {'cost':>10}",
        ]
        for row in rows:
            lines.append(
                f"{row['purpose'][:20]:<20} {row['model'][:26]:<26} {int(row['calls']):>6} "
                f"{_fmt_int(row['input_tokens']):>10} {_fmt_int(row['output_tokens']):>9} {_fmt_int(row['cached_tokens']):>9} "
                f"{_fmt_int(row['images']):>7} {row['video_seconds']:>8.1f} ${row['cost_usd']:>9.4f}"
            )
        lines.append(f"{'TOTAL':<20} {'':<26} {'':>6} {'':>10} {'':>9} {'':>9} {'':>7} {'':>8} ${data['total_usd']:>9.4f}")
        return "\n".join(lines)


_tracker = UsageTracker()


def usage_tracker() -> UsageTracker:
    return _tracker


def configure_usage(workspace_root: str | Path = ".", session_index: Any = None) -> None:
    _tracker.configure(workspace_root=workspace_root, session_index=session_index)


# -- extraction helpers ------------------------------------------------


def _usage_part(input_tokens: float, output_tokens: float, cached_tokens: float, images: float, video_seconds: float) -> str:
    parts: list[str] = []
    if input_tokens or output_tokens or cached_tokens:
        cached = f",cached={_fmt_int(cached_tokens)}" if cached_tokens else ""
        parts.append(f" in={_fmt_int(input_tokens)}tok,out={_fmt_int(output_tokens)}tok{cached}")
    if images:
        parts.append(f" images={int(images)}")
    if video_seconds:
        parts.append(f" video={video_seconds:.1f}s")
    return "".join(parts) or " (no usage reported)"


def _cost_part(cost: float) -> str:
    return f" cost=${cost:.4f}"


def _fmt_int(value: float) -> str:
    return f"{int(value):,}" if value else "-"


def record_openai_completion(model: str, response: Any, purpose: str = "agent_chat") -> None:
    """Record usage from an OpenAI-compatible ChatCompletion response."""
    usage = getattr(response, "usage", None)
    if usage is None and isinstance(response, dict):
        usage = response.get("usage")
    if usage is None:
        return
    if isinstance(usage, dict):
        input_tokens = _to_float(usage.get("prompt_tokens") or usage.get("input_tokens"))
        output_tokens = _to_float(usage.get("completion_tokens") or usage.get("output_tokens"))
        details = usage.get("prompt_tokens_details") or {}
        cached_tokens = _to_float((details or {}).get("cached_tokens")) if isinstance(details, dict) else 0.0
    else:
        input_tokens = _to_float(getattr(usage, "prompt_tokens", 0))
        output_tokens = _to_float(getattr(usage, "completion_tokens", 0))
        details = getattr(usage, "prompt_tokens_details", None)
        cached_tokens = _to_float(getattr(details, "cached_tokens", 0)) if details is not None else 0.0
    _tracker.record(purpose=purpose, model=model, input_tokens=input_tokens, output_tokens=output_tokens, cached_tokens=cached_tokens)


def record_genai_image(model: str, response: Any = None, images: int = 1, purpose: str = "image_gen") -> None:
    """Record one successful google-genai image generation call."""
    input_tokens = output_tokens = cached_tokens = 0.0
    meta = getattr(response, "usage_metadata", None)
    if meta is None and isinstance(response, dict):
        meta = response.get("usage_metadata")
    if meta is not None:
        if isinstance(meta, dict):
            input_tokens = _to_float(meta.get("prompt_token_count"))
            output_tokens = _to_float(meta.get("candidates_token_count"))
            cached_tokens = _to_float(meta.get("cached_content_token_count"))
        else:
            input_tokens = _to_float(getattr(meta, "prompt_token_count", 0))
            output_tokens = _to_float(getattr(meta, "candidates_token_count", 0))
            cached_tokens = _to_float(getattr(meta, "cached_content_token_count", 0))
    _tracker.record(purpose=purpose, model=model, input_tokens=input_tokens, output_tokens=output_tokens, cached_tokens=cached_tokens, images=images)


def record_video_generation(model: str, seconds: float | None, purpose: str = "video_gen") -> None:
    """Record one successful video generation; unknown duration bills the default."""
    duration = float(seconds) if seconds else _tracker.default_video_seconds
    _tracker.record(purpose=purpose, model=model, video_seconds=duration)


def _usage_from_llm_result(response: Any) -> tuple[float, float, float] | None:
    """Best-effort (input, output, cached) tokens from a LangChain LLMResult."""
    try:
        generation = response.generations[0][0]
        message = getattr(generation, "message", None)
        meta = getattr(message, "usage_metadata", None)
        if isinstance(meta, dict) and (meta.get("input_tokens") is not None or meta.get("output_tokens") is not None):
            details = meta.get("input_token_details") or {}
            cached = details.get("cached_tokens", 0) if isinstance(details, dict) else 0
            return _to_float(meta.get("input_tokens")), _to_float(meta.get("output_tokens")), _to_float(cached)
        llm_output = getattr(response, "llm_output", None) or {}
        if isinstance(llm_output, dict):
            token_usage = llm_output.get("token_usage") or llm_output.get("usage") or {}
            if isinstance(token_usage, dict) and token_usage:
                details = token_usage.get("prompt_tokens_details") or {}
                cached = details.get("cached_tokens", 0) if isinstance(details, dict) else 0
                return (
                    _to_float(token_usage.get("prompt_tokens") or token_usage.get("input_tokens")),
                    _to_float(token_usage.get("completion_tokens") or token_usage.get("output_tokens")),
                    _to_float(cached),
                )
    except Exception:  # noqa: BLE001 - malformed results must not break the call
        return None
    return None


class UsageCallbackHandler(BaseCallbackHandler):  # type: ignore[misc]
    """LangChain callback that records token usage after every model call.

    Attach via ``init_chat_model(..., callbacks=usage_tracking_callbacks(model, purpose))``.
    """

    def __init__(self, model: str, purpose: str = "pipeline_llm") -> None:
        self.model = str(model)
        self.purpose = purpose

    def on_llm_end(self, response: Any, *, run_id: Any = None, parent_run_id: Any = None, **kwargs: Any) -> None:
        usage = _usage_from_llm_result(response)
        if usage is None:
            return
        input_tokens, output_tokens, cached_tokens = usage
        if not (input_tokens or output_tokens):
            return
        _tracker.record(purpose=self.purpose, model=self.model, input_tokens=input_tokens, output_tokens=output_tokens, cached_tokens=cached_tokens)


def usage_tracking_callbacks(model: str, purpose: str = "pipeline_llm") -> list[UsageCallbackHandler]:
    return [UsageCallbackHandler(model=model, purpose=purpose)]


def log_usage_summary(session_id: str | None = None) -> dict[str, Any]:
    totals = _tracker.totals(session_id)
    if totals["rows"]:
        logging.info("[credit] session summary\n%s", _tracker.summary(session_id))
    return totals


def log_render_report(report: dict[str, Any], session_id: str, render_mode: str) -> None:
    """Log the per-video cost table returned by ``end_render()``."""
    rows = report.get("rows") or []
    if not rows:
        return
    lines = [f"=== THIS VIDEO COST ({render_mode}, session {session_id}) ==="]
    for row in rows:
        detail = []
        if row["images"]:
            detail.append(f"{int(row['images'])} images")
        if row["video_seconds"]:
            detail.append(f"{row['video_seconds']:.1f}s video")
        if row["calls"]:
            detail.append(f"{int(row['calls'])} calls")
        lines.append(f"{row['purpose']:<20} {row['model']:<26} {', '.join(detail) or '-':<24} ${row['cost_usd']:>9.4f}")
    lines.append(f"{'THIS VIDEO TOTAL':<47} ${report['total_usd']:>9.4f}")
    logging.info("[credit] %s", "\n".join(lines))
