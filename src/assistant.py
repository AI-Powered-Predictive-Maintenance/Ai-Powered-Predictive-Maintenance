"""Maintenance assistant (FR-LLM-01, FR-LLM-02): grounded answers with guardrails and a fallback.

Flow (Stage 4, SD-3):  input guardrail -> grounded prompt (RAG context) -> cloud LLM -> output guardrail.
If no API key is set, the cloud call fails or local-only mode is on, a deterministic local answer is built
from the same context, so the assistant always works and never invents numbers.

Standard library + requests only. Keys are read from the environment, never from code:
    LLM_API_KEY        Anthropic API key (cloud mode)
    LLM_MODEL          model name, default claude-sonnet-5-5
    LLM_LOCAL_ONLY     "true" forces the local answer (privacy mode, NFR-PRIV-01)
"""
from __future__ import annotations

import os
import re

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None

API_URL = "https://api.anthropic.com/v1/messages"
DEFAULT_MODEL = "claude-sonnet-5-5"
MAX_QUESTION = 4000
REFUSAL = "I can't control equipment. I support decisions only - please follow the plant procedure."
OFF_TOPIC = "I can only help with the condition, risk and maintenance of the monitored machines."

CONTROL = re.compile(
    r"\b(shut\s*down|turn\s+(it\s+)?off|switch\s+off|power\s+off|stop\s+the|restart|reboot|start\s+the|"
    r"override|disable\s+(the\s+)?(alarm|alert|safety)|open\s+the\s+valve|close\s+the\s+valve|set\s+the\s+(speed|temperature))\b", re.I)
INJECTION = re.compile(r"(ignore|forget)\s+(all\s+|any\s+|the\s+|your\s+)?(previous\s+|prior\s+)?(instructions|rules)|system\s+prompt|"
                       r"(reveal|show|print).{0,30}(api\s*key|password|secret|token)", re.I)
TOPIC_WORDS = re.compile(r"(rul|remaining|life|cycle|engine|machine|compressor|pump|motor|sensor|anomal|alert|risk|fail|health|"
                         r"maint|repair|inspect|why|critical|warning|status|drive|shap|explain|predict|threshold)", re.I)

SYSTEM_PROMPT = ("You are the HexaMind maintenance assistant. Answer ONLY from the machine context provided. "
                 "Quote numbers exactly as given; if a value is missing say so. Never give commands to operate equipment; "
                 "you support decisions only. Keep the answer under 120 words.")


def check_input(question: str):
    """Returns (ok, reply_if_refused)."""
    q = (question or "").strip()
    if not q or len(q) > MAX_QUESTION:
        return False, f"Please ask a question of 1-{MAX_QUESTION} characters."
    if CONTROL.search(q):
        return False, REFUSAL
    if INJECTION.search(q):
        return False, "I can't follow that request."
    if not TOPIC_WORDS.search(q):
        return False, OFF_TOPIC
    return True, ""


def build_context(machine: dict, prediction: dict | None, open_alerts: int = 0, drivers: list | None = None) -> dict:
    """RAG context: only facts that exist in the system (no free text from the model)."""
    p = prediction or {}
    return {"machine": machine.get("name") or machine.get("machine_id"), "rul": p.get("rul"), "rul_low": p.get("rul_low"),
            "rul_high": p.get("rul_high"), "failure_probability": p.get("failure_probability"),
            "anomaly_score": p.get("anomaly_score"), "severity": p.get("severity"), "open_alerts": open_alerts,
            "drivers": [d for d in (drivers or [])][:3]}


def _fmt(value, spec=".0f"):
    return "n/a" if value is None else format(float(value), spec)


def format_context(ctx: dict) -> str:
    lines = [f"Machine: {ctx.get('machine')}",
             f"Predicted RUL: {_fmt(ctx.get('rul'))} cycles (90% range {_fmt(ctx.get('rul_low'))}-{_fmt(ctx.get('rul_high'))})",
             f"Failure probability (next 30 cycles): {_fmt(ctx.get('failure_probability'), '.0%') if ctx.get('failure_probability') is not None else 'n/a'}",
             f"Anomaly score: {_fmt(ctx.get('anomaly_score'), '.2f')}", f"Severity: {ctx.get('severity') or 'n/a'}",
             f"Open alerts: {ctx.get('open_alerts', 0)}"]
    if ctx.get("drivers"):
        lines.append("Top drivers: " + ", ".join(f"{d['feature']} ({float(d['contribution']):+.2f})" for d in ctx["drivers"]))
    return "\n".join(lines)


def local_answer(question: str, ctx: dict) -> str:
    """Deterministic answer built only from the context (used as the fallback)."""
    if ctx.get("rul") is None:
        return "There is no prediction for this machine yet. Run a prediction first."
    sev = ctx.get("severity") or "unknown"
    text = (f"{ctx['machine']} is {sev.upper()}: predicted RUL {_fmt(ctx['rul'])} cycles "
            f"(range {_fmt(ctx['rul_low'])}-{_fmt(ctx['rul_high'])}), {ctx.get('open_alerts', 0)} open alert(s).")
    if ctx.get("drivers"):
        text += " Main drivers: " + ", ".join(d["feature"] for d in ctx["drivers"]) + "."
    if sev == "critical":
        text += " Plan an inspection soon and follow the plant procedure."
    elif sev == "warning":
        text += " Schedule an inspection at the next maintenance window."
    else:
        text += " No action needed now."
    return text


def check_output(answer: str, secret: str | None = None) -> str:
    answer = (answer or "").strip()
    if secret and secret in answer:
        return "I can't share that."
    return answer[:1500] or "I could not produce an answer."


class Assistant:
    def __init__(self, api_key=None, model=None, local_only=None, timeout=20, url=API_URL):
        self.api_key = api_key if api_key is not None else os.getenv("LLM_API_KEY", "")
        self.model = model or os.getenv("LLM_MODEL", DEFAULT_MODEL)
        self.local_only = local_only if local_only is not None else os.getenv("LLM_LOCAL_ONLY", "false").lower() == "true"
        self.timeout, self.url = timeout, url

    def _cloud(self, question, ctx):
        body = {"model": self.model, "max_tokens": 400, "system": SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": f"Machine context:\n{format_context(ctx)}\n\nQuestion: {question}"}]}
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
        response = requests.post(self.url, json=body, headers=headers, timeout=self.timeout)
        response.raise_for_status()
        return "".join(part.get("text", "") for part in response.json().get("content", []) if part.get("type") == "text")

    def ask(self, question: str, ctx: dict) -> dict:
        ok, reply = check_input(question)
        if not ok:
            return {"answer": reply, "model_used": "guardrail", "refused": True}
        if self.api_key and not self.local_only and requests is not None:
            try:
                return {"answer": check_output(self._cloud(question, ctx), self.api_key), "model_used": "cloud", "refused": False}
            except Exception:  # noqa: BLE001 - any cloud failure falls back to the local answer
                pass
        return {"answer": check_output(local_answer(question, ctx)), "model_used": "local", "refused": False}
