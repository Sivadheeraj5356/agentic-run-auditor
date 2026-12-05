"""Deterministic auditor for agentic AI application run logs.

Built for an EY Full Stack Developer (AI & Agentic Applications) application:
validates run logs from tool-using LLM agents before they are trusted in
enterprise workflows. Standard library only; no model calls.
"""

import json

SENSITIVE_ACTIONS = ("refund", "payment", "delete_record", "send_external_email", "change_access")


def load_run(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _valid_latency(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0


def _steps(run):
    if not isinstance(run, dict) or not isinstance(run.get("steps"), list):
        return []
    return [step for step in run["steps"] if isinstance(step, dict)]


def validate_run(run):
    """Schema problems in a single agent run; empty list means well-formed."""
    if not isinstance(run, dict):
        return ["run must be an object"]
    problems = []
    if "run_id" not in run:
        problems.append("missing run_id")
    steps = run.get("steps")
    if not isinstance(steps, list) or not steps:
        problems.append("run must contain a non-empty steps list")
        return problems
    for i, step in enumerate(steps):
        if not isinstance(step, dict):
            problems.append("step %d: must be an object" % i)
            continue
        for field in ("kind", "name"):
            if field not in step:
                problems.append("step %d: missing %s" % (i, field))
        if step.get("kind") == "tool_call":
            if "latency_ms" not in step:
                problems.append("step %d: tool_call missing latency_ms" % i)
            elif not _valid_latency(step["latency_ms"]):
                problems.append("step %d: latency_ms must be a non-negative number" % i)
    return problems


def detect_loops(run, max_repeats=3):
    """Tool calls repeated more than max_repeats times in a row: agent is stuck."""
    loops = []
    prev, count = None, 0
    for step in _steps(run):
        name = step.get("name") if step.get("kind") == "tool_call" else None
        if name is not None and name == prev:
            count += 1
            if count > max_repeats and name not in loops:
                loops.append(name)
        else:
            prev, count = name, 1
    return loops


def approval_gate_report(run):
    """Sensitive tool calls and whether a human_approval step preceded them."""
    violations = []
    approved = False
    for step in _steps(run):
        if step.get("kind") == "human_approval":
            approved = True
        elif step.get("kind") == "tool_call" and step.get("name") in SENSITIVE_ACTIONS:
            if not approved:
                violations.append(step.get("name"))
            approved = False
    return {"violations": violations, "clean": not violations}


def run_summary(run):
    """Latency and call-count rollup for one run."""
    steps = _steps(run)
    tool_calls = [s for s in steps if s.get("kind") == "tool_call"]
    total_latency = sum(s["latency_ms"] for s in tool_calls if _valid_latency(s.get("latency_ms")))
    return {
        "run_id": run.get("run_id") if isinstance(run, dict) else None,
        "steps": len(steps),
        "tool_calls": len(tool_calls),
        "total_latency_ms": total_latency,
        "avg_latency_ms": round(total_latency / len(tool_calls), 1) if tool_calls else 0.0,
    }


def audit_run(run, max_repeats=3):
    """Full audit: schema, loops, approval gates, and a 0-100 trust score."""
    problems = validate_run(run)
    loops = detect_loops(run, max_repeats)
    gates = approval_gate_report(run)
    score = 100.0
    score -= 15 * min(len(problems), 3)
    score -= 20 * min(len(loops), 2)
    score -= 25 * min(len(gates["violations"]), 2)
    return {
        "summary": run_summary(run),
        "schema_problems": problems,
        "loops": loops,
        "approval_violations": gates["violations"],
        "trust_score": max(score, 0.0),
    }
