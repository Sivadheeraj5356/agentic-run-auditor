# agentic-run-auditor

Deterministic auditor for agentic AI application run logs, built as a working
demo for EY's Full Stack Developer - AI & Agentic Applications opening.

Tool-using LLM agents fail in ways ordinary web apps do not: they loop on a
tool, skip a human approval before a sensitive action, or burn latency on
retries. Given a structured run log, this package checks all of that before
the run is trusted in an enterprise workflow:

1. **Schema validation** (`validate_run`) - run ID, non-empty steps, required
   step fields, latency on every tool call.
2. **Loop detection** (`detect_loops`) - the same tool called too many times
   in a row means the agent is stuck.
3. **Approval gates** (`approval_gate_report`) - sensitive actions (refunds,
   payments, deletes, external email, access changes) must be preceded by a
   human approval, and one approval covers exactly one action.
4. **Run summary** (`run_summary`) - step counts and latency rollups.
5. **Trust score** (`audit_run`) - one 0-100 number combining all of the
   above for a release gate.

## Run

```bash
python -m unittest discover -s tests -v   # 16 tests
```

Fixture: `fixtures/support_agent_run.json` - a synthetic customer-support
agent run with a gated refund. No dependencies beyond the Python 3 standard
library. Built by Siva Dheeraj (github.com/Sivadheeraj5356) as
company-specific proof of work; fixture data is synthetic.
