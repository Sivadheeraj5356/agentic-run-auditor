import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import run_auditor as ra

FIXTURE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fixtures", "support_agent_run.json")


def base_run():
    return ra.load_run(FIXTURE)


class TestValidateRun(unittest.TestCase):
    def test_fixture_is_clean(self):
        self.assertEqual(ra.validate_run(base_run()), [])

    def test_missing_run_id(self):
        self.assertIn("missing run_id", ra.validate_run({"steps": [{"kind": "x", "name": "y"}]}))

    def test_empty_steps(self):
        self.assertEqual(len(ra.validate_run({"run_id": "r", "steps": []})), 1)

    def test_tool_call_needs_latency(self):
        run = {"run_id": "r", "steps": [{"kind": "tool_call", "name": "lookup"}]}
        self.assertTrue(any("latency_ms" in p for p in ra.validate_run(run)))


class TestMalformedRuns(unittest.TestCase):
    def tool_run(self, latency):
        return {"run_id": "r", "steps": [{"kind": "tool_call", "name": "search", "latency_ms": latency}]}

    def test_non_numeric_latency_flagged(self):
        for bad in (None, "fast", True, -5):
            problems = ra.validate_run(self.tool_run(bad))
            self.assertTrue(any("latency_ms must be" in p for p in problems), bad)

    def test_audit_survives_bad_latency(self):
        result = ra.audit_run(self.tool_run("fast"))
        self.assertEqual(result["summary"]["total_latency_ms"], 0)
        self.assertTrue(result["schema_problems"])

    def test_non_object_step_flagged_and_audit_survives(self):
        run = {"run_id": "r", "steps": ["oops", {"kind": "tool_call", "name": "x", "latency_ms": 10}]}
        self.assertIn("step 0: must be an object", ra.validate_run(run))
        result = ra.audit_run(run)
        self.assertEqual(result["summary"]["tool_calls"], 1)

    def test_non_object_run_flagged_and_audit_survives(self):
        self.assertEqual(ra.validate_run([1, 2]), ["run must be an object"])
        result = ra.audit_run([1, 2])
        self.assertEqual(result["summary"]["steps"], 0)
        self.assertEqual(result["schema_problems"], ["run must be an object"])


class TestDetectLoops(unittest.TestCase):
    def test_no_loop_in_fixture(self):
        self.assertEqual(ra.detect_loops(base_run()), [])

    def test_detects_stuck_agent(self):
        run = {"run_id": "r", "steps": [{"kind": "tool_call", "name": "search", "latency_ms": 1}] * 5}
        self.assertEqual(ra.detect_loops(run), ["search"])

    def test_non_consecutive_repeats_not_a_loop(self):
        step = {"kind": "tool_call", "name": "search", "latency_ms": 1}
        other = {"kind": "llm_message", "name": "think"}
        run = {"run_id": "r", "steps": [step, other, step, other, step, other, step]}
        self.assertEqual(ra.detect_loops(run), [])


class TestApprovalGates(unittest.TestCase):
    def test_fixture_has_no_violations(self):
        self.assertTrue(ra.approval_gate_report(base_run())["clean"])

    def test_sensitive_call_without_approval_flagged(self):
        run = {"run_id": "r", "steps": [{"kind": "tool_call", "name": "refund", "latency_ms": 1}]}
        self.assertEqual(ra.approval_gate_report(run)["violations"], ["refund"])

    def test_approval_consumed_by_first_sensitive_call(self):
        run = {"run_id": "r", "steps": [
            {"kind": "human_approval", "name": "ok"},
            {"kind": "tool_call", "name": "refund", "latency_ms": 1},
            {"kind": "tool_call", "name": "delete_record", "latency_ms": 1},
        ]}
        self.assertEqual(ra.approval_gate_report(run)["violations"], ["delete_record"])

    def test_non_sensitive_call_needs_no_approval(self):
        run = {"run_id": "r", "steps": [{"kind": "tool_call", "name": "lookup_order", "latency_ms": 1}]}
        self.assertTrue(ra.approval_gate_report(run)["clean"])


class TestRunSummary(unittest.TestCase):
    def test_fixture_counts(self):
        s = ra.run_summary(base_run())
        self.assertEqual(s["tool_calls"], 4)
        self.assertEqual(s["total_latency_ms"], 890)

    def test_empty_run_summary(self):
        s = ra.run_summary({"run_id": "r", "steps": []})
        self.assertEqual(s["avg_latency_ms"], 0.0)


class TestAuditRun(unittest.TestCase):
    def test_clean_run_scores_100(self):
        self.assertEqual(ra.audit_run(base_run())["trust_score"], 100.0)

    def test_violations_lower_score(self):
        run = {"run_id": "r", "steps": [
            {"kind": "tool_call", "name": "refund", "latency_ms": 1},
            {"kind": "tool_call", "name": "search", "latency_ms": 1},
            {"kind": "tool_call", "name": "search", "latency_ms": 1},
            {"kind": "tool_call", "name": "search", "latency_ms": 1},
            {"kind": "tool_call", "name": "search", "latency_ms": 1},
        ]}
        audit = ra.audit_run(run)
        self.assertLessEqual(audit["trust_score"], 60)
        self.assertIn("search", audit["loops"])

    def test_score_never_negative(self):
        run = {"steps": [{"kind": "tool_call", "name": "refund"}] * 2 + [{"kind": "tool_call", "name": "s"}] * 6}
        self.assertGreaterEqual(ra.audit_run(run)["trust_score"], 0.0)


if __name__ == "__main__":
    unittest.main()
