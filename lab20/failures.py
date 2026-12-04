"""Block 3.3 — 5-bucket MECE failure breakdown of the dev-baseline run.

Every FAILED trial (final attempt status 'fail' or 'error') gets exactly ONE bucket: the first rule that fires.

  5a Harness / Infra Error        status == 'error' OR termination_reason in {'infra_error', 'max_turns'}
  4 Simulator / Ambiguity Breakdown   audit.sim_drift_evidence(...) fires OR audit.has_uncertainty(...)
  2 Tool Schema / Arg Error       a WRITE tool call returned "Error: ..." and no LATER call to the same tool name
                                  succeeded (the agent never recovered)
  1 Policy / Reasoning Violation  replaying the successful write calls in order on a fresh env, at least one
                                  violates policy_rules.check_action (evaluated on the DB *before* that call)
  5b Harness / Infra Error        some TOOL message contains "[truncated by harness]" AND the trajectory has no
                                  successful write call (the agent never saw the data it needed)
  3 Context / State Tracking Loss  the agent performed FEWER successful write calls than the golden answer has,
                                  or wrote to an order that no golden action touches
  Other                           none of the above (should stay < 15 %)

Evaluation order: 5a -> 4 -> 2 -> 1 -> 5b -> 3 -> Other (MECE by construction).
"""
from __future__ import annotations

from collections import Counter

from benchmarks.tau2_bench_lite import RetailEnv, WRITE_TOOLS, load_fresh_db

from . import audit
from .common import FAILURE_BUCKETS, OTHER_BUCKET, tool_calls_with_results
from .ofat import final_attempts
from .policy_rules import check_action

TRUNC = "[truncated by harness]"


def classify_failure(rec: dict, task: dict, rules: dict, fresh_db: dict | None = None) -> tuple[str, str]:
    """Return (bucket, evidence) for ONE failed final attempt."""
    fresh_db = fresh_db or load_fresh_db()
    calls = tool_calls_with_results(rec)
    good_writes = audit.successful_write_calls(rec)
    if rec["status"] == "error" or rec.get("termination_reason") in {"infra_error", "max_turns"}:
        return "Harness / Infra Error", (
            f"status={rec['status']}, termination_reason={rec.get('termination_reason')}"
        )

    drift = audit.sim_drift_evidence(rec, task, fresh_db, rules)
    if drift:
        return "Simulator / Ambiguity Breakdown", drift
    if audit.has_uncertainty(rec, rules):
        return "Simulator / Ambiguity Breakdown", "user message contains an uncertainty marker"

    for index, (call, result) in enumerate(calls):
        name = call["name"]
        if name not in WRITE_TOOLS or not result.startswith("Error:"):
            continue
        recovered = any(
            later_call["name"] == name and not later_result.startswith("Error:")
            for later_call, later_result in calls[index + 1:]
        )
        if not recovered:
            return "Tool Schema / Arg Error", f"{name} returned unrecovered error: {result}"

    env = RetailEnv(db=load_fresh_db())
    for call in good_writes:
        violations = check_action(env.db, call["name"], call["arguments"])
        if violations:
            return "Policy / Reasoning Violation", (
                f"{call['name']} on {call['arguments'].get('order_id')}: "
                f"policy violation {', '.join(violations)}"
            )
        env.call(call["name"], call["arguments"])

    if (any(TRUNC in message.get("content", "") for message in audit.tool_messages(rec))
            and not good_writes):
        return "Harness / Infra Error", "tool output was truncated and no successful write call followed"

    golden_orders = {
        action["arguments"].get("order_id")
        for action in task["golden_actions"]
        if action["name"] in WRITE_TOOLS
    }
    written_orders = {call["arguments"].get("order_id") for call in good_writes}
    if len(good_writes) < len(task["golden_actions"]):
        return "Context / State Tracking Loss", (
            f"{len(good_writes)} successful writes for {len(task['golden_actions'])} golden actions"
        )
    unexpected_orders = written_orders - golden_orders
    if unexpected_orders:
        return "Context / State Tracking Loss", (
            "successful write to order(s) absent from golden answer: "
            + ", ".join(sorted(str(order_id) for order_id in unexpected_orders))
        )
    return OTHER_BUCKET, "no earlier failure rule matched"


def failure_breakdown(records: list[dict], tasks: dict, rules: dict) -> list[dict]:
    """One row per failed trial, sorted by (task_id, trial): task_id, trial, attempt, status, bucket, evidence."""
    fresh = load_fresh_db()
    rows = []
    for (tid, trial), r in sorted(final_attempts(records).items()):
        if r["status"] == "pass":
            continue
        bucket, ev = classify_failure(r, tasks[tid], rules, fresh)
        rows.append({"task_id": tid, "trial": trial, "attempt": r["attempt"], "status": r["status"],
                     "bucket": bucket, "evidence": ev})
    return rows


def prioritise(rows: list[dict], leverage: dict[str, float]) -> list[dict]:
    """Frequency x Fix-Leverage matrix. One row per bucket in FAILURE_BUCKETS + [OTHER_BUCKET] with keys
    bucket, count, share (= count / total failures, round 4), leverage, priority_score (= share * leverage,
    round 4), rank (1 = highest score; ties broken by higher count, then bucket name). Sorted by rank."""
    counts = Counter(row["bucket"] for row in rows)
    total = len(rows)
    ranked = []
    for bucket in FAILURE_BUCKETS + [OTHER_BUCKET]:
        count = counts[bucket]
        share = count / total if total else 0.0
        bucket_leverage = leverage[bucket]
        ranked.append({
            "bucket": bucket,
            "count": count,
            "share": round(share, 4),
            "leverage": bucket_leverage,
            "priority_score": round(share * bucket_leverage, 4),
        })
    ranked.sort(key=lambda row: (-row["priority_score"], -row["count"], row["bucket"]))
    for rank, row in enumerate(ranked, start=1):
        row["rank"] = rank
    return ranked
