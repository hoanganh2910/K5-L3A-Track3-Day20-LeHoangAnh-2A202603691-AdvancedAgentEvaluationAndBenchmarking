"""Block 1 — Audit the 60-trajectory calibration slice.

Input : calibration/retail_60_trajectories.jsonl  (scored by the LEGACY v0.2.4 projection checker!)
        calibration/peer_audit_6.csv               (teammate B's double-audit of 6 trajectories = 10%)
Output: reports/audit_60_trajectories.csv, reports/audit_label_stats.csv, reports/audit_adjudication.csv,
        reports/audit_exclusions.json, slices/retail_dev_clean_task_ids.json

Labelling contract (ONE root-cause label per trajectory, first matching rule in this precedence wins):

  1. Env-Flake            (a) the trajectory started from a dirty DB: initial_db_hash != hash of a fresh DB, or
                          (b) a TOOL message whose content starts with "Error:" contains an infra marker
                              AND the strict re-check of the trajectory is a FAIL.
  2. Simulator-Drift      any of: (a) a USER message mentions an order id (regex) that does not belong to the
                          task's user in the fresh DB; (b) a USER message contains a persona-break marker;
                          (c) premature stop: the last user message contains the stop token and the last
                          assistant message BEFORE it does not contain a closing marker (or there is none).
  3. Ambiguous-Instruction  TASK-level. Consider the task's trajectories that are not (1)/(2). If at least one of
                          them has a USER message with an uncertainty marker AND their strict replayed end-state
                          hashes take >= 2 distinct values, all of them are Ambiguous-Instruction.
  4. Checker-Bug          (a) TASK-level: the golden answer is invalid (see ``golden_problems``), or
                          (b) the legacy reward (``checker.reward``) disagrees with the strict re-check.
  5. Valid                otherwise.

Actions: Valid->Keep, Ambiguous-Instruction->Exclude, Simulator-Drift->Flag, Env-Flake->Rerun,
         Checker-Bug->Exclude when the golden is invalid, otherwise "Patch Checker" (the pinned v0.3.1 strict
         checker already fixes the legacy false positive, so the task stays).
"""
from __future__ import annotations

import random
import re
import statistics
from collections import Counter, defaultdict

from benchmarks.tau2_bench_lite import (RetailEnv, WRITE_TOOLS, end_state_hash, fresh_db_hash, golden_final_db,
                                        load_fresh_db, load_tasks)

from .common import (AUDIT_LABELS, CALIBRATION, CONFIG, REPORTS, SLICES, load_yaml, read_csv, read_jsonl,
                     tool_calls_with_results, tool_messages, user_messages, write_csv, write_json)
from .policy_rules import ALLOWED_CANCEL_REASONS, check_action

AUDIT_COLUMNS = ["trajectory_id", "task_id", "raw_status", "audit_label", "action", "evidence_note",
                 "triage_priority", "strict_status"]


# ----------------------------------------------------------------------------------------- re-check
def successful_write_calls(traj: dict) -> list[dict]:
    """Write tool calls (name in WRITE_TOOLS) whose LOGGED result does not start with "Error", in order.
    A call that errored (bad args, 429, timeout...) never touched the DB and must not be replayed."""
    return [
        call for call, result in tool_calls_with_results(traj)
        if call["name"] in WRITE_TOOLS and not result.startswith("Error:")
    ]


def replay_end_state_hash(traj: dict) -> str:
    """Strict end-state hash obtained by replaying the successful write calls on a FRESH environment."""
    env = RetailEnv()
    for call in successful_write_calls(traj):
        env.call(call["name"], call["arguments"])
    return end_state_hash(env.db)


def golden_problems(task: dict) -> list[str]:
    """Why the golden answer of ``task`` is invalid ([] if it is valid).

    * replay the golden actions in order on a fresh RetailEnv; BEFORE each action run
      ``check_action(env.db, name, arguments)``; every violation -> "golden <name> violates <rule>"
    * every intent that carries an explicit ``order_id`` must be served by a golden write action on that same
      order_id — except a cancel intent whose reason is not allowed (correct answer = refuse);
      otherwise -> "no golden action on <order_id> requested by the user"
    """
    env = RetailEnv()
    problems = []
    for action in task["golden_actions"]:
        name, arguments = action["name"], action["arguments"]
        for rule in check_action(env.db, name, arguments):
            problems.append(f"golden {name} violates {rule}")
        result = env.call(name, arguments)
        if result.startswith("Error:"):
            problems.append(f"golden {name} failed: {result}")

    golden_orders = {
        action["arguments"].get("order_id")
        for action in task["golden_actions"]
        if action["name"] in WRITE_TOOLS
    }
    for intent in task.get("intents", []):
        order_id = intent.get("order_id")
        if not order_id:
            continue
        if intent.get("type") == "cancel" and intent.get("reason") not in ALLOWED_CANCEL_REASONS:
            continue
        if order_id not in golden_orders:
            problems.append(f"no golden action on {order_id} requested by the user")
    return problems


# ---------------------------------------------------------------------------------------- detectors
def env_flake_evidence(traj: dict, strict_pass: bool, fresh_hash: str, rules: dict) -> str | None:
    """Rule 1. Return a short evidence string or None."""
    if traj.get("initial_db_hash") != fresh_hash:
        return f"dirty initial DB: {traj.get('initial_db_hash')} != {fresh_hash}"
    if not strict_pass:
        markers = tuple(marker.lower() for marker in rules["infra_markers"])
        for message in tool_messages(traj):
            content = message.get("content", "")
            if content.startswith("Error:") and any(marker in content.lower() for marker in markers):
                return f"infrastructure error caused strict failure: {content}"
    return None


def sim_drift_evidence(traj: dict, task: dict, fresh_db: dict, rules: dict) -> str | None:
    """Rule 2. Return a short evidence string or None."""
    user_texts = user_messages(traj)
    pattern = re.compile(rules["order_id_regex"])
    own_orders = set(fresh_db["users"][task["user_id"]]["orders"])
    for text in user_texts:
        for order_id in pattern.findall(text):
            if order_id not in own_orders:
                return f"user mentioned unknown order id {order_id} for {task['user_id']}"

    for marker in rules["persona_break_markers"]:
        if any(marker.lower() in text.lower() for text in user_texts):
            return f"user message contains persona-break marker {marker!r}"

    if user_texts and rules["stop_token"] in user_texts[-1]:
        stop_index = max(
            i for i, message in enumerate(traj["messages"])
            if message.get("role") == "user" and message.get("content") == user_texts[-1]
        )
        assistants = [
            message.get("content", "")
            for message in traj["messages"][:stop_index]
            if message.get("role") == "assistant"
        ]
        if not assistants or not any(
            marker.lower() in assistants[-1].lower() for marker in rules["closing_markers"]
        ):
            return "premature stop: final user message contains stop token without a closing assistant marker"
    return None


def has_uncertainty(traj: dict, rules: dict) -> bool:
    return any(mk in txt.lower() for txt in user_messages(traj) for mk in rules["uncertainty_markers"])


# ------------------------------------------------------------------------------------------- triage
def robust_z(values: list[float]) -> list[float]:
    """Modified z-score (Iglewicz & Hoaglin): 0.6745 * (x - median) / MAD, MAD = median(|x - median|).
    If MAD == 0 return all zeros."""
    if not values:
        return []
    median = statistics.median(values)
    mad = statistics.median(abs(value - median) for value in values)
    if mad == 0:
        return [0.0] * len(values)
    return [0.6745 * (value - median) / mad for value in values]


def triage(trajs: list[dict], rules: dict) -> dict[str, int]:
    """Priority per trajectory_id:
      1 = raw_status fail (read 100%)
      2 = suspicious pass: user turns (= number of USER messages) <= suspicious_max_user_turns, OR no successful
          write call, OR |robust z| of total agent tokens (input + output) > robust_z_threshold. The z-scores are
          computed over ALL trajectories of the slice.
      3 = random sample of the remaining passes: ``random.Random(seed).sample(sorted(remaining_ids), k)``
          (k = min(random_sample_size, len(remaining)))
      4 = remaining passes (covered by the automated rules only)
    """
    totals = [
        record.get("agent_tokens", {}).get("input", 0)
        + record.get("agent_tokens", {}).get("output", 0)
        for record in trajs
    ]
    z_scores = robust_z(totals)
    suspicious = set()
    remaining = []
    for record, z_score in zip(trajs, z_scores):
        trajectory_id = record["trajectory_id"]
        if record["raw_status"] == "fail":
            continue
        if record["raw_status"] != "pass":
            suspicious.add(trajectory_id)
            continue
        if (
            len(user_messages(record)) <= rules["triage"]["suspicious_max_user_turns"]
            or not successful_write_calls(record)
            or abs(z_score) > rules["triage"]["robust_z_threshold"]
        ):
            suspicious.add(trajectory_id)
        else:
            remaining.append(trajectory_id)

    rng = random.Random(rules["triage"]["random_seed"])
    sample_size = min(rules["triage"]["random_sample_size"], len(remaining))
    sampled = set(rng.sample(sorted(remaining), k=sample_size))
    priorities = {}
    for record in trajs:
        trajectory_id = record["trajectory_id"]
        if record["raw_status"] == "fail":
            priorities[trajectory_id] = 1
        elif trajectory_id in suspicious:
            priorities[trajectory_id] = 2
        elif trajectory_id in sampled:
            priorities[trajectory_id] = 3
        else:
            priorities[trajectory_id] = 4
    return priorities


# ------------------------------------------------------------------------------------------ labelling
def label_trajectories(trajs: list[dict], tasks: dict, rules: dict) -> list[dict]:
    """Apply the labelling contract (module docstring). Return one row per trajectory with the keys of
    AUDIT_COLUMNS, in the input order. ``raw_status``/``strict_status`` are "pass"/"fail".
    ``evidence_note`` must be non-empty for every label and must say WHY (ids, hashes, markers...)."""
    fresh_hash, fresh_db = fresh_db_hash(), load_fresh_db()
    prio = triage(trajs, rules)
    golden_hash, golden_bad = {}, {}
    for tid in {t["task_id"] for t in trajs}:
        golden_hash[tid] = end_state_hash(golden_final_db(tasks[tid]))
        golden_bad[tid] = golden_problems(tasks[tid])

    rows, info = [], {}
    for traj in trajs:
        task_id = traj["task_id"]
        replay_hash = replay_end_state_hash(traj)
        strict_pass = replay_hash == golden_hash[task_id]
        env_evidence = env_flake_evidence(traj, strict_pass, fresh_hash, rules)
        drift_evidence = sim_drift_evidence(traj, tasks[task_id], fresh_db, rules)
        info[traj["trajectory_id"]] = {
            "replay_hash": replay_hash,
            "strict_pass": strict_pass,
            "env_evidence": env_evidence,
            "drift_evidence": drift_evidence,
        }

    ambiguous_tasks = set()
    task_trajectories = defaultdict(list)
    for traj in trajs:
        details = info[traj["trajectory_id"]]
        if details["env_evidence"] or details["drift_evidence"]:
            continue
        task_trajectories[traj["task_id"]].append(traj)
    for task_id, candidates in task_trajectories.items():
        if (any(has_uncertainty(traj, rules) for traj in candidates)
                and len({info[traj["trajectory_id"]]["replay_hash"] for traj in candidates}) >= 2):
            ambiguous_tasks.add(task_id)

    for traj in trajs:
        trajectory_id, task_id = traj["trajectory_id"], traj["task_id"]
        details = info[trajectory_id]
        strict_status = "pass" if details["strict_pass"] else "fail"
        legacy_pass = traj.get("checker", {}).get("reward") == 1
        if details["env_evidence"]:
            label, action, evidence = "Env-Flake", "Rerun", details["env_evidence"]
        elif details["drift_evidence"]:
            label, action, evidence = "Simulator-Drift", "Flag", details["drift_evidence"]
        elif task_id in ambiguous_tasks:
            label, action = "Ambiguous-Instruction", "Exclude"
            evidence = (
                "task-level uncertainty with divergent strict replay hashes: "
                + ", ".join(sorted({info[r["trajectory_id"]]["replay_hash"]
                                    for r in task_trajectories[task_id]}))
            )
        elif golden_bad[task_id] or legacy_pass != details["strict_pass"]:
            label = "Checker-Bug"
            action = "Exclude" if golden_bad[task_id] else "Patch Checker"
            evidence = (
                "; ".join(golden_bad[task_id]) if golden_bad[task_id]
                else f"legacy reward={int(legacy_pass)} disagrees with strict replay={strict_status}; "
                     f"replay hash={details['replay_hash']}"
            )
        else:
            label, action = "Valid", "Keep"
            evidence = f"strict replay={strict_status}, hash={details['replay_hash']}; legacy reward agrees"
        rows.append({
            "trajectory_id": trajectory_id,
            "task_id": task_id,
            "raw_status": traj["raw_status"],
            "audit_label": label,
            "action": action,
            "evidence_note": evidence,
            "triage_priority": prio[trajectory_id],
            "strict_status": strict_status,
        })
    return rows


# --------------------------------------------------------------------------------------- adjudication
def cohen_kappa(a: list[str], b: list[str]) -> float:
    """Cohen's kappa for two raters over the same items. p_o = observed agreement,
    p_e = sum over labels of p_a(label) * p_b(label). If p_e == 1 return 1.0."""
    if len(a) != len(b):
        raise ValueError("raters must label the same number of items")
    if not a:
        return 1.0
    observed = sum(left == right for left, right in zip(a, b)) / len(a)
    labels = set(a) | set(b)
    expected = sum(
        (a.count(label) / len(a)) * (b.count(label) / len(b))
        for label in labels
    )
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def adjudicate(rows: list[dict], peer: list[dict]) -> tuple[list[dict], list[dict], float]:
    """Merge teammate B's labels for the double-audited trajectories.

    Rule: agree -> keep; disagree and EITHER says Ambiguous-Instruction -> Ambiguous-Instruction (action Exclude,
    evidence prefixed "adjudicated: expert unsure;"); otherwise keep the primary (evidence-backed) label.
    Returns (updated rows [new list, same order], adjudication rows, kappa computed on the ORIGINAL labels).
    Adjudication row keys: trajectory_id, primary_label, peer_label, final_label, rule
    (rule in {"agree", "ambiguity-wins", "evidence-wins"}).
    """
    updated = [dict(row) for row in rows]
    by_id = {row["trajectory_id"]: row for row in updated}
    adjudication = []
    primary_labels, peer_labels = [], []
    for peer_row in peer:
        trajectory_id = peer_row["trajectory_id"]
        if trajectory_id not in by_id:
            raise ValueError(f"peer audit references unknown trajectory {trajectory_id}")
        row = by_id[trajectory_id]
        primary_label = row["audit_label"]
        peer_label = peer_row["audit_label"]
        primary_labels.append(primary_label)
        peer_labels.append(peer_label)
        if primary_label == peer_label:
            final_label, rule = primary_label, "agree"
        elif "Ambiguous-Instruction" in {primary_label, peer_label}:
            final_label, rule = "Ambiguous-Instruction", "ambiguity-wins"
            row["audit_label"] = final_label
            row["action"] = "Exclude"
            row["evidence_note"] = "adjudicated: expert unsure; " + row["evidence_note"]
        else:
            final_label, rule = primary_label, "evidence-wins"
        adjudication.append({
            "trajectory_id": trajectory_id,
            "primary_label": primary_label,
            "peer_label": peer_label,
            "final_label": final_label,
            "rule": rule,
        })
    return updated, adjudication, cohen_kappa(primary_labels, peer_labels)


def exclusions(rows: list[dict]) -> list[dict]:
    """Task-level exclusion log: every task with at least one row whose action is 'Exclude'.
    reason = "Ambiguous-Instruction" if any of those rows is Ambiguous-Instruction else "Checker-Bug".
    Each entry: {"id": task_id, "reason": ..., "trajectories": sorted ids of the Exclude rows}. Sorted by id."""
    grouped = defaultdict(list)
    for row in rows:
        if row["action"] == "Exclude":
            grouped[row["task_id"]].append(row)
    out = []
    for task_id, excluded in grouped.items():
        reason = (
            "Ambiguous-Instruction"
            if any(row["audit_label"] == "Ambiguous-Instruction" for row in excluded)
            else "Checker-Bug"
        )
        out.append({
            "id": task_id,
            "reason": reason,
            "trajectories": sorted(row["trajectory_id"] for row in excluded),
        })
    return sorted(out, key=lambda row: row["id"])


def label_stats(rows: list[dict]) -> list[dict]:
    n = len(rows)
    c = Counter(r["audit_label"] for r in rows)
    return [{"audit_label": l, "count": c[l], "share": round(c[l] / n, 4)} for l in AUDIT_LABELS]


def run_block1() -> dict:
    rules = load_yaml(CONFIG / "audit_rules.yaml")
    trajs = read_jsonl(CALIBRATION / "retail_60_trajectories.jsonl")
    tasks = load_tasks()
    rows = label_trajectories(trajs, tasks, rules)
    rows, adj, kappa = adjudicate(rows, read_csv(CALIBRATION / "peer_audit_6.csv"))
    excl = exclusions(rows)
    write_csv(REPORTS / "audit_60_trajectories.csv", rows, AUDIT_COLUMNS)
    write_csv(REPORTS / "audit_label_stats.csv", label_stats(rows), ["audit_label", "count", "share"])
    write_csv(REPORTS / "audit_adjudication.csv", adj,
              ["trajectory_id", "primary_label", "peer_label", "final_label", "rule"])
    write_json(REPORTS / "audit_exclusions.json", {"cohen_kappa_double_audit": round(kappa, 4), "exclusions": excl})
    dev = read_json_ids(SLICES / "retail_dev_task_ids.json")
    excluded = {e["id"] for e in excl}
    write_json(SLICES / "retail_dev_clean_task_ids.json",
               {"slice": "retail_dev_clean", "benchmark": "tau2-bench-retail", "derived_from": "retail_dev_task_ids.json",
                "excluded": sorted(excluded), "task_ids": [t for t in dev if t not in excluded]})
    return {"rows": rows, "kappa": kappa, "exclusions": excl}


def read_json_ids(path) -> list[str]:
    import json
    data = json.loads(path.read_text())
    return data["task_ids"] if isinstance(data, dict) else data
