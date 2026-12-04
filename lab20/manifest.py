"""Block 3.4 — build, validate and freeze baseline_manifest.yaml (Gate 4)."""
from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

from .common import BENCH_DIR, CONFIG, HARNESS_DIR, ROOT, SLICES, load_yaml
from .preflight import (check_lockfile, sha256_file, tree_sha256, verify_checksums, verify_harness_pin,
                        verify_pin)

SHA1_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ICT = timezone(timedelta(hours=7))


def harness_commit_sha(path: Path = HARNESS_DIR) -> dict:
    """Commit SHA of the team harness.
    * inside a git work tree whose top level is this lab folder: ``git rev-parse HEAD`` + ``dirty`` =
      (``git status --porcelain -- <path>`` non-empty), source "git";
    * otherwise (e.g. a zip hand-out, or the lab unpacked inside some unrelated outer repository whose HEAD says
      nothing about this harness): sha1 of the tree_sha256 string of the harness folder, source "content-sha1",
      dirty False.
    Return {"sha": 40-hex, "source": ..., "dirty": bool}."""
    try:
        top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=path, capture_output=True, text=True,
                             check=True).stdout.strip()
        if Path(top).resolve() != ROOT.resolve():
            raise subprocess.CalledProcessError(1, "git")
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=path, capture_output=True,
                               text=True, check=True).stdout.strip() != ""
        if SHA1_RE.match(sha):
            return {"sha": sha, "source": "git", "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        pass
    return {"sha": hashlib.sha1(tree_sha256(path).encode()).hexdigest(), "source": "content-sha1", "dirty": False}


def compute_budget_cap(full_run_cost_usd: float, sprint_plan: dict) -> float:
    """Hard budget cap for N21-N23 = full_run_cost x (sum of sprint full_runs + regression_runs) x (1 + safety_margin),
    rounded UP to the next cent (beware float noise: round to 6 decimals before the ceiling)."""
    sprint_runs = sum(sprint["full_runs"] for sprint in sprint_plan["sprints"].values())
    run_count = sprint_runs + sprint_plan["regression_runs"]
    total = round(full_run_cost_usd * run_count * (1 + sprint_plan["safety_margin"]), 6)
    return math.ceil(total * 100) / 100


def build_manifest(team_name: str, baseline: dict, exclusions: list[dict], k: int, n_trials: int,
                   harness: str = "team", simulator: str = "ref", model: str = "team",
                   frozen_at: str | None = None) -> dict:
    """Assemble the manifest following the template in the lab guide (same keys, same order).

    * benchmark.repo_commit_sha  <- PIN.json commit_sha (only if the tree hash still matches PIN.json, else raise)
    * benchmark.task_ids_sha256  <- sha256 of the ORIGINAL slices/retail_dev_task_ids.json (must match SHA256SUMS)
    * benchmark.total_tasks      <- number of ids in that file; also add evaluated_tasks (after exclusions)
    * harness.git_commit_sha     <- harness_commit_sha() (the team's own commit) + sha_source + dirty
    * harness.release_sha / release_tree_match <- agent_harness/PIN.json and verify_harness_pin(HARNESS_DIR)
    * harness.system_prompt_sha256 <- sha256 of the prompt file of the harness used for the baseline
    * models.*                   <- SNAPSHOT ids (never aliases) + params from config/models.yaml
    * protocol.hard_budget_cap_usd_n21_n23 <- compute_budget_cap(baseline full_run_cost_usd, sprint_plan)
    * baseline_metrics           <- rounded: rates 4 d.p., USD 4 d.p., seconds 2 d.p.
    * environment                <- python version, requirements.lock sha256 and the INSTALLED versions
                                    (check_lockfile); refuse to build if the lockfile check fails
    """
    registry = load_yaml(CONFIG / "models.yaml")
    eval_config = load_yaml(CONFIG / "eval_config.yaml")
    guard = eval_config["guardrails"]
    pin = json.loads((BENCH_DIR / "PIN.json").read_text())
    rel = baseline["reliability"]
    econ = baseline["economics"]
    pin_check = verify_pin(BENCH_DIR)
    if not pin_check["ok"]:
        raise ValueError("benchmark tree does not match its pinned snapshot")
    lockfile = ROOT / "requirements.lock"
    lock_check = check_lockfile(lockfile)
    if not lock_check["ok"]:
        raise ValueError("requirements.lock does not match installed packages: "
                         + "; ".join(lock_check["mismatches"]))
    checksum_results = verify_checksums(SLICES / "SHA256SUMS")
    if not checksum_results.get("retail_dev_task_ids.json", False):
        raise ValueError("original retail task-id slice does not match SHA256SUMS")

    slice_path = SLICES / "retail_dev_task_ids.json"
    slice_data = json.loads(slice_path.read_text(encoding="utf-8"))
    task_ids = slice_data["task_ids"] if isinstance(slice_data, dict) else slice_data
    harness_pin = verify_harness_pin(HARNESS_DIR)
    harness_sha = harness_commit_sha()
    harness_config = registry["harnesses"][harness]
    prompt_path = ROOT / harness_config["system_prompt"]
    target_config = registry["targets"][model]
    simulator_config = registry["simulators"][simulator]
    sprint_plan = load_yaml(CONFIG / "sprint_plan.yaml")
    frozen_at = frozen_at or datetime.now(ICT).isoformat(timespec="seconds")

    return {
        "team_name": team_name,
        "frozen_at": frozen_at,
        "benchmark": {
            "name": "tau2-bench-retail",
            "repo_commit_sha": pin["commit_sha"],
            "tree_sha256": pin["tree_sha256"],
            "task_ids_sha256": sha256_file(slice_path),
            "total_tasks": len(task_ids),
            "evaluated_tasks": rel["N_tasks"],
            "audit_exclusions": exclusions,
        },
        "harness": {
            "git_commit_sha": harness_sha["sha"],
            "sha_source": harness_sha["source"],
            "dirty": harness_sha["dirty"],
            "release_sha": harness_pin["release_sha"],
            "release_tree_match": harness_pin["ok"],
            "system_prompt_sha256": sha256_file(prompt_path),
        },
        "models": {
            "target_model": target_config["snapshot"],
            "target_params": target_config["params"],
            "user_simulator": simulator_config["snapshot"],
            "simulator_params": simulator_config["params"],
        },
        "protocol": {
            "harness": harness,
            "simulator": simulator,
            "model": model,
            "k": k,
            "n_trials": n_trials,
            "seed": eval_config["seed"],
            "max_turns": guard["max_turns"],
            "max_retries": guard["max_retries"],
            "hard_budget_cap_usd_n21_n23": compute_budget_cap(
                econ["full_run_cost_usd"], sprint_plan
            ),
        },
        "baseline_metrics": {
            "pass_1": round(rel["pass_1"], 4),
            "pass_k": round(rel["pass_k"], 4),
            "ci_95_pass_1_wilson": [round(value, 4) for value in rel["pass_1_wilson_ci"]],
            "ci_95_pass_k": [round(value, 4) for value in rel["pass_k_bootstrap_ci"]],
            "cost_per_solved_task_usd": round(econ["cost_per_solved_task_usd"], 4),
            "latency_per_solved_task_sec": round(econ["latency_per_solved_task_sec"], 2),
            "p50_latency_sec": round(econ["p50_latency_sec"], 2),
            "p95_latency_sec": round(econ["p95_latency_sec"], 2),
            "eval_overhead_usd": round(econ["eval_overhead_usd"], 4),
            "full_run_cost_usd": round(econ["full_run_cost_usd"], 4),
        },
        "environment": {
            "python": lock_check["python"],
            "requirements_lock_sha256": sha256_file(lockfile),
            "installed_packages": lock_check["packages"],
        },
    }


def validate_manifest(m: dict) -> list[str]:
    """Gate 4 checks. Return problems (empty == OK):
      * team_name set and not a template placeholder (contains '<' or '>');
      * frozen_at parses as ISO-8601 WITH a timezone offset;
      * benchmark.repo_commit_sha and harness.git_commit_sha are 40 lowercase hex;
        benchmark.task_ids_sha256 and harness.system_prompt_sha256 are 64 lowercase hex;
      * models.target_model / models.user_simulator present and contain neither 'latest' nor 'preview';
      * protocol: 1 <= k <= n_trials (ints) and hard_budget_cap_usd_n21_n23 > 0;
      * baseline_metrics: pass_1, pass_k in [0, 1]; ci_95_pass_k = [lo, hi] with lo <= pass_k <= hi;
        cost/latency/overhead values >= 0;
      * every audit_exclusions entry has id and reason in {Ambiguous-Instruction, Checker-Bug}.
      * harness.dirty is not True: a manifest frozen from uncommitted harness changes is not reproducible.
    """
    problems = []
    if not isinstance(m, dict):
        return ["manifest must be a mapping"]

    def section(name):
        value = m.get(name)
        if not isinstance(value, dict):
            problems.append(f"missing or invalid {name} section")
            return {}
        return value

    team = m.get("team_name")
    if not isinstance(team, str) or not team.strip() or "<" in team or ">" in team:
        problems.append("team_name is missing or a template placeholder")
    frozen_at = m.get("frozen_at")
    try:
        parsed = datetime.fromisoformat(frozen_at.replace("Z", "+00:00")) if isinstance(frozen_at, str) else None
        if parsed is None or parsed.utcoffset() is None:
            problems.append("frozen_at must be ISO-8601 with a timezone offset")
    except ValueError:
        problems.append("frozen_at must be ISO-8601 with a timezone offset")

    benchmark = section("benchmark")
    harness = section("harness")
    models = section("models")
    protocol = section("protocol")
    metrics = section("baseline_metrics")

    for key, pattern, section_name, label in (
        ("repo_commit_sha", SHA1_RE, benchmark, "benchmark.repo_commit_sha"),
        ("task_ids_sha256", SHA256_RE, benchmark, "benchmark.task_ids_sha256"),
        ("git_commit_sha", SHA1_RE, harness, "harness.git_commit_sha"),
        ("system_prompt_sha256", SHA256_RE, harness, "harness.system_prompt_sha256"),
    ):
        value = section_name.get(key)
        if not isinstance(value, str) or not pattern.fullmatch(value):
            problems.append(f"{label} must be lowercase hex of length {pattern is SHA1_RE and 40 or 64}")

    for key in ("target_model", "user_simulator"):
        value = models.get(key)
        if not isinstance(value, str) or not value:
            problems.append(f"models.{key} is required")
        elif any(token in value.lower() for token in ("latest", "preview")):
            problems.append(f"models.{key} must be a pinned snapshot, not latest/preview")

    k, n_trials = protocol.get("k"), protocol.get("n_trials")
    if (not isinstance(k, int) or isinstance(k, bool) or not isinstance(n_trials, int)
            or isinstance(n_trials, bool) or not 1 <= k <= n_trials):
        problems.append("protocol.k and protocol.n_trials must be integers with 1 <= k <= n_trials")
    cap = protocol.get("hard_budget_cap_usd_n21_n23")
    if not isinstance(cap, (int, float)) or isinstance(cap, bool) or cap <= 0:
        problems.append("protocol.hard_budget_cap_usd_n21_n23 must be positive")

    for key in ("pass_1", "pass_k"):
        value = metrics.get(key)
        if (not isinstance(value, (int, float)) or isinstance(value, bool)
                or not math.isfinite(value) or not 0 <= value <= 1):
            problems.append(f"baseline_metrics.{key} must be between 0 and 1")
    ci = metrics.get("ci_95_pass_k")
    pass_k = metrics.get("pass_k")
    if (not isinstance(ci, list) or len(ci) != 2
            or any(not isinstance(value, (int, float)) or isinstance(value, bool)
                   or not math.isfinite(value) or not 0 <= value <= 1 for value in ci)
            or (isinstance(pass_k, (int, float)) and not isinstance(pass_k, bool)
                and not (ci[0] <= pass_k <= ci[1]))):
        problems.append("baseline_metrics.ci_95_pass_k must bracket pass_k")
    for key in (
        "cost_per_solved_task_usd", "latency_per_solved_task_sec", "p50_latency_sec",
        "p95_latency_sec", "eval_overhead_usd",
    ):
        value = metrics.get(key)
        required = key != "p50_latency_sec"
        if (required and key not in metrics) or (
            key in metrics and (
                not isinstance(value, (int, float)) or isinstance(value, bool)
                or not math.isfinite(value) or value < 0
            )
        ):
            problems.append(f"baseline_metrics.{key} must be non-negative")

    exclusions = benchmark.get("audit_exclusions", m.get("audit_exclusions", []))
    if not isinstance(exclusions, list):
        problems.append("audit_exclusions must be a list")
    else:
        for index, exclusion in enumerate(exclusions):
            if (not isinstance(exclusion, dict) or not exclusion.get("id")
                    or exclusion.get("reason") not in {"Ambiguous-Instruction", "Checker-Bug"}):
                problems.append(f"audit_exclusions[{index}] must have an id and a valid reason")
    if harness.get("dirty") is True:
        problems.append("harness.dirty must not be true")
    return problems


def write_manifest(m: dict, path: Path) -> None:
    problems = validate_manifest(m)
    if problems:
        raise ValueError("manifest invalid:\n - " + "\n - ".join(problems))
    path.write_text("# Frozen baseline contract — Milestone C-M1. Do NOT edit by hand after the freeze.\n"
                    + yaml.safe_dump(m, sort_keys=False, allow_unicode=True), encoding="utf-8")
