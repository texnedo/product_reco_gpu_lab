#!/usr/bin/env python3
"""Run a sequential ESCI serving experiment using configured processes."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import yaml

from analyze_serving_diagnostics import (
    arm_report, client_report, compare, compare_clients, read_client_results, read_run,
)
from serving_diagnostics import fingerprint
from serving_workload import ServerUnavailable, query_texts, read_query_file, request_json, seeded_query_order


ROOT = Path(__file__).resolve().parents[1]
PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def mapping(value: Any, allowed: set[str] | None, name: str) -> dict:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{name} must be a mapping with string keys")
    if allowed is not None and (unknown := value.keys() - allowed):
        raise ValueError(f"{name} has unknown keys: {', '.join(sorted(unknown))}")
    return value


def slug(value: Any, name: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value):
        raise ValueError(f"{name} must contain letters, numbers, underscores, or hyphens")
    return value


def resolve(value: Any, context: dict) -> Any:
    if not isinstance(value, str):
        return value

    def lookup(name: str) -> Any:
        if name not in context:
            raise ValueError(f"Unknown or unset command placeholder {{{name}}}")
        return context[name]

    # Keep the type of a standalone placeholder for startup assertions.
    match = PLACEHOLDER.fullmatch(value)
    if match:
        return lookup(match[1])
    return PLACEHOLDER.sub(lambda match: str(lookup(match[1])), value)


def load_scenario(path: Path) -> dict:
    keys = {"schema_version", "name", "baseline", "commands", "parameters",
            "expected_startup", "workload", "arms"}
    scenario = mapping(yaml.safe_load(path.read_text(encoding="utf-8")), keys, "scenario")
    if type(scenario.get("schema_version")) is not int or scenario["schema_version"] != 1:
        raise ValueError("scenario.schema_version must be 1")
    name = slug(scenario.get("name"), "scenario.name")
    baseline = slug(scenario.get("baseline"), "scenario.baseline")
    shared_commands = mapping(scenario.get("commands", {}), {"server", "client"}, "commands")
    shared_parameters = mapping(scenario.get("parameters", {}), None, "parameters")
    shared_expected = mapping(scenario.get("expected_startup", {}), None, "expected_startup")
    workload = mapping(scenario.get("workload", {}), {"queries_file", "warmup_count", "seed"}, "workload")
    warmup = workload.get("warmup_count", 20)
    replay_seed = workload.get("seed", 10)
    if type(warmup) is not int or warmup < 0 or type(replay_seed) is not int:
        raise ValueError("workload requires a nonnegative integer warmup_count and an integer seed")
    queries_file = workload.get("queries_file")
    queries = None
    if queries_file is not None:
        if not isinstance(queries_file, str) or not queries_file.strip():
            raise ValueError("workload.queries_file must be a file path")
        queries_file = (path.parent / Path(queries_file).expanduser()).resolve()
        queries = read_query_file(queries_file)

    raw_arms = scenario.get("arms")
    if not isinstance(raw_arms, list) or not raw_arms:
        raise ValueError("scenario.arms must be a nonempty list")
    arms = {}
    for item in raw_arms:
        arm = mapping(item, {"name", "commands", "parameters", "expected_startup"}, "arm")
        arm_name = slug(arm.get("name"), "arm.name")
        if arm_name in arms:
            raise ValueError(f"Duplicate arm name: {arm_name}")
        commands = shared_commands | mapping(arm.get("commands", {}), {"server", "client"}, "arm.commands")
        for label in ("server", "client"):
            argv = commands.get(label)
            if not isinstance(argv, list) or not argv or any(not isinstance(arg, str) or not arg for arg in argv):
                raise ValueError(f"{arm_name}.commands.{label} must be a nonempty list of argument strings")
        parameters = shared_parameters | mapping(arm.get("parameters", {}), None, "arm.parameters")
        if any(type(value) not in (str, int, float, bool) for value in parameters.values()):
            raise ValueError(f"{arm_name}.parameters must contain scalar values")
        expected = shared_expected | mapping(arm.get("expected_startup", {}), None, "arm.expected_startup")
        arms[arm_name] = {"commands": commands, "parameters": parameters, "expected_startup": expected}
    if baseline not in arms:
        raise ValueError(f"Baseline arm {baseline!r} is missing")
    return {
        "name": name, "baseline": baseline, "arms": arms, "queries": queries,
        "queries_file": str(queries_file) if queries_file is not None else None,
        "warmup_count": warmup, "replay_seed": replay_seed,
    }


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def prepare_arm(args: argparse.Namespace, arm: dict, folder: Path) -> dict:
    environment_paths = {
        key: str(Path(os.environ[key]).expanduser().resolve())
        for key in ("DATA_DIR", "MODEL_DIR") if os.environ.get(key)
    }
    context = arm["parameters"] | environment_paths | {
        "python": sys.executable, "port": args.port, "base_url": f"http://127.0.0.1:{args.port}",
        "scenario_dir": str(args.scenario.resolve().parent),
        "arm_dir": str(folder), "server_jsonl": str(folder / "server.jsonl"),
    }
    commands = {
        "server": [str(resolve(arg, context)) for arg in arm["commands"]["server"]],
    }
    for phase, query_name in (("warmup", "warmup-queries.json"), ("client", "queries.json")):
        phase_context = context | {
            "queries_file": str(folder / query_name), "output_jsonl": str(folder / f"{phase}.jsonl"),
        }
        commands[phase] = [str(resolve(arg, phase_context)) for arg in arm["commands"]["client"]]
    return {
        "commands": commands, "parameters": arm["parameters"],
        "expected_startup": {key: resolve(value, context) for key, value in arm["expected_startup"].items()},
        "base_url": context["base_url"],
    }


@contextmanager
def owned_process(command: list[str], console: Path):
    with console.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        try:
            yield process
        finally:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait(timeout=5)


def wait_for_queries(process: subprocess.Popen, base_url: str, timeout: float) -> list[str]:
    deadline = time.perf_counter() + timeout
    while (remaining := deadline - time.perf_counter()) > 0:
        if process.poll() is not None:
            raise RuntimeError(f"Server exited with status {process.returncode}; see server.log")
        try:
            queries = query_texts(request_json("GET", f"{base_url}/queries", min(2, remaining)))
            if queries:
                return queries
        except ServerUnavailable:
            pass
        time.sleep(min(0.5, max(0, deadline - time.perf_counter())))
    raise TimeoutError("Startup deadline expired; see server.log")


def run_client(
    args: argparse.Namespace, command: list[str], folder: Path, phase: str, queries: list[str],
) -> tuple[dict, list[dict]]:
    started = utc_now()
    start_clock = time.perf_counter()
    console = folder / f"{phase}.log"
    with owned_process(command, console) as process:
        status = process.wait(timeout=args.replay_timeout_seconds)
        finished = utc_now()
        elapsed = time.perf_counter() - start_clock
        if status:
            raise RuntimeError(f"{phase} exited with status {status}; see {console}")
    records = read_client_results(folder / f"{phase}.jsonl", queries)
    return {"started_at": started, "finished_at": finished, **client_report(records, elapsed)}, records


def validate_server_results(startup: dict, events: list[dict], warmup: list[str], queries: list[str]) -> list[dict]:
    rows = [row for row in events if row["event"] == "rerank"]
    if any(row["event"] == "rank_error" for row in events) or [row["query"] for row in rows] != warmup + queries:
        raise RuntimeError("Server diagnostics do not match the scheduled replay")
    batch_cap = startup.get("batch_size", math.inf)
    token_cap = startup.get("max_length", math.inf)
    if any(
        not row["batch_shapes"] or any(
            not (1 <= size <= batch_cap and 1 <= width <= token_cap)
            for size, width in row["batch_shapes"]
        )
        for row in rows
    ):
        raise RuntimeError("Server diagnostics show forwards outside the batch or token limits")
    return rows[len(warmup):]


def run_arm(args: argparse.Namespace, scenario: dict, prepared: dict, folder: Path) -> tuple[dict, list, list | None]:
    manifest = {"status": "running", **prepared}
    commands = prepared["commands"]
    expected = prepared["expected_startup"]
    diagnostics = folder / "server.jsonl"
    folder.mkdir()
    write_json(folder / "manifest.json", manifest)
    try:
        with socket.socket() as probe:
            probe.settimeout(1)
            if probe.connect_ex(("127.0.0.1", args.port)) == 0:
                raise RuntimeError(f"Port {args.port} is already in use")
        with owned_process(commands["server"], folder / "server.log") as server:
            bank = wait_for_queries(server, prepared["base_url"], args.startup_timeout_seconds)
            manifest["loaded_query_count"] = len(bank)
            startup = None
            if diagnostics.exists() or expected:
                startup, _ = read_run(diagnostics, None)
                manifest["observed_startup"] = startup
                for field, value in expected.items():
                    if startup.get(field) != value:
                        raise RuntimeError(f"Server startup mismatch for {field}: expected {value!r}")
                if "loaded_query_count" in startup and startup["loaded_query_count"] != len(bank):
                    raise RuntimeError("Loaded query count disagrees with the startup record")
            queries = scenario["queries"]
            if queries is None:
                queries = seeded_query_order(bank, scenario["replay_seed"])
            if len(set(queries)) != len(queries):
                raise ValueError("The replay contains duplicate queries")
            missing = set(queries) - set(bank)
            if missing:
                raise ValueError(f"{len(missing)} workload queries are absent from this arm's bank")
            manifest["workload_sha256"] = fingerprint(queries)
            write_json(folder / "queries.json", queries)
            warmup = queries[: scenario["warmup_count"]]
            if warmup:
                write_json(folder / "warmup-queries.json", warmup)
                manifest["warmup"], _ = run_client(args, commands["warmup"], folder, "warmup", warmup)
            manifest["measurement"], records = run_client(args, commands["client"], folder, "client", queries)
            if server.poll() is not None:
                raise RuntimeError("Server exited during measurement; see server.log")
            measured_rows = None
            if startup is not None:
                _, events = read_run(diagnostics, startup["run_id"])
                measured_rows = validate_server_results(startup, events, warmup, queries)
                manifest["server_summary"] = arm_report(startup, measured_rows, measured_rows)
        manifest["status"] = "complete"
        return manifest, records, measured_rows
    except (Exception, KeyboardInterrupt) as exc:
        manifest.update(status="incomplete", error=str(exc) or type(exc).__name__)
        raise
    finally:
        write_json(folder / "manifest.json", manifest)


def run(args: argparse.Namespace) -> Path:
    path = args.scenario.resolve()
    scenario = load_scenario(path)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    changes = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
    root = args.output_dir.resolve() / f"{scenario['name']}-{uuid4().hex[:12]}"
    prepared = {name: prepare_arm(args, arm, root / name) for name, arm in scenario["arms"].items()}
    root.mkdir(parents=True)
    (root / "scenario.yaml").write_bytes(path.read_bytes())
    manifest = {
        "status": "running", "revision": revision, "working_tree_dirty": bool(changes),
        "started_at": utc_now(), "baseline": scenario["baseline"], "arms": list(prepared),
        "replay_seed": scenario["replay_seed"], "queries_file": scenario["queries_file"],
        "warmup_count": scenario["warmup_count"],
    }
    write_json(root / "manifest.json", manifest)
    print(f"Experiment artifacts: {root}", flush=True)
    try:
        completed = {}
        for name, settings in prepared.items():
            print(f"Running arm: {name}", flush=True)
            completed[name] = run_arm(args, scenario, settings, root / name)
        baseline, baseline_client, baseline_server = completed[scenario["baseline"]]
        comparisons = {}
        for name, (arm, client_rows, server_rows) in completed.items():
            if name == scenario["baseline"]:
                continue
            comparisons[name] = {
                "same_workload": baseline["workload_sha256"] == arm["workload_sha256"],
                "client": compare_clients(baseline_client, client_rows, baseline["measurement"], arm["measurement"]),
                "server": compare(baseline_server, server_rows)
                if baseline_server is not None and server_rows is not None else None,
            }
        write_json(root / "report.json", {
            "schema_version": 1,
            "baseline": scenario["baseline"],
            "arms": {name: data for name, (data, _, _) in completed.items()},
            "comparisons": comparisons,
        })
        manifest["status"] = "complete"
    except (Exception, KeyboardInterrupt) as exc:
        manifest.update(status="incomplete", error=str(exc) or type(exc).__name__)
        raise
    finally:
        manifest["finished_at"] = utc_now()
        write_json(root / "manifest.json", manifest)
    return root


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/serving/experiments")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--startup-timeout-seconds", type=float, default=300)
    parser.add_argument("--replay-timeout-seconds", type=float, default=21600)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    for value in (args.startup_timeout_seconds, args.replay_timeout_seconds):
        if not math.isfinite(value) or value <= 0:
            parser.error("Timeouts must be finite and positive")
    try:
        run(args)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError, yaml.YAMLError) as exc:
        parser.exit(1, f"{exc}\n")
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
