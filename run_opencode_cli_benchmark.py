from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from benchmark_cli_common import DATASETS, REPO_ROOT, SCRIPT_ROOT, TEST_DATA_ROOT, build_prompt, write_summary


RUN_ROOT = SCRIPT_ROOT / "opencode_cli_rerun"
OUTPUT_ROOT = RUN_ROOT / "opencode_cli_analysis_results"
LOG_ROOT = RUN_ROOT / "logs"
RUNTIME_ROOT = RUN_ROOT / "runtime"
GLOBAL_RUN_ROOT = SCRIPT_ROOT / "opencode_cli_rerun_global"
GLOBAL_OUTPUT_ROOT = GLOBAL_RUN_ROOT / "opencode_cli_analysis_results"
GLOBAL_LOG_ROOT = GLOBAL_RUN_ROOT / "logs"


def load_existing_rows(run_root: Path) -> list[dict[str, object]]:
    summary_path = run_root / "summary.json"
    if not summary_path.exists():
        return []
    try:
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    rows = payload.get("results")
    return list(rows) if isinstance(rows, list) else []


def upsert_row(rows: list[dict[str, object]], row: dict[str, object]) -> list[dict[str, object]]:
    dataset = str(row.get("dataset") or "")
    kept = [item for item in rows if str(item.get("dataset") or "") != dataset]
    kept.append(row)
    order = {name: idx for idx, name in enumerate(DATASETS)}
    kept.sort(key=lambda item: order.get(str(item.get("dataset") or ""), len(order)))
    return kept


def build_opencode_env() -> dict[str, str]:
    env = os.environ.copy()

    xdg_config_home = RUNTIME_ROOT / "xdg_config"
    xdg_data_home = RUNTIME_ROOT / "xdg_data"
    xdg_state_home = RUNTIME_ROOT / "xdg_state"
    home_dir = RUNTIME_ROOT / "home"

    for path in (xdg_config_home, xdg_data_home, xdg_state_home, home_dir):
        path.mkdir(parents=True, exist_ok=True)

    auth_path = xdg_data_home / "opencode" / "auth.json"
    auth_path.parent.mkdir(parents=True, exist_ok=True)

    dashscope_key = str(env.get("DASHSCOPE_API_KEY") or env.get("QWEN_API_KEY") or "").strip()
    openrouter_key = str(env.get("OPENROUTER_API_KEY") or "").strip()
    anthropic_like_key = str(env.get("ANTHROPIC_API_KEY") or "").strip()
    if not openrouter_key and anthropic_like_key.startswith("sk-or-"):
        openrouter_key = anthropic_like_key

    auth_payload = {
        "alibaba-cn": {
            "type": "api",
            "key": dashscope_key,
        }
    }
    auth_path.write_text(json.dumps(auth_payload, indent=2), encoding="utf-8")

    env.update(
        {
            "HOME": str(home_dir),
            "XDG_CONFIG_HOME": str(xdg_config_home),
            "XDG_DATA_HOME": str(xdg_data_home),
            "XDG_STATE_HOME": str(xdg_state_home),
        }
    )
    if openrouter_key:
        env["OPENROUTER_API_KEY"] = openrouter_key
    return env


def run_one(
    dataset: str,
    *,
    force: bool,
    timeout_sec: int,
    model: str | None,
    use_global_profile: bool,
) -> dict[str, object]:
    data_dir = TEST_DATA_ROOT / dataset
    run_root = GLOBAL_RUN_ROOT if use_global_profile else RUN_ROOT
    output_root = GLOBAL_OUTPUT_ROOT if use_global_profile else OUTPUT_ROOT
    log_root = GLOBAL_LOG_ROOT if use_global_profile else LOG_ROOT
    output_dir = output_root / dataset
    log_path = log_root / f"{dataset}.stdout.log"
    err_path = log_root / f"{dataset}.stderr.log"

    if not data_dir.exists():
        return {"dataset": dataset, "success": False, "status": "missing_data", "data_dir": str(data_dir)}

    report_path = output_dir / "report.md"
    if report_path.exists() and not force:
        return {
            "dataset": dataset,
            "success": True,
            "status": "skipped_existing",
            "report": str(report_path),
            "png_count": len(list(output_dir.glob("*.png"))),
        }

    if force and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)

    prompt = build_prompt(dataset, data_dir.resolve(), output_dir.resolve())
    command = [
        "opencode",
        "run",
        "--dir",
        str(REPO_ROOT),
        "--format",
        "default",
        "--dangerously-skip-permissions",
    ]
    if not use_global_profile:
        command.insert(2, "--pure")
    if model:
        command.extend(["--model", model])
    command.append(prompt)

    start = time.perf_counter()
    try:
        completed = subprocess.run(
            command,
            cwd=str(REPO_ROOT),
            env=None if use_global_profile else build_opencode_env(),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        status = "ok" if completed.returncode == 0 else "failed"
    except subprocess.TimeoutExpired as exc:
        completed = subprocess.CompletedProcess(
            args=command,
            returncode=124,
            stdout=exc.stdout or "",
            stderr=(exc.stderr or "") + f"\n[TIMEOUT] exceeded {timeout_sec}s\n",
        )
        status = "timeout"
    duration = round(time.perf_counter() - start, 2)

    log_path.write_text(str(completed.stdout or ""), encoding="utf-8")
    err_path.write_text(str(completed.stderr or ""), encoding="utf-8")

    png_count = len(list(output_dir.glob("*.png")))
    success = completed.returncode == 0 and report_path.exists()
    return {
        "dataset": dataset,
        "success": success,
        "status": status if success else ("missing_report" if status == "ok" else status),
        "duration_seconds": duration,
        "return_code": int(completed.returncode),
        "report": str(report_path) if report_path.exists() else "",
        "png_count": png_count,
        "output_dir": str(output_dir),
        "stdout_log": str(log_path),
        "stderr_log": str(err_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run direct OpenCode CLI benchmark baseline.")
    parser.add_argument("datasets", nargs="*", default=DATASETS)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--timeout-sec", type=int, default=3600)
    parser.add_argument("--model", default="")
    parser.add_argument(
        "--global-profile",
        action="store_true",
        help="Use the user's global OpenCode CLI profile instead of the isolated benchmark runtime profile.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_root = GLOBAL_RUN_ROOT if bool(args.global_profile) else RUN_ROOT
    output_root = GLOBAL_OUTPUT_ROOT if bool(args.global_profile) else OUTPUT_ROOT
    rows = load_existing_rows(run_root)
    current_run_rows = []
    for dataset in args.datasets:
        print(f"[opencode-cli-benchmark] start {dataset}", flush=True)
        row = run_one(
            dataset,
            force=bool(args.force),
            timeout_sec=int(args.timeout_sec),
            model=str(args.model).strip() or None,
            use_global_profile=bool(args.global_profile),
        )
        current_run_rows.append(row)
        rows = upsert_row(rows, row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        write_summary(run_root, output_root, rows)
    return 0 if all(row.get("success") is True for row in current_run_rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
