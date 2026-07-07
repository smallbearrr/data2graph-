"""
Core pipeline: LLM task decomposition -> analysis -> visualization -> report writing.
"""
from dataclasses import dataclass, field
from pathlib import Path
import sys
import os
from typing import Optional
from dotenv import load_dotenv

from app.services.crewai_flow import AppFlow
from app.services.interpreter.execution.plan_execute import PlanExecutorInterpreter
from app.services.pipeline_setup import initialize_runtime


@dataclass(frozen=True)
class AppConfig:
    plan_title: str = "Result Interpretation"
    data_dir: str = "new_data_dir"
    output_dir: str = "new_output_dir"
    llm_provider: str = "qwen"
    interpreter_type: str = "acpx"
    readme_filenames: list[str] = field(
        default_factory=lambda: ["README.md", "README.txt", "README.rst", "README"]
    )
    image_max_count: int = 5
    max_depth: int = 2


def run_report_only(
    cfg: AppConfig,
    *,
    plan_id: int,
    report_node_id: Optional[int] = None,
    force_rerun: bool = True,
) -> None:
    """Run only the report node(s) for an existing plan without rebuilding the plan."""
    load_dotenv()

    if cfg.image_max_count is not None:
        os.environ["IMAGE_MAX_COUNT"] = str(cfg.image_max_count)
    os.environ.setdefault("REPORT_PAPER_RESEARCH_ENABLED", "true")
    os.environ.setdefault("PLAN_EXECUTOR_SKIP_LLM_COMPRESSION", "true")
    os.environ.setdefault("OTEL_SDK_DISABLED", "true")
    os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
    mpl_dir = (Path(cfg.output_dir).resolve() / ".mpl").resolve()
    mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    initialize_runtime(output_dir=output_dir, reset_state=False)

    print("=" * 80)
    print("Report-only execution")
    print("=" * 80)
    print(f"Plan ID: {plan_id}")
    if report_node_id is not None:
        print(f"Target report node: {report_node_id}")
    print(f"Force rerun: {force_rerun}")
    print()

    try:
        plan_executor = PlanExecutorInterpreter(
            plan_id=plan_id,
            data_dir=cfg.data_dir,
            output_dir=str(output_dir),
            interpreter_type=cfg.interpreter_type,
            llm_provider=cfg.llm_provider,
            readme_filenames=cfg.readme_filenames,
        )
        exec_result = plan_executor.execute_report_only(
            report_node_id=report_node_id,
            force_rerun=force_rerun,
        )
    except Exception as e:
        print(f"ERROR: report-only execution failed: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)

    print()
    print("=" * 80)
    print("Report-only execution completed")
    print("=" * 80)
    print(f"OK: success: {exec_result.success}")
    print(f"  Total nodes: {exec_result.total_nodes}")
    print(f"  Completed nodes: {exec_result.completed_nodes}")
    print(f"  Failed nodes: {exec_result.failed_nodes}")
    print(f"  Skipped nodes: {exec_result.skipped_nodes}")
    if exec_result.report_path:
        print(f"  Analysis report path: {exec_result.report_path}")
    print(f"\nOutput directory: {output_dir}")


def run_app(cfg: AppConfig) -> None:
    load_dotenv()
    output_dir = Path(cfg.output_dir).resolve()
    os.environ.setdefault("PLAN_EXECUTOR_SKIP_LLM_COMPRESSION", "true")
    local_share = (output_dir / ".local" / "share").resolve()
    local_share.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("XDG_DATA_HOME", str(local_share))
    os.environ.setdefault("OTEL_SDK_DISABLED", "true")
    try:
        flow = AppFlow(cfg)
        flow_result = flow.kickoff()
    except Exception as e:
        print(f"ERROR: application flow failed: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)

    final_result = dict(flow_result or {})
    print()
    print("=" * 80)
    print("Application flow completed")
    print("=" * 80)
    print(f"OK: success: {bool(final_result.get('success'))}")
    print(f"  Plan ID: {final_result.get('plan_id')}")
    print(f"  Title: {final_result.get('plan_title')}")
    print(f"  Completed nodes: {final_result.get('completed_nodes')}")
    print(f"  Failed nodes: {final_result.get('failed_nodes')}")
    print(f"  Skipped nodes: {final_result.get('skipped_nodes')}")
    if final_result.get("report_path"):
        print(f"  Analysis report path: {final_result.get('report_path')}")
    print()
    print("Generated markdown artifacts:")
    print("-" * 80)
    for f in sorted(output_dir.glob("**/*.md")):
        size = f.stat().st_size / 1024
        rel_path = f.relative_to(output_dir)
        print(f"  OK {rel_path} ({size:.1f} KB)")

    print(f"\nOutput directory: {output_dir}")
    if not bool(final_result.get("success")):
        sys.exit(1)
