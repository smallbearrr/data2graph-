from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from crewai.tools import BaseTool
from pydantic import BaseModel, Field, PrivateAttr

logger = logging.getLogger(__name__)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[4]


def _build_acpx_subprocess_env() -> Dict[str, str]:
    env = dict(os.environ)
    root = _project_root()
    runtime_root = root / ".runtime"
    home_dir = runtime_root / "home"
    data_dir = runtime_root / "xdg"
    cache_dir = runtime_root / "cache"
    config_dir = home_dir / ".config"
    for path in (home_dir, data_dir, cache_dir, config_dir):
        path.mkdir(parents=True, exist_ok=True)
    env["HOME"] = str(home_dir)
    env["XDG_CONFIG_HOME"] = str(config_dir)
    env["XDG_DATA_HOME"] = str(data_dir)
    env["XDG_CACHE_HOME"] = str(cache_dir)

    path_entries = [
        root / ".venv" / "bin",
        root / ".runtime" / "npm" / "node_modules" / ".bin",
        root / ".runtime" / "bin",
        Path("/home/jovyan/.local/bin"),
    ]
    existing_path = env.get("PATH", "")
    prefix = os.pathsep.join(str(path) for path in path_entries if path.exists())
    env["PATH"] = f"{prefix}{os.pathsep}{existing_path}" if prefix else existing_path
    venv_dir = root / ".venv"
    if venv_dir.exists():
        env["VIRTUAL_ENV"] = str(venv_dir)
    return env


@dataclass
class ACPXInvocationResult:
    text: str
    agent: str
    command: List[str]
    exit_code: int
    stdout: str
    stderr: str
    stop_reason: Optional[str]
    session_id: Optional[str]
    event_count: int


class ACPXRunPromptInput(BaseModel):
    prompt: str = Field(..., description="Prompt passed to the remote ACPX executor.")
    timeout_sec: int = Field(..., ge=1, description="Soft timeout in seconds for the ACPX invocation.")
    task_title: str = Field(..., description="Human-readable task title for logs and tracing.")
    stage: str = Field(..., description="Execution stage name, for example analysis_executor.")
    cwd: str = Field(..., description="Repository or workspace directory used as ACPX working directory.")
    agent: str = Field(..., description="ACPX target agent name, for example codex or qwen.")
    model: Optional[str] = Field(default=None, description="Optional model override forwarded to ACPX.")
    allowed_tools: Optional[str] = Field(default=None, description="Optional ACPX tool allowlist.")
    max_turns: int = Field(default=24, ge=1, description="Maximum ACPX turns for this invocation.")


class ACPXRunPromptTool(BaseTool):
    name: str = "acpx_run_prompt"
    description: str = (
        "Invoke an external ACPX-backed coding agent inside the local repository workspace "
        "and return the raw structured transport result."
    )
    args_schema: type[BaseModel] = ACPXRunPromptInput

    def _run(  # type: ignore[override]
        self,
        prompt: str,
        timeout_sec: int,
        task_title: str,
        stage: str,
        cwd: str,
        agent: str,
        model: Optional[str] = None,
        allowed_tools: Optional[str] = None,
        max_turns: int = 24,
    ) -> Dict[str, Any]:
        env = _build_acpx_subprocess_env()
        acpx_path = shutil.which("acpx", path=env.get("PATH"))
        if not acpx_path:
            raise RuntimeError("ACPX backend requested but `acpx` was not found on PATH.")

        workspace_dir = str(Path(cwd).resolve())
        command: List[str] = [
            acpx_path,
            "--format",
            "json",
            "--json-strict",
            "--approve-all",
            "--cwd",
            workspace_dir,
            "--timeout",
            str(int(timeout_sec)),
            "--max-turns",
            str(max(1, int(max_turns))),
        ]
        if model:
            command.extend(["--model", str(model).strip()])
        if allowed_tools is not None:
            command.extend(["--allowed-tools", str(allowed_tools).strip()])
        command.extend([str(agent).strip(), "exec", prompt])

        logger.info(
            "[%s] ACPX tool invocation | stage=%s | agent=%s | timeout_sec=%s",
            task_title,
            stage,
            agent,
            timeout_sec,
        )

        try:
            completed = subprocess.run(
                command,
                cwd=workspace_dir,
                capture_output=True,
                text=True,
                timeout=max(int(timeout_sec) + 15, int(timeout_sec)),
                check=False,
                env=env,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(
                f"ACPX invocation timed out after {timeout_sec} seconds for stage={stage}"
            ) from exc
        except Exception as exc:
            raise RuntimeError(f"ACPX invocation failed for stage={stage}: {exc}") from exc

        stdout = str(completed.stdout or "")
        stderr = str(completed.stderr or "")
        session_id: Optional[str] = None
        stop_reason: Optional[str] = None
        event_count = 0
        chunks: List[str] = []
        for raw_line in stdout.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except Exception as exc:
                logger.debug("_run: suppressed error: %s", exc)
                continue
            event_count += 1
            if payload.get("id") == 1 and isinstance(payload.get("result"), dict):
                session_id = str(payload["result"].get("sessionId") or session_id or "").strip() or session_id
                continue
            if payload.get("id") == 2 and isinstance(payload.get("result"), dict):
                stop_reason = str(payload["result"].get("stopReason") or "").strip() or stop_reason
                continue
            if payload.get("method") != "session/update":
                continue
            params = payload.get("params") if isinstance(payload.get("params"), dict) else {}
            update = params.get("update") if isinstance(params, dict) else {}
            if not isinstance(update, dict):
                continue
            session_update = str(update.get("sessionUpdate") or "").strip()
            if session_update not in {"agent_message_chunk", "agent_message"}:
                continue
            content_payload = update.get("content")
            if content_payload is None:
                content_payload = update.get("message")
            chunks.extend(_extract_acpx_text_fragments(content_payload))

        invocation = ACPXInvocationResult(
            text="".join(chunks).strip(),
            agent=str(agent).strip(),
            command=command,
            exit_code=int(completed.returncode),
            stdout=stdout,
            stderr=stderr,
            stop_reason=stop_reason,
            session_id=session_id,
            event_count=event_count,
        )
        return {
            "text": invocation.text,
            "agent": invocation.agent,
            "command": list(invocation.command),
            "exit_code": invocation.exit_code,
            "stdout": invocation.stdout,
            "stderr": invocation.stderr,
            "stop_reason": invocation.stop_reason,
            "session_id": invocation.session_id,
            "event_count": invocation.event_count,
        }


class ACPXBoundNodeExecutionInput(BaseModel):
    feedback: str = Field(default="", description="Optional retry or correction feedback for the bound ACPX execution request.")


class ACPXBoundNodeExecutionTool(BaseTool):
    name: str = "acpx_bound_node_execution"
    description: str = (
        "Execute one preconfigured ACPX-backed node request and return its final structured JSON result."
    )
    args_schema: type[BaseModel] = ACPXBoundNodeExecutionInput
    result_as_answer: bool = True

    _runner: Any = PrivateAttr()

    def __init__(self, *, runner: Any, name: Optional[str] = None, description: Optional[str] = None) -> None:
        super().__init__(
            name=name or self.name,
            description=description or self.description,
            args_schema=ACPXBoundNodeExecutionInput,
            result_as_answer=True,
        )
        self._runner = runner

    def _run(self, feedback: str = "") -> str:  # type: ignore[override]
        return str(self._runner(str(feedback or "")) or "")


def _extract_acpx_text_fragments(payload: Any) -> List[str]:
    parts: List[str] = []

    def _walk(value: Any) -> None:
        if isinstance(value, dict):
            if value.get("type") == "text" and isinstance(value.get("text"), str):
                parts.append(value["text"])
                return
            for nested in value.values():
                _walk(nested)
            return
        if isinstance(value, list):
            for nested in value:
                _walk(nested)

    _walk(payload)
    return parts


def extract_last_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    text = str(raw_text or "")
    if not text.strip():
        return None

    in_string = False
    escape = False
    depth = 0
    start_index: Optional[int] = None
    last_payload: Optional[Dict[str, Any]] = None

    for index, ch in enumerate(text):
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            if depth == 0:
                start_index = index
            depth += 1
            continue
        if ch != "}":
            continue
        if depth == 0:
            continue
        depth -= 1
        if depth != 0 or start_index is None:
            continue
        candidate = text[start_index : index + 1].strip()
        start_index = None
        try:
            parsed = json.loads(candidate)
        except Exception as exc:
            logger.debug("extract_last_json_object: suppressed error: %s", exc)
            continue
        if isinstance(parsed, dict):
            last_payload = parsed

    return last_payload
