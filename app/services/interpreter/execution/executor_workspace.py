"""Workspace, path, and artifact plumbing shared by the code-execution backends.

Extracted from the former task_executor_crewai.py: despite the historical
`_crewai_` prefixes, the only consumer of these helpers is the ACPX path.
Container-path helpers remain because artifacts may be reported with
/workspace-rooted paths.
"""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import List, Optional

from app.config import env_flags
from app.services.interpreter.execution.task_executor_crewai_models import (
    CrewAIArtifactSyncResult,
)

logger = logging.getLogger(__name__)


class TaskExecutorWorkspaceMixin:
    """Filesystem layout of the execution workspace and artifact syncing."""

    def _default_code_workspace_directory(self) -> str:
        try:
            data_path = str(Path(self.data_dir).resolve())
            output_path = str(Path(self.output_dir).resolve())
            common = os.path.commonpath([data_path, output_path])
            if common:
                return self._normalize_local_path_text(common)
        except Exception as exc:
            logger.debug("_default_code_workspace_directory: suppressed error: %s", exc)
        try:
            return self._normalize_local_path_text(str(Path(self.output_dir).resolve().parent))
        except Exception as exc:
            logger.debug("_default_code_workspace_directory: suppressed error: %s", exc)
            return self._normalize_local_path_text(str(self.output_dir))

    def _code_workspace_directory(self) -> str:
        raw = env_flags.crewai_code_workspace_directory(self._default_code_workspace_directory())
        return self._normalize_local_path_text(raw)

    def _workspace_path(self) -> Path:
        return Path(self._code_workspace_directory()).resolve()

    @staticmethod
    def _container_workspace_root() -> str:
        return "/workspace"

    def _workspace_output_path(self) -> Path:
        return Path(self.output_dir).resolve()

    def _workspace_results_path(self) -> Path:
        return (self._workspace_output_path() / "results").resolve()

    def _workspace_scripts_path(self) -> Path:
        return (self._workspace_output_path() / "scripts").resolve()

    def _path_within_workspace(self, path: Path) -> bool:
        try:
            path.resolve().relative_to(self._workspace_path())
            return True
        except Exception as exc:
            logger.debug("_path_within_workspace: suppressed error: %s", exc)
            return False

    def _host_to_container_path(self, path: Path) -> str:
        resolved = path.resolve()
        workspace_root = self._workspace_path()
        try:
            rel = resolved.relative_to(workspace_root)
            rel_text = rel.as_posix().lstrip("/")
            if not rel_text:
                return self._container_workspace_root()
            return f"{self._container_workspace_root()}/{rel_text}"
        except Exception as exc:
            logger.debug("_host_to_container_path: suppressed error: %s", exc)
            return self._normalize_local_path_text(str(resolved))

    def _container_to_host_path(self, raw_path: str) -> Optional[Path]:
        normalized = self._normalize_path_text(raw_path)
        if not normalized:
            return None
        prefix = f"{self._container_workspace_root()}/"
        if normalized == self._container_workspace_root():
            return self._workspace_path()
        if normalized.startswith(prefix):
            rel_text = normalized[len(prefix):].strip("/")
            return (self._workspace_path() / Path(rel_text)).resolve()
        return None

    def _host_to_workspace_relative_path(self, path: Path) -> str:
        try:
            rel = path.resolve().relative_to(self._workspace_path())
            text = rel.as_posix().lstrip("/")
            return text or "."
        except Exception as exc:
            logger.debug("_host_to_workspace_relative_path: suppressed error: %s", exc)
            return self._normalize_local_path_text(str(path))

    def _sanitize_workspace_prompt_text(self, text: str) -> str:
        raw = str(text or "")
        if not raw:
            return ""
        replacements: List[tuple[str, str]] = []
        workspace = self._workspace_path()
        for source in [
            self._workspace_results_path(),
            self._workspace_scripts_path(),
            self._workspace_output_path(),
            Path(self.data_dir).resolve(),
            workspace,
        ]:
            try:
                source_text = self._normalize_local_path_text(str(source.resolve()))
            except Exception:
                source_text = self._normalize_local_path_text(str(source))
            target_text = self._host_to_workspace_relative_path(Path(source_text))
            if source_text and target_text:
                replacements.append((source_text, target_text))
        replacements = sorted(set(replacements), key=lambda item: len(item[0]), reverse=True)
        sanitized = raw
        for source_text, target_text in replacements:
            sanitized = sanitized.replace(source_text, target_text)
        return sanitized

    def _workspace_output_relative_path(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self._workspace_output_path()).as_posix()
        except Exception as exc:
            logger.debug("_workspace_output_relative_path: suppressed error: %s", exc)
            return self._normalize_local_path_text(str(path))

    def _resolve_workspace_artifact_source(self, artifact_path: str) -> Optional[Path]:
        normalized = self._normalize_path_text(artifact_path)
        if not normalized:
            return None

        container_path = self._container_to_host_path(normalized)
        if container_path is not None:
            return container_path

        candidate = Path(normalized)
        if candidate.is_absolute():
            return candidate.resolve()

        workspace_root = self._workspace_path()
        output_root = self._workspace_output_path()
        stripped = normalized.lstrip("./")
        candidates = []
        output_name = output_root.name.strip()

        def _append_workspace_suffix_candidates(raw_text: str) -> None:
            for marker in ("results/", "scripts/"):
                index = raw_text.find(marker)
                if index < 0:
                    continue
                suffix = raw_text[index:]
                candidates.append((workspace_root / Path(suffix)).resolve())
                candidates.append((output_root / Path(suffix)).resolve())

        if stripped.startswith("results/") or stripped.startswith("scripts/"):
            candidates.append((output_root / Path(stripped)).resolve())
            candidates.append((workspace_root / Path(stripped)).resolve())
        if output_name and (
            stripped.startswith(f"{output_name}/results/")
            or stripped.startswith(f"{output_name}/scripts/")
        ):
            suffix = stripped[len(output_name) + 1 :]
            candidates.append((output_root / Path(suffix)).resolve())
            candidates.append((workspace_root / Path(suffix)).resolve())
        _append_workspace_suffix_candidates(stripped)
        if stripped.startswith("output/"):
            candidates.append((workspace_root / Path(stripped)).resolve())
        candidates.append((workspace_root / Path(stripped)).resolve())
        candidates.append((output_root / Path(stripped)).resolve())

        seen: set[str] = set()
        fallback: Optional[Path] = None
        for item in candidates:
            key = str(item).lower()
            if key in seen:
                continue
            seen.add(key)
            if fallback is None:
                fallback = item
            try:
                if item.exists() and item.is_file():
                    return item
            except Exception as exc:
                logger.debug("_append_workspace_suffix_candidates: suppressed error: %s", exc)
                continue
        return fallback

    def _sync_workspace_artifacts_to_output(self, artifacts: List[str]) -> CrewAIArtifactSyncResult:
        results_dir = self._workspace_results_path()
        scripts_dir = self._workspace_scripts_path()
        results_dir.mkdir(parents=True, exist_ok=True)
        scripts_dir.mkdir(parents=True, exist_ok=True)

        persisted: List[str] = []
        synced: List[str] = []
        missing: List[str] = []
        seen_targets: set[str] = set()
        for raw_artifact in artifacts:
            source_path = self._resolve_workspace_artifact_source(raw_artifact)
            if source_path is None or not source_path.exists() or not source_path.is_file():
                missing.append(self._normalize_path_text(raw_artifact))
                continue

            try:
                source_resolved = source_path.resolve()
            except Exception:
                source_resolved = source_path

            target_path = source_resolved
            if not self._path_within_workspace(source_resolved):
                target_path = (
                    scripts_dir / source_resolved.name
                    if source_resolved.suffix.lower() == ".py"
                    else results_dir / source_resolved.name
                )
            else:
                try:
                    rel_to_output = source_resolved.relative_to(self._workspace_output_path())
                    rel_parts = rel_to_output.parts
                    if not rel_parts or rel_parts[0] not in {"results", "scripts"}:
                        target_path = (
                            scripts_dir / source_resolved.name
                            if source_resolved.suffix.lower() == ".py"
                            else results_dir / source_resolved.name
                        )
                except Exception:
                    target_path = (
                        scripts_dir / source_resolved.name
                        if source_resolved.suffix.lower() == ".py"
                        else results_dir / source_resolved.name
                    )

            if source_resolved != target_path:
                target_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_resolved, target_path)
                synced.append(self._workspace_output_relative_path(target_path))

            target_key = str(target_path.resolve()).lower()
            if target_key in seen_targets:
                continue
            seen_targets.add(target_key)
            persisted.append(self._workspace_output_relative_path(target_path))

        return CrewAIArtifactSyncResult(
            persisted_artifacts=self._uniq_str_list(persisted),
            synced_artifacts=self._uniq_str_list(synced),
            missing_artifacts=self._uniq_str_list(missing),
        )
