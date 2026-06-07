#!/usr/bin/env python3
"""
结构化日志初始化

提供 JSON/普通 文本两种格式，默认 JSON，支持 LOG_LEVEL 与 LOG_FORMAT 环境变量控制。
"""
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict

from app.services.foundation.settings import get_settings


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:  # type: ignore[override]
        payload: Dict[str, Any] = {
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        # 附加 extra 字段（如有）
        for key, value in getattr(record, "__dict__", {}).items():
            if key in {
                "args",
                "msg",
                "levelno",
                "levelname",
                "name",
                "pathname",
                "filename",
                "module",
                "exc_info",
                "exc_text",
                "stack_info",
                "lineno",
                "funcName",
                "created",
                "msecs",
                "relativeCreated",
                "thread",
                "threadName",
                "processName",
                "process",
            }:
                continue
            if key.startswith("_"):
                continue
            payload[key] = value
        return json.dumps(payload, ensure_ascii=False)


def setup_logging() -> None:
    settings = get_settings()
    root = logging.getLogger()
    # 清理已有 handler，避免重复初始化
    for h in list(root.handlers):
        root.removeHandler(h)

    try:
        level_name = str(settings.log_level).upper()
    except Exception:
        level_name = "INFO"
    root.setLevel(getattr(logging, level_name, logging.INFO))
    handler = logging.StreamHandler(sys.stdout)

    try:
        fmt_name = str(settings.log_format).lower()
    except Exception:
        fmt_name = "json"
    if fmt_name == "json":
        handler.setFormatter(JsonFormatter())
    else:
        formatter = logging.Formatter(fmt="%(levelname)s %(name)s: %(message)s")
        handler.setFormatter(formatter)

    root.addHandler(handler)

    # Reduce noisy transport logs by default; can be overridden via env.
    # Examples: HTTPX_LOG_LEVEL=INFO / WARNING / ERROR
    httpx_level_name = str(os.getenv("HTTPX_LOG_LEVEL", "WARNING")).upper()
    httpx_level = getattr(logging, httpx_level_name, logging.WARNING)
    logging.getLogger("httpx").setLevel(httpx_level)
    logging.getLogger("httpcore").setLevel(httpx_level)

    # Optional file logging
    if settings.log_file:
        try:
            log_path = Path(settings.log_file)
            if log_path.parent:
                log_path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_path, encoding="utf-8")
            if fmt_name == "json":
                file_handler.setFormatter(JsonFormatter())
            else:
                formatter = logging.Formatter(fmt="%(levelname)s %(name)s: %(message)s")
                file_handler.setFormatter(formatter)
            root.addHandler(file_handler)
        except Exception as exc:
            logging.getLogger(__name__).warning(
                "Failed to initialize file logging at %s: %s",
                settings.log_file,
                exc,
            )
