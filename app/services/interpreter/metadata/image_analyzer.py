"""
Image analysis via OpenAI-compatible multimodal APIs.
"""
from __future__ import annotations

import base64
import mimetypes
from pathlib import Path
from typing import Optional

from openai import OpenAI

from app.config.executor_config import get_executor_settings
from app.config.runtime import get_runtime_config


def _normalize_openai_base_url(raw_url: Optional[str]) -> Optional[str]:
    if not raw_url:
        return None
    normalized = str(raw_url).strip().rstrip("/")
    lowered = normalized.lower()
    if lowered.endswith("/chat/completions"):
        normalized = normalized[: -len("/chat/completions")].rstrip("/")
    return normalized or None


class ImageAnalyzer:
    def __init__(
        self,
        api_key: Optional[str],
        base_url: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        if not api_key:
            raise ValueError("Qwen API key is required for image analysis")
        if not base_url:
            base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        if not model:
            model = "qwen-vl-plus"
        self._client = OpenAI(api_key=api_key, base_url=base_url)
        self._model = model

    @classmethod
    def from_qwen_config(cls, *, model: str = "qwen3.5-plus") -> "ImageAnalyzer":
        runtime = get_runtime_config()
        executor_settings = get_executor_settings()
        executor_provider = str(executor_settings.provider or "").strip().lower()
        api_key = (
            executor_settings.api_key
            if executor_provider == "qwen" and executor_settings.api_key
            else None
        ) or runtime.app.qwen_api_key
        api_url = (
            executor_settings.api_url
            if executor_provider == "qwen" and executor_settings.api_url
            else None
        ) or runtime.app.qwen_api_url
        return cls(
            api_key=api_key,
            base_url=_normalize_openai_base_url(api_url),
            model=model,
        )

    def analyze(self, image_path: Path, prompt: str = "Describe this image.") -> str:
        mime, _ = mimetypes.guess_type(str(image_path))
        if not mime:
            mime = "image/png"
        data = image_path.read_bytes()
        b64 = base64.b64encode(data).decode("ascii")
        data_url = f"data:{mime};base64,{b64}"

        completion = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_url}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        )
        return completion.choices[0].message.content or ""
