"""Локальная модель .gguf: сервер llama.cpp в соседнем контейнере."""

from pathlib import PurePosixPath
from typing import Any, Dict

import httpx

from src.core.config import settings
from src.core.logger import logger
from src.service.llm.errors import LLMError


class LocalClient:
    def __init__(self):
        self.base_url = settings.local_llm_url.rstrip("/")
        self.model = PurePosixPath(settings.local_model_file).name or "не выбрана"

    async def status(self) -> str | None:
        """Почему моделью нельзя пользоваться. None — всё готово."""
        if not settings.local_model_file:
            return "не задан LOCAL_MODEL_FILE в .env"
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                response = await client.get(f"{self.base_url}/health")
        except httpx.HTTPError:
            return "llama.cpp не отвечает, проверьте docker compose logs llm"
        if response.status_code == 503:
            return "модель ещё загружается, повторите через минуту"
        if response.status_code != 200:
            return "llama.cpp вернул ошибку, проверьте docker compose logs llm"
        return None

    async def generate(
        self, prompt: str, system: str | None = None, temperature: float = 0.1
    ) -> Dict[str, Any]:
        """Отправляет запрос модели и возвращает результат.

        Шаблон чата llama.cpp берёт из самого файла .gguf.
        """
        messages = [{"role": "user", "content": prompt}]
        if system:
            messages.insert(0, {"role": "system", "content": system})
        payload = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": settings.local_max_tokens,
        }
        try:
            async with httpx.AsyncClient(timeout=settings.local_timeout) as client:
                response = await client.post(f"{self.base_url}/v1/chat/completions", json=payload)
                response.raise_for_status()
        except httpx.HTTPError as exc:
            logger.error(f"llm.failed provider=local error={type(exc).__name__}: {exc}")
            raise LLMError(f"Локальная модель: {await self._explain(exc)}") from exc

        result = response.json()
        return {
            "response": result["choices"][0]["message"].get("content") or "",
            "model": self.model,
            "tokens_used": result.get("usage", {}).get("total_tokens", 0),
        }

    async def _explain(self, exc: httpx.HTTPError) -> str:
        if isinstance(exc, httpx.HTTPStatusError) and "context" in exc.response.text:
            return "фрагменты не поместились в контекст, уменьшите top_k или увеличьте LOCAL_N_CTX"
        if isinstance(exc, httpx.ReadTimeout):
            return "истекло время ожидания ответа"
        return await self.status() or "ошибка генерации, подробности в docker compose logs llm"

    async def close(self) -> None:
        """Соединение открывается на каждый запрос, закрывать нечего."""
