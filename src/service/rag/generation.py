
from typing import Any, Dict, List

from src.service.llm.service import LLMService


class RAGGeneration:
    """Генерация ответов на основе найденного контекста."""

    def __init__(self):
        self.llm_service = LLMService()

    async def generate(
        self,
        query: str,
        contexts: List[str],
        provider: str | None = None,
    ) -> Dict[str, Any]:
        """Формирует промпт и получает ответ от LLM."""

        context_text = "\n\n".join(
            f"[Фрагмент {i + 1}]\n{context}"
            for i, context in enumerate(contexts)
        )

        prompt = f"""
Ты — интеллектуальный помощник, работающий с документами.

Отвечай на русском языке.
Используй только информацию из предоставленного контекста.
Если ответа в контексте нет, честно сообщи об этом.
Не придумывай факты.

Контекст:
{context_text}

Вопрос пользователя:
{query}

Ответ:
"""

        result = await self.llm_service.generate(
            prompt=prompt,
            provider=provider,
        )

        return {
            "response": result["response"],
            "model": result["model"],
            "tokens_used": result["tokens_used"],
        }
