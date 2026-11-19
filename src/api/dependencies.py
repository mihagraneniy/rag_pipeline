
from src.service.llm.service import LLMService


def get_llm_service() -> LLMService:
    """Возвращает экземпляр LLMService."""
    return LLMService()
