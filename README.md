# rag_pipeline

Учебный RAG: документы → чанки → векторная БД → поиск → ответ LLM с источниками.
Всё работает локально в Docker, LLM запускается через Ollama.

## Запуск

Нужны Docker и модель в формате `.gguf`, путь к которой указан в `Modelfile`.

1. Скопируйте `.env.example` в `.env` и укажите в `MODELS_DIR` папку с моделями.
2. Поднимите сервисы. Первая сборка долгая: скачивается torch.

   ```
   docker compose up -d --build
   ```

3. Один раз создайте модель в Ollama:

   ```
   docker compose exec ollama ollama create qwen-rag -f /Modelfile
   ```

4. Один раз, пока код работает на Qdrant (до дня 3), создайте коллекцию.
   Без неё API не стартует.

   ```
   docker compose run --rm api python -c "from src.core.collection import create_collection; create_collection()"
   docker compose restart api
   ```

API и Swagger: http://localhost:8000/docs

## База знаний

`knowledge_base/` — 17 вымышленных документов: договоры, дополнительные соглашения,
протокол разногласий, NDA. Принимаются `.txt`, `.md`, `.pdf`, `.docx`.
Вопросы с ожидаемыми ответами: [docs/demo_questions.md](docs/demo_questions.md).

```
docker compose run --rm --no-deps api python -m src.cli load
docker compose run --rm --no-deps api python -m src.cli chunks --source ДС-3 -n 5
```

## Чанки

- Размер — до 400 токенов, overlap — до 100 (`CHUNK_SIZE`, `CHUNK_OVERLAP`).
- Режем по строкам: пункт договора не рвётся посередине. Слишком длинная строка делится
  по предложениям.
- Метаданные: `document_id`, `source_name`, `chunk_id`.

## Тесты

```
docker compose run --rm --no-deps api uv run --frozen --with pytest pytest -v
```

## План

- [x] День 1 — загрузка и очистка документов
- [x] День 2 — чанки
- [ ] День 3 — Weaviate вместо Qdrant, загрузка без дублей
- [ ] День 4 — поиск через Weaviate
- [ ] День 5 — ответ со ссылками на источники
- [ ] День 6 — порог релевантности
- [ ] День 7 — README и demo-ответы
