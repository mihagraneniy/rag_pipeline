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

4. Загрузите базу знаний в Weaviate:

   ```
   docker compose exec api python -m src.cli index
   ```

API и Swagger: http://localhost:8000/docs
Состояние и число чанков в базе: http://localhost:8000/rag/health
Первый старт API занимает несколько минут: скачивается модель embeddings.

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

## Weaviate

- Коллекция `DocumentChunk` создаётся сама при старте API или команде `index`.
- Embeddings считает `intfloat/multilingual-e5-small`, вектор строится от имени документа
  и текста чанка: номер и дата соглашения часто есть только в имени.
- `document_id` — имя файла. Повторная загрузка заменяет документ, дублей нет. Разные файлы
  с одинаковым именем заменят друг друга.
- После смены `EMBEDDING_MODEL` пересоздайте коллекцию. Команда удаляет из Weaviate всё,
  в том числе документы, загруженные через API:

  ```
  docker compose exec api python -m src.cli index --recreate
  ```

## Тесты

```
docker compose run --rm --no-deps api uv run --frozen --with pytest python -m pytest -v
```

## План

- [x] День 1 — загрузка и очистка документов
- [x] День 2 — чанки
- [x] День 3 — Weaviate вместо Qdrant, загрузка без дублей
- [ ] День 4 — поиск через Weaviate
- [ ] День 5 — ответ со ссылками на источники
- [ ] День 6 — порог релевантности
- [ ] День 7 — README и demo-ответы
