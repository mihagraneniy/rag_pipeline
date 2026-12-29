# rag_pipeline

Учебный RAG: документы → чанки → векторная БД → поиск → ответ LLM с источниками.
Всё работает локально в Docker, LLM — на выбор: локальная через llama.cpp или GigaChat API.

## Запуск

Нужны Docker и модель: файл `.gguf` или ключ GigaChat.

1. Скопируйте `.env.example` в `.env` и укажите папку с моделями в `MODELS_DIR`
   и файл внутри неё в `LOCAL_MODEL_FILE`. Для GigaChat — см. «Выбор модели».
2. Поднимите сервисы. Первая сборка долгая: скачивается torch.

   ```
   docker compose up -d --build
   ```

3. Загрузите базу знаний в Weaviate:

   ```
   docker compose exec api python -m src.cli index
   ```

API и Swagger: http://localhost:8000/docs
Состояние и число чанков в базе: http://localhost:8000/rag/health
Первый старт API занимает несколько минут: скачивается модель embeddings.

## Выбор модели

| Провайдер | Где работает | Что нужно |
|---|---|---|
| `local` | llama.cpp на этой машине, документы её не покидают | файл `.gguf` и `COMPOSE_PROFILES=local` в `.env` |
| `gigachat` | API Сбера | ключ и сертификат |

По умолчанию отвечает `LLM_PROVIDER` из `.env`. Для одного вопроса модель можно выбрать
полем `provider` в `/ask`. Что доступно и чего не хватает: http://localhost:8000/llm/providers

**С GigaChat вопрос и найденные фрагменты документов уходят на серверы Сбера.** Поиск и embeddings
всегда локальные. Если выбранная модель недоступна, `/ask` вернёт ошибку 503: сам на другую
модель сервис не переключается.

Как подключить GigaChat:

1. Получите ключ авторизации в личном кабинете https://developers.sber.ru/studio и впишите его
   в `.env`: `GIGACHAT_CREDENTIALS=...`. Файл `.env` в git не попадает.
2. Скачайте «Russian Trusted Root CA» с https://www.gosuslugi.ru/crt, положите в `certs/`
   и укажите имя файла в `GIGACHAT_CA_BUNDLE_FILE`.
3. Перезапустите API: `docker compose restart api`.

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
