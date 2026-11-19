FROM python:3.13-slim

#Запуск cpp
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*
# Копируем uv из официального Docker-образа
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Рабочая папка внутри контейнера
WORKDIR /workspace

# Настройки Python
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Настройки uv
ENV UV_LINK_MODE=copy
ENV UV_PROJECT_ENVIRONMENT=/opt/venv

# Открываем терминал при запуске
CMD ["bash"]
