# Приёмка миграции на BGE-M3

## Контекст для ассистента

Базовый код — `9b1c11d427984a6a663382f3e8324478d20aac21`. Сравнение выполнено в Docker Linux ARM64 на одном корпусе из 4 964 чанков. SHA-256 корпуса `db3b5a876a0aedc370e6ee1fa4af33f68069a984f5929a781bb5171cad1d1fa5` сверяется с SQLite перед замером. Каждый прогон использует штатный `prepare_answer`, последовательно отправляет вопросы после одного прогрева и измеряет задержку до готового контекста без вызова LLM.

| Вариант | Точные фрагменты | Все обязательные источники | p50, мс | p95, мс | Пик RSS процесса, МиБ |
|---|---:|---:|---:|---:|---:|
| `main`, Qwen 8B Q4 + FTS5 | 36/48 | 34/34 | 2 399 | 4 007 | 225,0 |

В 82 вопросах поровну RU и EN. Первые 48 проверяют наличие указанного фрагмента внутри контекста. Остальные 34 требуют все размеченные группы источников. Четыре дополнительных сценария передают явный ID статьи и проверяют границы области поиска и получение всех требуемых разделов. `main` прошёл 4/4 таких сценария.

У варианта без глобального BM25 остаётся внутристраничный FTS. Вариант без FTS5 работает с копией SQLite после удаления виртуальной таблицы и `VACUUM`. Точные названия и алиасы идут через штатный поиск по таблице `terms`. Для добора разделов используется уже рассчитанный вектор запроса. FAISS фильтрует язык и статью до ранжирования, затем первыми идут лучшие чанки разных разделов. RSS измерен отдельно для процесса подготовки контекста и включает загрузку SQLite и FAISS.

## Публичный поиск

Заморожены два независимых набора по 24 запроса RU/EN. В калибровке 12 тематических перефразировок и 12 нерелевантных запросов. Порог — первая сотая выше максимального cosine нерелевантной половины. В отложенной выборке проверяются точные термины, алиасы, аббревиатуры, перефразировки и пустая выдача на 12 нерелевантных запросах. Для положительного кейса ожидаемая запись должна попасть в первые пять результатов.

| Вариант | Релевантные в top-5 | Пустая выдача на нерелевантных | p50 HTTP, мс | p95 HTTP, мс |
|---|---:|---:|---:|---:|
| `main`, Qwen 8B Q4 + FTS5 | 11/12 | 2/12 | 1 916 | 4 583 |

## Слепые пары

Выбраны заранее 34 вопроса по 17 темам в двух языках. Это 12 вопросов с обязательными источниками, 8 вопросов OAE, 4 вопроса по статье и 10 кейсов с ожидаемым отказом. Оба варианта отвечают через `app.assistant.service.answer`, `deepseek-flash`, `temperature=0`, без thinking, с лимитом 768 токенов. Промпт и хеши зафиксированы в JSONL. Ранжирование пар не передаётся жюри. Места A и B определяет SHA-256 от фиксированной строки и ID вопроса. `deepseek-v4-pro` в отдельном запросе получает оба обезличенных ответа с цитированными фрагментами и одну и ту же рубрику. Скрипт проверяет покрытие обязательных источников, допустимые режимы, полноту и структуру ссылок по правилам репозитория.

## Воспроизведение

В контейнере с каждым из выпусков используйте соответствующий каталог данных и его индекс. Для базового запуска нужен подготовленный Qwen GGUF из `main`. Для BGE варианты гоняются с одинаковым новым индексом.

```bash
eval_dir=experiments/bge_m3_migration
docker exec "$app" mkdir -p /tmp/bge-migration-eval
docker cp "$eval_dir/." "$app:/tmp/bge-migration-eval"
docker exec -e PYTHONPATH=/app -e CATALOG_READ_ONLY=1 "$app" \
  python /tmp/bge-migration-eval/retrieval.py --variant production > production.json
docker exec -e PYTHONPATH=/app -e CATALOG_READ_ONLY=1 "$app" \
  python /tmp/bge-migration-eval/retrieval.py --variant no-global-bm25 --check-public > no-bm25.json
docker exec -e PYTHONPATH=/app -e CATALOG_READ_ONLY=1 "$app" \
  python /tmp/bge-migration-eval/retrieval.py --variant no-fts --check-public > no-fts.json
docker exec -e PYTHONPATH=/app "$app" \
  python /tmp/bge-migration-eval/public_search.py calibrate http://bge:8080/embeddings > cutoff.json
python "$eval_dir/public_search.py" api "$api_url" > public-search.json
```

Для отдельного сравнения реранкера повторите прогон `--variant production` с `BGE_RERANK=1` для модельного контейнера и процесса проверки. Для обеих выборок ответов используйте `DEEPSEEK_API_KEY` из окружения.

```bash
docker exec -e PYTHONPATH=/app -e CATALOG_READ_ONLY=1 -e DEEPSEEK_API_KEY \
  -e ASSISTANT_PROVIDER=deepseek -e DEEPSEEK_MODEL=deepseek-flash \
  -e ASSISTANT_MAX_OUTPUT_TOKENS=768 "$app" \
  python /tmp/bge-migration-eval/answers.py capture > "$answers"

ASSISTANT_PROVIDER=deepseek DEEPSEEK_MODEL=deepseek-v4-pro ASSISTANT_MAX_OUTPUT_TOKENS=1536 \
  PYTHONPATH=. python "$eval_dir/answers.py" grade main-answers.jsonl bge-answers.jsonl > blind-results.json
```
