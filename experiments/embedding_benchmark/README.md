# Сравнение эмбеддингов

[Результаты первого прогона](RESULTS.md) · [Реранкеры на текущем пайплайне](CURRENT_RERANK.md)

Один снимок из 4 964 чанков. Разметка включает 48 вопросов с точными фрагментами OAE и 34 вопроса с обязательными источниками, поровну RU и EN. Скрипт проверяет контрольные суммы чанков, индекса и наборов вопросов. Проверка ответов LLM в этот прогон не входит.

| Вариант | Векторы | Вход модели |
|---|---:|---|
| Qwen3-Embedding-8B Q4_K_M | 4096 | Last-token pooling, текущие GGUF, FAISS и инструкция для запросов |
| EmbeddingGemma 2 BF16 GGUF, текстовый режим | 768 | Mean pooling, `QuestionAnswering` для запросов, заголовок, подзаголовок и текст чанка для документов |
| BGE-M3 dense | 1024 | CLS pooling, запрос без префикса, текущий `search_text` для чанка |
| FTS | — | Текущий лексический поиск SQLite |

Все векторы нормализуются по L2. В гибридном сравнении используются top‑40 семантических результатов после фильтра языка, RRF и штатная упаковка контекста. Общий прогон без порога сходства измеряет качество порядка результатов. Отдельный замер Qwen с порогом 0,55 показывает поведение текущей конфигурации. Для кандидатов порог допуска стоит калибровать на отдельной размеченной выборке с запросами без ответа.

JSON содержит по каждому вопросу ранги источников и точных фрагментов до RRF, после RRF и в контексте. Поле `index_sha256` фиксирует использованный индекс каждого эмбеддера, `source_index` содержит хеши манифеста, индекса и карты векторов исходного снимка Qwen. В `retrieval_code_sha256` записаны хеши исходников поиска, ограничения области и упаковки. В сводке есть Recall@10/40, средний обратный ранг по группам, покрытие в контексте и p50/p95. Таймер эмбеддинга измеряет один прогретый вызов. Для Qwen и Gemma он включает локальный HTTP, для BGE-M3 вызов выполняется внутри Python-процесса. `retrieval_ms` суммирует эмбеддинг, локальный поиск и упаковку для того же вопроса. Кодирование корпуса, размер FAISS и память процесса с BGE-M3 записываются отдельно.

## Запуск

Исторические команды выполняются в отдельном checkout исходного Qwen-индекса и кода поиска. Снимки предыдущих прогонов относятся к этому checkout.

```sh
git worktree add --detach ../astronomy-rag-qwen-benchmark 9b1c11d427984a6a663382f3e8324478d20aac21
cd ../astronomy-rag-qwen-benchmark
docker compose --profile embeddings run --rm model-fetch
```

Перенесите сохранённые результаты в этот checkout, если воспроизводите старый прогон по готовым выгрузкам. Для Gemma нужен llama.cpp с поддержкой `gemma-embedding2`. Проверенная сборка — [b13007](https://github.com/ggml-org/llama.cpp/releases/tag/b13007).

```sh
uv venv .benchmark-runs/embedding-models-venv
uv pip install --python .benchmark-runs/embedding-models-venv/bin/python \
  -r requirements.txt -r experiments/embedding_benchmark/requirements.txt
llama-server -m data/models/Qwen3-Embedding-8B-Q4_K_M.gguf \
  --alias Qwen/Qwen3-Embedding-8B-GGUF --embedding --pooling last \
  -c 4096 -b 4096 -ub 2048 -np 1 --host 127.0.0.1 --port 18735
```

В соседнем терминале выполнить три команды. Перед замером Qwen и после него скрипт сверяет `/props` сервера и контрольную сумму GGUF с манифестом индекса. Для проверки `--pooling last` он заново кодирует три документа и сверяет их с векторами FAISS с допуском на численную погрешность. Затем закрыть сервер Qwen перед замерами других моделей.

```sh
python_bin=.benchmark-runs/embedding-models-venv/bin/python
results=.benchmark-runs/embedding-models

"$python_bin" -m experiments.embedding_benchmark.run --model qwen \
  --qwen-url http://127.0.0.1:18735/v1/embeddings --output "$results/qwen.json"
"$python_bin" -m experiments.embedding_benchmark.run --model qwen \
  --qwen-url http://127.0.0.1:18735/v1/embeddings --min-score 0.55 \
  --output "$results/qwen-production-threshold.json"
"$python_bin" -m experiments.embedding_benchmark.run --model lexical --output "$results/lexical.json"
```

Для Gemma запустить сервер с закреплёнными текстовыми весами и mean pooling.

```sh
results=.benchmark-runs/embedding-models
gemma_file="$results/models/embeddinggemma-2-BF16.gguf"
mkdir -p "$results/models"
curl -fL 'https://huggingface.co/ggml-org/embeddinggemma-2-GGUF/resolve/6ea3e3a309d12a4779cfda98b8c19800d2d5da71/embeddinggemma-2-BF16.gguf' \
  -o "$gemma_file"
llama-server -m "$gemma_file" --alias ggml-org/embeddinggemma-2-GGUF \
  --embedding --pooling mean -c 8192 -b 4096 -ub 4096 -np 2 \
  --host 127.0.0.1 --port 18736
```

В соседнем терминале запустить замер Gemma. После завершения закрыть её сервер и запустить BGE-M3. Для CUDA указать `--device cuda`, для CPU — `--device cpu --dtype float32`.

```sh
python_bin=.benchmark-runs/embedding-models-venv/bin/python
results=.benchmark-runs/embedding-models

"$python_bin" -m experiments.embedding_benchmark.run --model gemma2 \
  --gemma-file "$results/models/embeddinggemma-2-BF16.gguf" --output "$results/gemma2.json"
"$python_bin" -m experiments.embedding_benchmark.run --model bge-m3 \
  --device mps --dtype bfloat16 --output "$results/bge-m3.json"
```

Кандидаты сохраняют свои FAISS-индексы рядом с отчётами. Повторный запуск с тем же путём и параметрами пересчитывает запросы и переиспользует проверенный индекс. Для Gemma и Qwen запускайте сервер и бенчмарк из одного каталога или передавайте серверу абсолютный путь к GGUF. Перед замером Gemma и после него скрипт проверяет SHA-256 весов и сравнивает два эмбеддинга с [эталоном mean pooling](gemma_mean_reference.json), полученным на llama.cpp b13007. При повторном использовании индекса он дополнительно сверяет настройки сервера и векторы из кеша. BGE-M3 проверяет CLS pooling в загруженной модели. PyTorch и FAISS работают в отдельных процессах из-за разных сборок OpenMP на macOS.

## Реранкеры

Для первого раунда зафиксировать один и тот же top‑20 кандидатов на уровне чанков. Сначала измерить, в скольких случаях нужный фрагмент вообще есть в top‑20. Затем сравнить его ранг, попадание в контекст и p95 добавочной задержки отдельно для RU и EN. Контрольный вариант сохраняет порядок поиска. Дальше прогнать слепую проверку ответов для лучшего варианта и контроля.

| Модель | Роль в сравнении |
|---|---|
| [gte-multilingual-reranker-base](https://huggingface.co/Alibaba-NLP/gte-multilingual-reranker-base) | Компактный многоязычный кандидат, 306M параметров |
| [bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | Многоязычный cross-encoder, 568M параметров |
| [Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) | Инструкционный кандидат. Оценивать через заданный авторами шаблон и оценки `yes`/`no` |
| [mmarco-mMiniLMv2-L12-H384-v1](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) | Исторический контроль из предыдущего слепого теста |

Карточки кандидатов на эмбеддинги. [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2), [BF16 GGUF](https://huggingface.co/ggml-org/embeddinggemma-2-GGUF), [BGE-M3](https://huggingface.co/BAAI/bge-m3).
