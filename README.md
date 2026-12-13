# Астрономический справочник и RAG

Самостоятельный FastAPI-сервис по [спецификации](SPEC.md): 501 термин Astro4Edu на английском и русском, исходные медиа, локализованные изображения, поиск FTS5 + FAISS и ответы LLM с проверяемыми ссылками на источники. Канонические записи лежат в `data/processed/`, исходные снимки — в `data/raw/`. Статусы редакторского ревью хранятся в записях.

## Запуск

```sh
docker compose up --build -d
curl http://127.0.0.1:8001/health
curl http://127.0.0.1:8001/docs
```

Compose поднимает BGE-M3 на Linux CPU в FP32. Первый запуск скачивает и проверяет 2,27 ГБ весов в volume `bge-models`. При повторном запуске используется кэш. BGE отвечает по адресу `http://bge:8080` внутри Compose; запросы извне идут через API приложения.

Чтобы подключить BGE v2-m3, запустите `BGE_RERANK=1 BGE_RERANK_TIMEOUT=60 docker compose up -d --force-recreate bge glossary-rag`. По умолчанию реранкер выключен; без переопределения `BGE_RERANK_TIMEOUT` равен 8 с. При сбое или таймауте остаётся базовый порядок результатов поиска. Реранкер меняет порядок кандидатов для ассистента; измеренные 33 с — p95 подготовки контекста при включённом реранкере, подробнее в [отчёте о миграции](experiments/bge_m3_migration/REPORT.md).

Чтобы настроить ассистента, скопируйте `.env.example` в `.env`, выберите `ASSISTANT_PROVIDER` и заполните ключ выбранного профиля; по умолчанию используется `deepseek` с `DEEPSEEK_API_KEY`. `ASSISTANT_DEADLINE` задаётся в секундах и должен быть меньше 150 секунд, срока аренды слота Redis. В локальных командах `DATA_DIR` может указывать на отдельный каталог данных.

При обычном старте Docker готовит SQLite в volume `catalog-db` до запуска Uvicorn. Процесс API читает готовую базу. При локальной разработке база по умолчанию создаётся в `data/glossary.db`. Путь можно переопределить через `CATALOG_DB_PATH`.

Для выпуска с фиксированной версией корпуса:

```sh
python -m scripts.catalog_release publish data/releases
python -m scripts.catalog_release verify data/releases/current
DATA_RELEASE=/app/data/releases/current docker compose up -d --build --force-recreate glossary-rag
```

Публикация проверяет происхождение FAISS, собирает SQLite, сверяет медиа и атомарно меняет ссылку `current`. Процесс закрепляет каталог выпуска на весь срок работы. Монтируйте директорию версий на каждый узел и запускайте экземпляры с одним идентификатором версии. Для чтения без Docker используйте `DATA_RELEASE=data/releases/current`.

Откатывайте конкретный образ API и его каталог данных вместе. Для отката через миграцию BGE используйте checkout `9b1c11d` с его `compose.yaml` и Qwen-индексом. Если применялся `DATA_RELEASE`, укажите прежний выпуск, созданный тем же checkout. В предыдущей конфигурации запуск Qwen выполняется с профилем `embeddings` и её прежним каталогом весов. Перед переводом трафика дождитесь `/ready` со статусом `semantic: ready` и проверьте `/api/v1/search` в RU/EN.

`/health` проверяет процесс. `/ready` отвечает 503, пока каталог, индекс и совместимое кодирование BGE не прошли фоновую проверку. Падение BGE меняет readiness после очередной проверки. Публичный поиск при недоступности BGE отвечает `503 search_unavailable` без `Retry-After`. При отказе Redis чтение и поиск сохраняют доступность, ассистент отвечает `503 rate_limit_unavailable` с `Retry-After`. Для точных названий и алиасов сохраняются совпадения FTS, другие лексические кандидаты проходят отбор по записи из семантической выдачи. `/metrics` включает счётчики запросов и ошибок эмбеддингов и реранкера.

### Провайдеры LLM

`ASSISTANT_PROVIDER` выбирает один профиль на запуск, по умолчанию — `deepseek`. Профили используют общий интерфейс, поэтому ключи, прокси и диагностика работают одинаково. Без ключа выбранного профиля чтение и поиск работают, а ассистент возвращает `503 assistant_unavailable`; конфигурация проверяется до получения слота LLM. Полный контракт — в [SPEC.md](SPEC.md#6-ассистент-llm).

| `ASSISTANT_PROVIDER` | Протокол и переменные |
| --- | --- |
| `deepseek` | Responses; `DEEPSEEK_API_KEY`, `DEEPSEEK_MODEL` (по умолчанию `deepseek-flash`), `DEEPSEEK_API_TYPE=openai_chat` для прежнего Chat Completions. Thinking выключен, бюджет 768 токенов. |
| `runpod` | Chat Completions; `RUNPOD_API_KEY`, `RUNPOD_ENDPOINT_ID`, `RUNPOD_MODEL`, `RUNPOD_THINKING`, `RUNPOD_REASONING_EFFORT`. |
| `ollama` | Ollama Cloud напрямую по HTTPS; `OLLAMA_API_KEY`, `OLLAMA_MODEL` (по умолчанию `glm-5.3-flash`), `OLLAMA_REASONING_EFFORT` (`low`), `OLLAMA_API_TYPE` (`openai_chat` или `ollama_chat` вместо Responses). Бюджет — 4096 токенов или `ASSISTANT_MAX_OUTPUT_TOKENS`. |
| `cloud_ru` | Chat Completions; `CLOUD_RU_API_KEY` и обязательный `CLOUD_RU_MODEL`. ID модели сверяется с `/v1/models` в живой проверке оператором. |
| `gigachat` | Прямой API Сбера с OAuth; `GIGACHAT_API_KEY`, обязательный `GIGACHAT_MODEL`, опциональный `GIGACHAT_CA_FILE` (в Docker — путь внутри контейнера). |
| `openrouter` | Chat Completions; `OPENROUTER_API_KEY`, обязательный `OPENROUTER_MODEL`, опциональный `OPENROUTER_ROUTE`. Заданный маршрут фиксируется без fallback и с обязательной поддержкой параметров. |
| `custom` | Ручной профиль; `CUSTOM_MODEL`, `CUSTOM_API_TYPE` и ровно один из `CUSTOM_ENDPOINT` или `CUSTOM_BASE_URL`. |

`CUSTOM_ENDPOINT` используется как точный URL, `CUSTOM_BASE_URL` получает путь протокола с учётом уже указанного `/v1` или `/api`. `CUSTOM_API_TYPE` принимает `openai_responses`, `openai_chat`, `anthropic_messages` или `ollama_chat`; `CUSTOM_AUTH_TYPE` — `bearer`, `x-api-key` или `none`. По умолчанию Anthropic использует `x-api-key`, остальные протоколы — Bearer при наличии ключа. `CUSTOM_HEADERS_JSON` и `CUSTOM_PARAMS_JSON` — JSON-объекты, а не строки; их поля не переопределяют модель, сообщения, бюджет, стриминг и авторизацию. JSON по умолчанию запрашивается промптом, нативный JSON или JSON Schema включается параметром выбранного API. `CUSTOM_MAX_OUTPUT_TOKENS` приоритетнее `ASSISTANT_MAX_OUTPUT_TOKENS`, `CUSTOM_TEMPERATURE` и `CUSTOM_READ_TIMEOUT` задают температуру и предел чтения.

Ответ Ollama Cloud принимается как чистый JSON или один Markdown-блок с JSON. При пустом тексте или синтаксической ошибке исходный запрос один раз повторяется с фиксированной инструкцией вернуть JSON, в пределах общего дедлайна и того же слота LLM; HTTP-ошибка, таймаут, обрезка и неверная схема повтора не запускают. При фактическом вызове модели в `diagnostics` появляются `provider` и `api_type`.

### Прокси LLM

`LLM_PROXY_URL` задаёт прокси для всех внешних LLM-вызовов; `DEEPSEEK_PROXY_URL`, `RUNPOD_PROXY_URL`, `OLLAMA_PROXY_URL`, `CLOUD_RU_PROXY_URL`, `GIGACHAT_PROXY_URL`, `OPENROUTER_PROXY_URL` и `CUSTOM_PROXY_URL` переопределяют его по профилю, а `direct` отключает прокси. Если стандартные `HTTP_PROXY`, `HTTPS_PROXY` и `NO_PROXY` уже заданы в среде процесса, транспорт их учитывает; явный LLM-прокси имеет приоритет. Поддерживаются HTTP, HTTPS и SOCKS5 с авторизацией в URL. Loopback-адреса идут напрямую, сбой явного прокси возвращает ошибку LLM без прямого подключения, а учётные данные не попадают в логи и ответы.

В Docker из macOS прокси на хосте доступен как `host.docker.internal`; в другой сети используйте hostname, разрешимый из контейнера. `GIGACHAT_CA_FILE` указывает на путь внутри контейнера; сертификат с хоста монтируется read-only, например `- ./certs:/certs:ro` и `GIGACHAT_CA_FILE=/certs/ca.pem`.

### Область доказательств и поиск ассистента

Открытая страница (`context.record_id`) влияет на ранжирование. Названия, ID и указание «только эта статья» ограничивают источники. Сервис учитывает несколько статей и явные исключения. Если запрошенная статья недоступна, переход к глоссарию требует явного разрешения.

Ассистент использует закреплённый BGE-M3, FAISS и чанкинг v3. Обычный бюджет контекста — восемь фрагментов и 8 500 символов с названиями и заголовками. В режиме `article` без привязки к записи допускается до 10 фрагментов и 12 500 символов. При сравнении нескольких статей с точными отрывками — до 12 фрагментов и 16 000 символов. [Проверка поиска и ответов](experiments/answer_quality/CONTEXTUAL.md). Режим `general` обращается сразу к модели. При отказе BGE публичные запросы с обязательным гибридным поиском возвращают `503 search_unavailable`.

API делает один содержательный вызов. Для офлайн-эксперимента G2 можно явно задать `retry_completeness=True`. Повтор использует тот же снимок свидетельств, дедлайн и слот. В диагностике ответа указана версия промпта. Рабочий промпт — `2026-11-25.5`. Экспериментальный `2026-12-12.1` сохранён для воспроизведения. [Контракт ассистента](SPEC.md#6-ассистент-llm)

## Структура проекта

[Карта архитектуры](docs/architecture.md) описывает границы подсистем и потоки данных.

- `app/main.py` связывает FastAPI с `app/runtime/`. Маршруты и схемы находятся в `app/api/`, HTTP middleware — в `app/middleware/`.
- `app/assistant/` выбирает режим, набирает доказательства, формирует промпты и проверяет источники. `app/llm/` обслуживает профили, протоколы, авторизацию, транспорт и ошибки провайдеров.
- `app/catalog/` читает SQLite, хранит контракт поисковых артефактов и объединяет кандидатов FTS5 и FAISS. Индекс и подтверждение BGE закрепляются за экземпляром API.
- `app/pipeline/` содержит подготовку записей, перевод, ревью целостности и чанкинг. `app/infra/` содержит настройки окружения, файловые операции и Redis-лимиты.
- `app/evaluation/` содержит общие операции оценки. `scripts/evaluation/` запускает проверки, а методики экспериментов хранятся в `experiments/`.
- `scripts/index/` собирает FAISS, `scripts/covers/` готовит обложки, `scripts/media/` обслуживает медиа, `scripts/translation_review/` ведёт этапы редакторской проверки.

## Данные и индекс

[Карта каталога `data/`](data/README.md) объясняет, где находятся источники, канонические записи, медиа, отчёты и локальные артефакты.

```sh
python3 -m app.importer --download-media
python3 -m app.translate
python3 -m app.audit
python3 -m app.storage
python3 -m app.chunks
```

Импорт и перевод возобновляемы. Проверка `app.audit` сверяет структуру, ссылки, тексты и файлы. `scripts/register_image_edits.py` обновляет `data/image_edits.json` и пути русских изображений в канонических записях; после него перестройте SQLite.

Для OAE Reviews импортируются 20 страниц тем и 23 PDF от OAE (19 обзоров, два методических комплекта, памятка и ответ на отзывы о воркшопе). Импорт PDF использует Poppler и Tesseract с английским языковым пакетом. Документы и темы доступны через `/api/v1/articles`, оригиналы лежат в `data/raw/reviews/`.

Для пересборки OAE Reviews из чистого клона установите зависимости из `requirements.txt` и выполните команды:

```sh
python -m pip install -r requirements-pdf.txt
python -m app.audit --reviews
python -m app.pipeline.review_exports
python -m app.chunks
python -m scripts.seed_embedding_cache data/index
```

Команды используют сохранённые тексты и изображения. Для проверки сборки в отдельной папке передайте `review_exports --output-dir /path/to/pdf`. Для пересборки одного выпуска передайте также `--glob 'oae-document-….json'`. Импорт источников запускается отдельно через `python -m app.pipeline.reviews --media`, извлечение иллюстраций для нового PDF — через `python -m app.pipeline.review_figures --glob 'oae-document-….json'`.

Оригиналы PDF выдаются через `GET /api/v1/articles/{article_id}/source.pdf`, русские издания — через `GET /api/v1/articles/{article_id}/translation.pdf`. Индекс строится по тексту страниц PDF, разделам тем и описаниям иллюстраций. Чанк хранит ID статьи и раздела или ID медиа, связанного с записью. BGE-M3 индексирует текст, а сами файлы доступны по ссылкам API.

`python3 -m app.importer --refresh` сохраняет новые версии API и HTML рядом со старыми снимками и повторно проверяет исходные медиа. При изменении изображения прежняя русская версия снимается с выдачи до повторной локализации. `--refresh --ids 1 2` обновляет указанные термины и проверяет общие медиа во всём корпусе. `--max-id N` проверяет диапазон от 1 до N без запроса полного списка. При ошибке загрузки канонические записи сохраняются, а проверенные снимки можно переиспользовать.

`data/index/` содержит готовый индекс BGE-M3 в FP32, построенный на Linux CPU. Для переиндексации после обновления чанков запустите BGE и дождитесь появления `"embedding":"ready"` в его внутреннем `/health`:

```sh
docker compose up --build -d bge
docker compose exec -T bge python -c "from urllib.request import urlopen; print(urlopen('http://127.0.0.1:8080/health').read().decode())"
docker compose run --rm --no-deps -u "$(id -u):$(id -g)" -v "$PWD/data/index:/work-index" glossary-rag python -m scripts.build_index /work-index
python -m scripts.index.verify data/index --require-current-chunking
```

Скрипт использует тот же BGE, что и публичный API. В манифесте фиксируются ревизия, FP32, CLS, L2, лимит токенов, версии библиотек и SHA-256 артефактов. Публикуйте `index.faiss`, `index-manifest.json` и `vector-map.json` вместе. Для повторной сборки кэш переиспользует векторы неизменённых чанков с совпадающим отпечатком кодирования.

Карта часовых поясов локализована из [векторного исходника Wikimedia Commons](https://commons.wikimedia.org/wiki/File:World_Time_Zones_Map.svg): 693 текстовые метки, словарь `data/media/localization/world_time_zones.json`. Исходный SVG лежит в `data/raw/world_time_zones_map_source.svg`. Для повторной сборки установите `rsvg-convert` и выполните команду.

```sh
python3 scripts/localize_timezone_svg.py data/raw/world_time_zones_map_source.svg data/media/localization/world_time_zones.json data/media/ru/media_jh312430Ry7.png
```

Оригинальный PNG Astro4Edu сохранён отдельно. Вектор обновлялся независимо от него и содержит дополнительные сведения о переходе на летнее время; различия зафиксированы в `data/image_edits.json`.

`python -m scripts.translation_audit recover` завершает прерванные канонические записи. Если внешняя правка расходится с обеими версиями, команда укажет ID операции и путь к намерению в `.canonical-conflicts/`. Сверьте там редакторскую, старую и подготовленную версии. Операции над другими файлами продолжаются. Выпуск требует согласованного корпуса.

## Проверка

`requirements.txt` содержит зависимости сервиса и команд импорта и индексации. `requirements-media.txt` добавляет OCR. `requirements-dev.txt` включает оба набора и BasedPyright.

Сравнения до миграции воспроизводятся в [историческом checkout с индексом Qwen](experiments/embedding_benchmark/README.md#запуск).

После правок в `requirements.in` обновите фиксированные версии для Python 3.12:

```sh
uv pip compile --universal --python-version 3.12 --no-annotate --output-file requirements.txt requirements.in
```

Для локальных команд используйте Python 3.12.

```sh
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
```

```sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m app.audit
.venv/bin/python -m scripts.illustrations verify --complete
```

Проверка типов использует Python 3.12 и режим `standard` в `pyrightconfig.json`. Та же конфигурация читается Pyright и BasedPyright.

```sh
.venv/bin/basedpyright
```

Тесты сгруппированы в `tests/api/`, `tests/assistant/`, `tests/catalog/` и `tests/pipeline/`. Из корня проекта можно запустить отдельную группу или файл.

```sh
.venv/bin/python -m unittest discover -s tests/assistant -t . -v
.venv/bin/python -m unittest tests.api.test_limits -v
```

GitHub Actions запускает тесты, BasedPyright, аудит данных и проверку Docker. Чистый клон содержит оригиналы и локализации, перечисленные в каталоге. CI сверяет наличие и SHA-256 медиа. OpenAPI доступен в `/openapi.json`, Swagger UI — в `/docs`.

### Оценка помощника

Для парных прогонов моделей используйте [Astronomy RAG Benchmark v1](experiments/gigachat4/README.md). Набор из 100 вопросов проверяет гибридный поиск, маршрутизацию, полноту, привязку цитат и точность фактов на одинаковых входах.

`python3 -m scripts.evaluate --retrieval-only --output /tmp/rag-retrieval.json` проверяет, попали ли нужные разделы в реальный набор доказательств. Для гибридной оценки с хоста запустите отдельный BGE на локальном порту:

```sh
docker compose run --rm --build --no-deps --publish 127.0.0.1:8082:8080 bge
```

Когда `curl -fsS http://127.0.0.1:8082/health` вернёт `"embedding":"ready"`, запустите оценку в другом терминале. Пример для набора точных цитат по 24 статьям OAE:

```sh
BGE_URL=http://127.0.0.1:8082 python -m scripts.evaluate --retrieval-only --require-search-mode hybrid \
  --suite data/eval/assistant/oae_passage_questions.json --output /tmp/rag-oae.json
```

Гибридная проверка в CI измеряет поиск и подготовленный контекст. [Результаты экспериментов](experiments/answer_quality/REPORT.md)

```sh
docker compose run -T --rm --no-deps \
  -v "$PWD/experiments:/app/experiments:ro" \
  glossary-rag python -m experiments.answer_quality.retrieval \
  --label ci --output /tmp/answer-quality.json --check
```

Оценка проверяет цитату в переданном помощнику тексте. В отчёте есть режим и результат по каждому вопросу, число совпадений и MRR. [Прогон v3 и сравнение моделей](data/eval/assistant/oae_v3_experiments.md). Основной eval — 50 полных запросов (25 RU, 25 EN), включая статьи, неполный ответ, отсутствие статьи и границы темы. Исторический отчёт лежит в `data/eval/assistant/report.json`.

Боевой прогон использует провайдера из окружения, а `--case` и `--limit` ограничивают число оплачиваемых вызовов. Записывайте отчёты кандидатов в разные файлы. CLI и бенчмарки используют тот же LLM-транспорт и правила прокси, но сохраняют свои профили и параметры; у Qwen4 маршрут Alibaba задаётся опцией `--qwen-route` (по умолчанию `alibaba`). При заданных тарифах eval считает оценку затрат всех завершённых кейсов на 1 000 прошедших рубрику. При отсутствии usage итоговая оценка затрат остаётся пустой. Проверки фактов по текстовым признакам требуют ручной сверки научной полноты на ответах из отчёта.

```sh
python3 -m scripts.evaluate --help
ASSISTANT_PROVIDER=runpod python3 -m scripts.evaluate --case partial-en --case explain-no-article-ru --output /tmp/rag-glm-pilot.json
ASSISTANT_PROVIDER=runpod RUNPOD_ENDPOINT_ID=qwen3-32b-awq \
  RUNPOD_MODEL=Qwen/Qwen3-32B-AWQ RUNPOD_THINKING=disabled \
  python3 -m scripts.evaluate --case partial-en --case explain-no-article-ru --output /tmp/rag-qwen-pilot.json
```

Для следующего этапа берите одинаковые диагностические кейсы `article-exoplanet-detection-en`, `explain-no-article-ru`, `general-1-ru`, `partial-en` и `scope-2-en`, затем расширьте до всех 50. Перед сравнением thinking в Qwen подтвердите поддержку параметра на Public Endpoint коротким вызовом. Снимите базу с thinking выключенным, затем включите его на сложных кейсах. Кандидата выбирайте по доле валидных ответов, критическим фактическим ошибкам, p95 и цене. При отсутствии URL/ключа для сторонней модели контракт адаптера проверяется HTTP-подменой, а тёплая/холодная задержка требует реального endpoint.


Если компактная модель проходит проверку фактов и ссылок, следующий кандидат — Qwen3‑4B‑Instruct‑2507 либо Qwen3.5‑4B на одном GPU RunPod. Сравнивайте thinking на причинных и составных вопросах при одинаковом пределе выходных токенов. Засчитывайте только завершённые и валидные ответы. Для включения reasoning ориентируйтесь на прирост полноты без критических ошибок и измеренный прирост p95.

`python3 -m scripts.smoke_http http://127.0.0.1:8001` проверяет контейнерный запуск с BGE и Redis без LLM-ключей. CI добавляет второй API на временном выпуске, локальный подменный LLM, конкурентную аренду Redis-слота и проверку восстановления обоих API после остановки BGE.

```sh
python3 -m unittest discover -s tests -v
basedpyright
ruff check app scripts experiments tests
ruff format --check app scripts experiments tests
python3 -m scripts.check_imports
python3 -m scripts.evaluate --retrieval-only --check --require-search-mode lexical --output /tmp/rag-retrieval.json
```

Команда `evaluate --retrieval-only --check` требует хотя бы один оцениваемый критерий в выбранных кейсах. Диагностический прогон без рубрики запускайте без `--check`.

## Ревью переводов и иллюстрации

Для OCR в `scripts.ocr_audit` и `scripts.register_image_edits` установите `requirements-media.txt` и Tesseract с языками `eng` и `rus`. Импорт обложек из Wikimedia также использует ImageMagick (`magick`).

Команды `review_translations`, `resolve_translation_review` и `apply_translation_resolutions` относятся к прежнему ревью кэша переводов. Текущий проход по каноническим записям выполняет `scripts.translation_audit`.

Для активных CLI с настройками окружения действует порядок `аргумент → окружение процесса → .env → значение по умолчанию`. Аудит переводов поддерживает `--data-dir`, `--env-file`, `--corpus`, `--review-model` и `--verify-model`. `DATA_DIR` указывает на корень отдельного рабочего корпуса. При переносе рабочего каталога сохраняйте журналы `eval/` и служебное намерение до завершения восстановления.

`python -m app.translate --data-dir /путь/к/корпусу` читает записи из `processed/terms` и обновляет кэш в `processed/.translation-cache.json` этого корпуса. Для запуска с другой конфигурацией используйте `--env-file`, для выбора профиля из реестра LLM используйте `--provider`. Аргумент `--dir` переопределяет каталог входных записей.

Верификатор возвращает ID и `proposal_sha256` из входного пакета. Для офлайн-ответов передайте оригинальные пакеты в том же порядке.

```sh
python3 -m scripts.translation_audit export-verify --out /tmp/verify
python3 -m scripts.translation_audit import-verify --model имя-модели \
  --requests /tmp/verify/verify-01.json --files /tmp/verify-result-01.json
python3 -m scripts.translation_audit recover
```

`recover` завершает прерванную запись канонических JSON и журнала. При конфликте команда сохраняет намерение с прежним и предложенным содержимым и сообщает ID записи. Если в сообщении указан файл `.canonical-swap`, сохраните его содержимое при сверке и переместите файл из рабочего пути обмена перед повтором. Ручное сохранение через атомарную замену файла поддерживается на Linux и macOS. Запись через уже открытый дескриптор требует общей файловой блокировки.


```sh
python3 -m scripts.translation_audit all --workers 8        # полный проход: сбор, ревью, проверка, применение, отчёт
python3 -m scripts.translation_audit report                 # пересобрать отчёт по каждому из 501 ID
python3 -m scripts.illustrations manifest                   # манифест иллюстраций для всех терминов
python3 -m scripts.wikimedia_covers discover --workers 2   # поиск свободных файлов Wikimedia по одному запросу
python3 -m scripts.wikimedia_covers astro-fallback          # готовые медиа Astro4Edu как запасной источник
python3 -m scripts.wikimedia_covers import --workers 2     # загрузка обложек и OCR
python3 -m scripts.wikimedia_covers curated                # вручную подобранные файлы Commons для омонимов
python3 -m scripts.wikimedia_covers related                # явные привязки к близким темам
python3 -m scripts.illustrations verify --complete          # 501 файл, атрибуция, хэши и размеры
python3 -m scripts.wikimedia_covers report                 # CSV и страница визуального просмотра по всем ID
```

Кэш кандидатов Wikimedia, ручной отбор и связанные замены находятся в `data/illustrations/selection/`. Отчёты импорта, `coverage.csv` и `review.html` для визуального просмотра находятся в `data/illustrations/reports/`. Статус `approved` выставляется только после редакторской проверки.

## Проверка полноты медиа при развёртывании

Часть исходных изображений Astro4Edu не хранится в Git; на чистом checkout
приложение может выдавать `404` для этих оригиналов. CI сообщает о таких
отсутствиях, но не требует скачивать весь корпус медиа на GitHub runner.

```sh
python -m scripts.media.check_paths --report /tmp/astronomy-media.json
python -m app.importer --media-only  # восстановить локальное повреждение по source_url
python -m scripts.media.check_paths --strict --verify-hashes
```

`--strict` предназначен для развёртывания с полным датасетом, а не для
минимального тестового checkout. Если исходник более недоступен или отличается
по SHA-256, импорт сообщит об этом и не будет принимать подменённый файл.
Проверка согласованности опубликованных FAISS-артефактов без загрузки весов BGE: `python -m scripts.index.verify data/index`.
Это **не** тест семантического качества: после изменения чанкинга или данных
перестройте индекс и проведите отдельную RU/EN оценку гибридного поиска с BGE-M3.

Кэш перевода теперь контекстно-зависимый: старые текстовые ключи
`.translation-cache.json` не используются для новых полей, чтобы одинаковые
английские слова в разных материалах не получали ошибочно общий перевод.

Запросы медиа без версии проверяют ETag. Поля `file_url_ru` и `file_url_en`
указывают версионные URL с SHA-256. Для CDN с API в роли origin включите
`locale` и `v` в ключ кэша и учитывайте заголовок `Cache-Control`.
