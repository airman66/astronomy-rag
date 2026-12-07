# Astronomy RAG · DeepSeek Flash, GigaChat 4 и Qwen4

[Результаты эксперимента](REPORT.md)

## Официальные настройки

| API и модель | Полный прогон | Как задаётся thinking |
|---|---|---|
| DeepSeek API · `deepseek-flash` | `off`, `low`, `high`, `max` | `thinking.type: disabled` или `reasoning_effort`. По умолчанию `high`. Алиасы `minimal → low`, `medium/xhigh → high`, `ultra → max` не образуют новых режимов. |
| Cloud.ru · `GigaChat/GigaChat-4-708B-A41` | `default`, `instant`, `reasoning`, `none`, `low`, `medium`, `high` | Карточка весов задаёт Instant/Reasoning через `chat_template_kwargs.reasoning`. На Cloud.ru дополнительно проверены значения `reasoning_effort`. |
| OpenRouter → Alibaba · `qwen/qwen4-35b-a3b` | `default`, `off`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max` | `reasoning.enabled: false` для `off`, `reasoning.effort` для уровней. `low/high/xhigh` описаны для конкретной модели. `minimal/medium/max` приняты маршрутом Alibaba через общий API OpenRouter. |

- **DeepSeek.** Использовать текущий идентификатор `deepseek-flash`. JSON Mode требует явного указания JSON в сообщениях. `max_tokens` включает thinking. В thinking-режиме API игнорирует `temperature`; в прогоне она не задаётся. [Thinking Mode](https://api-docs.deepseek.com/guides/thinking_mode/) · [JSON Output](https://api-docs.deepseek.com/guides/json_mode/) · [Models & Pricing](https://api-docs.deepseek.com/quick_start/pricing/)
- **GigaChat 4.** В Cloud.ru передаются `temperature=0.5`, `top_p=0.95`, `presence_penalty=0` и `provider.sort=price` из запроса. Self-hosted сервер различает Instant и Reasoning. Cloud.ru принял `instant` и `none` и в пробах вернул поле рассуждений в обеих конфигурациях. `max`, `xhigh` и `minimal` получили HTTP 422. Названия профилей описывают параметры запроса. Различие бюджетов `low/medium/high` требует отдельного подтверждения. [Карточка команды GigaChat](https://huggingface.co/ai-sage/GigaChat4-708B-A41B) · [Cloud.ru Quickstart](https://cloud.ru/docs/foundation-models/ug/topics/quickstart) · [Спецификация Cloud.ru](https://cloud.ru/docs/foundation-models/ug/topics/api-ref__specs)
- **Qwen4.** В OpenRouter закреплён маршрут `alibaba` с `allow_fallbacks: false` и `require_parameters: true`. Включены все принятые профили, включая дополнительные строки общего API. Проба `effort=none` и профиль `enabled=false` оба вернули ноль токенов рассуждений. Профиль `max` измеряется отдельно от `xhigh`, поскольку соответствие бюджетов между ними провайдер не сообщил. Запрос задаёт `response_format.type=json_object`. Sampling остаётся на настройках API, чтобы сравнить переключение reasoning на одном маршруте. Карточка весов отдельно даёт рецепты self-hosted генерации с `temperature/top_p` 1.0/0.95 для thinking и 0.7/0.80 для instant. [Карточка Qwen Team](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [Alibaba Model Studio](https://www.alibabacloud.com/help/en/model-studio/qwen4-35b-a3b) · [Карточка OpenRouter](https://openrouter.ai/qwen/qwen4-35b-a3b) · [Reasoning Tokens](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens) · [Provider Routing](https://openrouter.ai/docs/guides/routing/provider-selection)

## Что сравнивается

Один снимок боевого RAG из `main` для всех профилей. Для повторов контекст тот же. Сравнение включает прежние 100 RU/EN вопросов Astronomy v1, 50 исходных, 50 полных, 4 задачи по статьям, 48 OAE-проверок точных фрагментов, 28 вопросов прежнего A/B и два повтора 14 спорных вопросов. Можно подключить прежний закрытый набор на 100 вопросов. Дословно одинаковые входы выполняются один раз на профиль при сохранении оценок обеих рубрик. Все ответы получены заново.

В запрос входят системный промпт и одинаковый JSON с вопросом и найденными фрагментами. Рубрика загружается на этапе аудита. Выходной лимит 8192 токена общий для всех. Время LLM включает запрос и сетевые повторы. Время сбора контекста записано в снимке.

Механическая оценка проверяет разбор схемы, режим и покрытие там, где они заданы, целостность ссылок и заданные источники. Для `full` и `article` используются прежние регулярные выражения проверки фактов. Источники с цитатой проверяются по тексту фактически переданного и указанного фрагмента. Фактическая точность, полнота объяснения и смысловая поддержка отдельного утверждения проверяются на слепой сверке. Пакеты сверки включают источники и рубрику, но скрывают модель и настройки.

Для закрытого набора в v1 `mode` и `coverage` считались диагностикой по рубрике, а `allowed_sources` проверяет `all(...)` по списку цитат: на пустом списке он возвращал `True`. Поэтому ответ с `coverage='insufficient'` при несовпавшем ожидаемом покрытии проходил, хотя `coverage` не входил в зачёт, а реально оценивались `allowed_sources`, целостность ссылок и `retrieved_ids`. Исторические цифры сохранены как есть под `legacy-v1`; ограничение прямо указано у результата. В текущей методике `coverage` входит в механический зачёт holdout, а `mode` остаётся диагностикой.

## Воспроизведение

Ключи `DEEPSEEK_API_KEY`, `CLOUD_RU_API_KEY` и `OPENROUTER_API_KEY` подхватываются из окружения или игнорируемого `.env`. Запустите [локальный BGE на порту 8082](../../README.md#оценка-помощника). Опубликованные результаты относятся к исторической методике **v1** на снимке `1700c6d` (Qwen3-Embedding 8B, 4096, schema 1) и включают агрегаты по закрытому набору. Ниже — отдельно новый BGE-прогон и отдельно офлайн-пересчёт v1.

### Новый прогон на текущем BGE

Снимок входов создаётся из текущей версии RAG. Provenance фиксирует `mechanical_schema_version: 2`, модель/ревизию/размерность энкодера, `rerank_enabled` и sha манифеста индекса; смена любого из них требует нового каталога выхода. `rerank_enabled` — поле provenance, его значение берётся из переменной окружения `BGE_RERANK`.

```sh
out=.benchmark-runs/qwen4-bge

BGE_URL=http://127.0.0.1:8082 \
  .venv/bin/python -m experiments.qwen4.suite --out "$out"

.venv/bin/python -m experiments.qwen4.run --out "$out"
.venv/bin/python -m experiments.qwen4.audit --out "$out"   # --scoring-policy current (по умолчанию)
```

### Офлайн-пересчёт исторической методики v1 (без ключей)

Аудит читает только сохранённые чекпойнты и не обращается к LLM. Для архива v1 нужен локальный каталог `.benchmark-runs/qwen4-2026-12-05/` с `inputs.json`, манифестами конфигураций `<profile>-configuration.json` и ответами `<profile>-answers.jsonl`; при наличии учитываются retry-файлы `<profile>-connection-retries.jsonl` и `<profile>-rate-retries.jsonl`.

```sh
rubric=/path/to/rubric.jsonl
.venv/bin/python -m experiments.qwen4.audit \
  --out .benchmark-runs/qwen4-2026-12-05 \
  --holdout-rubric "$rubric" \
  --scoring-policy legacy-v1
```

`legacy-v1` принимает только входы с sha `3cc64d…6183` и рубрику с sha `839fc5…d873` при неизменной публичной рубрике `88ffad…94b2`; любые другие входы или рубрика отклоняются. `current` (по умолчанию) отклоняет архив и требует свежие входы под текущей схемой (`mechanical_schema_version: 2`); текущую рубрику Astronomy он сверяет не с фиксированным значением, а с хэшем, записанным при заморозке (`rubrics.astronomy`), и сверяет контрольные суммы всех наборов вопросов. `--reuse-astronomy <inputs.json>` принимает прежний файл `inputs.json` этого же эксперимента (qwen4 v2 с `configuration.production`, полем `requests` и кейсами `astronomy/` при `replicate: 0`). Он требует ту же схему и точное совпадение `configuration.production` (включая модель, ревизию и размерность энкодера, `rerank_enabled`, sha манифеста индекса), неизменный набор вопросов Astronomy, прежний системный промпт и совпадение ключа запроса; незаверенные или разошедшиеся файлы отклоняются с перечнем расхождений. При общей загрузке BGE можно задать `suite --concurrency 1`. Повторный запуск продолжает JSONL-чекпойнты после сверки хэшей. `run --profile <имя>` продолжает одну конфигурацию. `audit --partial` строит промежуточный срез с фактическими знаменателями. Полный `audit` требует все запланированные записи. Слепые оценки из `manual-review.json` обрабатывает `python -m experiments.qwen4.review --out "$out" --manual "$out/manual-review.json"` с проверкой хэша каждого ответа. Артефакты запуска хранятся в игнорируемом `.benchmark-runs/`.

`run --retry-connect` повторяет только запросы, для которых первоначальный запуск не установил соединение. `run --retry-rate-limit` повторяет запросы, отклонённые с HTTP 429. Первоначальные записи остаются в чекпойнте. Аудит сверяет хэш и учитывает суммарное время обеих попыток.

`python -m experiments.qwen4.diagnostics qwen --out "$out"` проверяет рекомендованный instant sampling и строгую JSON Schema на 24 парных кейсах Astronomy v1. `python -m experiments.qwen4.diagnostics deepseek --out "$out"` повторяет обрезанные ответы `max` с лимитом 32 768. Эти прогоны имеют собственные чекпойнты и не меняют основную матрицу.
