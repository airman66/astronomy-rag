# Astronomy RAG Benchmark v1

[Результаты первого прогона](REPORT.md)

100 самостоятельных вопросов, 50 RU и 50 EN. 16 определений, 16 объяснений по глоссарию, 24 задачи по статьям, 14 сопоставлений, 12 проверок политики источников и режимов, 10 общих вопросов по астрономии, 8 запросов за пределами области. Вопросы включают расчёты, ссылку на открытую карточку, разграничение статьи и PDF-обзора, недоступный источник и частичный ответ.

- [Вопросы](../../data/eval/assistant/astronomy_v1_questions.json) содержат только данные пользовательского запроса.
- [Рубрика](../../data/eval/assistant/astronomy_v1_rubric.json) хранит ожидаемый режим, полноту и проверяемые утверждения с ссылками на разделы. Где важна конкретная фраза, проверяется её наличие в реально переданном фрагменте.
- `freeze` использует боевые функции поиска и упаковки. `run` посылает обеим моделям одинаковые системный промпт, пользовательский JSON и лимит 8192 токена на рассуждение и ответ. Модель вызывается один раз на кейс. Проверка связи использует отдельную арифметическую задачу.
- `audit` проверяет поиск, выбор режима, полноту, схему и ссылки. Codex вслепую сверяет язык, факты и связь утверждений с цитируемыми блоками по `blind-packet.json` и `review-instructions.txt`. Команда `judge` сводит готовые оценки, время LLM, токены и результаты по категориям.
- Checkpoint возобновляет незавершённые запросы и сохраняет HTTP-ошибки, обрывы и ответы вне схемы. SHA-256 привязывает результаты к одному корпусу, индексу, набору вопросов и промпту. Результаты с другим конфигом запускаются в другом каталоге.

## Запуск

Подними сервер эмбеддингов из корневого README. `CLOUD_RU_API_KEY` — статический сервисный ключ Foundation Models. `DEEPSEEK_API_KEY` — ключ прямого API DeepSeek. Оба читаются из окружения или локального `.env`.

```bash
out="$PWD/.benchmark-runs/astronomy-v1"
python -m experiments.gigachat4.grade validate
EMBEDDING_URL=http://127.0.0.1:8082/v1/embeddings \
  python -m experiments.gigachat4.run freeze --out "$out"
python -m experiments.gigachat4.run run --out "$out"
python -m experiments.gigachat4.grade audit --out "$out"

# После слепой сверки Codex
python -m experiments.gigachat4.grade judge --out "$out" --manual "$out/manual-review.json"
```

Для отдельного закрытого набора укажи внешние `--questions PATH` при `freeze` и `run`, а при `audit`/`judge` дополнительно `--rubric PATH`. Файлы остаются вне репозитория; хэш вопросов сохраняется в provenance замороженного входа.

Для агрегирования слепой пары baseline/candidate с внешней папкой запусков используй `python -m experiments.gigachat4.compare_blind --root PATH`. Скрипт требует одинаковые вопросы, корпус и индекс, записывает версии промптов и компонентов каждой стороны и сохраняет только агрегаты. Имена папок задаются через `--baseline-dir` и `--candidate-dir`. Строгий балл считается только если рубрика задаёт совместимые `expected_mode` и `expected_coverage` для всех кейсов; иначе он помечается как невычислимый, а ручной проход показывается как верхняя граница.

`run --provider deepseek` или `run --provider gigachat` продолжает одну сторону пары. С `--partial` аудит берёт дописанные строки текущего прогона. Codex сохраняет оценки в `manual-review.json`. Файл содержит `reviewer`, `rubric_sha256` и `grades` по ID из `blind-packet.json`, по одному `answer_sha256` и объекту `grade` на ответ. Команда `judge` проверяет хэши и полный охват, затем строит `report.json`.

Профиль DeepSeek по умолчанию — исторический Max с включённым reasoning. Чтобы снять текущую боевую конфигурацию на тех же замороженных входах, используй отдельный каталог прогона и флаги `--provider deepseek --deepseek-profile production --max-tokens 768`; запрос отправится с `thinking: disabled`. Профиль `low` включает reasoning с `reasoning_effort: low` для последующего сравнения.

## GigaChat 4 708B

708 млрд параметров, около 41 млрд активны на токен. Из 64 слоёв 48 используют Gated DeltaNet, 16 — MLA с DeepSeek Sparse Attention. Дообучение длинного контекста шло от 32K через 128K до 1 048 576 токенов. После SFT отдельных специалистов обучали RL, затем их навыки перенесли в общую модель через multi-teacher on-policy distillation. Один checkpoint поддерживает Reasoning и Instant. [Статья команды на Хабре](https://habr.com/ru/companies/sberbank/articles/1112118/) · [Технический отчёт](https://giga.chat/blog/en/posts/gigachat-4-tech-report)

Карточка self-hosted модели управляет двумя режимами через `chat_template_kwargs.reasoning`. Cloud.ru вернул поле `message.reasoning` и с `true`, и с `false`. Через Cloud.ru `reasoning_effort=high` принялся и вернул рассуждение, `max` и `xhigh` дали HTTP 422. API не подтвердил, насколько `high` меняет бюджет относительно `low`. В сравнении используются **GigaChat 4 с запрошенным `high`** и **DeepSeek V4.1 Flash с подтверждённым `max`**. [Карточка GigaChat 4](https://huggingface.co/ai-sage/GigaChat4-708B-A41B) · [Cloud.ru Foundation Models](https://cloud.ru/docs/foundation-models/ug/topics/api-ref) · [DeepSeek Thinking Mode](https://api-docs.deepseek.com/guides/thinking_mode/)

Из обучения на длинных документах следует гипотеза для отдельного эксперимента с увеличенным окном. В v1 окно и промпт едины для обеих моделей. Так метрики по ссылкам показывают пригодность модели в текущем RAG, а промахи поиска видны отдельно. Рубрика и контрольные цитаты доступны лишь оценщику. Для новых гипотез используй новые данные и фиксируй версию до запуска.
