# BGE-M3 и Qwen 8B в ноябрьском пайплайне MiniLM

Те же 48 вопросов OAE и 4 964 чанка. Поиск, упаковка и проверка цитат взяты из `080ca6d`. Оба эмбеддера используют верхние 40 векторных результатов по языку, MiniLM переставляет до 20 гибридных кандидатов, бюджет контекста — 8 фрагментов и 8 500 символов.

| Эмбеддер | MiniLM выключен, RU + EN | MiniLM включён, RU + EN | Влияние MiniLM по вопросам |
|---|---:|---:|---:|
| Qwen3 8B Q4_K_M | 36/48 (18 + 18) | **46/48 (23 + 23)** | +10 / −0 |
| BGE-M3 dense BF16 | **44/48 (23 + 21)** | 45/48 (24 + 21) | +2 / −1 |

У контрольного Qwen совпали ранги точных фрагментов по всем 48 вопросам с обоими сохранёнными ноябрьскими прогонами. MiniLM отработал на всех вопросах обоих эмбеддеров. При включённом MiniLM у BGE один уникальный успех, у Qwen два. Оба пропустили `oae-08-en`.

BGE с MiniLM вернул `oae-14-ru` и `oae-17-en`, потерял `oae-14-en`. За один дополнительный фрагмент на выборке p95 повторной подготовки контекста вырос с 38 до 669 мс. Замер включает FTS, RRF, упаковку и локальный HTTP к MiniLM при его включении. Эмбеддинги измерены отдельно, p95 21 мс для BGE и 351 мс для Qwen на Apple M4.

## Воспроизведение

Команда ниже использует публичный снимок кода из `080ca6d`.

Сохранить кандидатов из основного бенчмарка с `--case-limit 48 --export-semantic`. Для исторического контроля Qwen передать `--min-score 0.55`, для BGE использован порог `-1.0`. Повтор Qwen с общим порогом `-1.0` сохранил зачёт по каждому вопросу в обоих режимах.

```sh
run_dir=.benchmark-runs/embedding-minilm
mkdir -p "$run_dir/pipeline"
git archive bbaa9bd74f3dbb01e6ade47e1a41d1d828f188c8 app scripts requirements-reranker.txt | tar -x -C "$run_dir/pipeline"
uv venv "$run_dir/reranker-venv"
uv pip install --python "$run_dir/reranker-venv/bin/python" \
  -r "$run_dir/pipeline/requirements-reranker.txt"
"$run_dir/reranker-venv/bin/python" "$run_dir/pipeline/scripts/reranker_sidecar.py" \
  --port 18739 --threads 4 --download
```

В отдельном терминале, с репортами `qwen.json` и `bge-m3.json` в той же папке.

```sh
run_dir=.benchmark-runs/embedding-minilm
for arm in qwen bge-m3; do
  CATALOG_DB_PATH="$run_dir/catalog.sqlite3" .venv/bin/python \
    -m experiments.embedding_benchmark.replay_minilm \
    --pipeline "$run_dir/pipeline" --candidates "$run_dir/$arm.json" \
    --reranker-url http://127.0.0.1:18739/rerank --output "$run_dir/$arm-minilm.json"
done
```

Ранги, источники, статусы и хеши фактического прогона сохранены в `.benchmark-runs/embedding-minilm-2026-12-05/`.
