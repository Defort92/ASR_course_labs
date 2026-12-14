"""Построчная оценка с тем же нормализатором, что и у корпусной метрики."""

from __future__ import annotations

import json
from pathlib import Path

from benchmark.normalize import normalize_for_scoring, score
from benchmark.schema import PredictionRecord


def item_metrics(record: PredictionRecord) -> dict:
    metrics = score([record.reference], [record.hypothesis], record.language)
    return {
        **record.to_dict(),
        "wer": metrics.wer, "cer": metrics.cer,
        "word_errors": metrics.word_errors,
        "word_reference_length": metrics.word_reference_length,
        "character_errors": metrics.character_errors,
        "character_reference_length": metrics.character_reference_length,
    }


def write_metrics(directory: Path, records: list[PredictionRecord]) -> list[dict]:
    rows = [item_metrics(record) for record in records]
    path = directory / "predictions_metrics.jsonl"
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


def worst_examples(rows: list[dict], count: int = 5) -> list[dict]:
    """Равные WER разрешаются по порядку test. Отбор не влияет на корпусные метрики."""
    eligible = [
        row for row in rows if row["word_reference_length"]
        and normalize_for_scoring(row["hypothesis"], row["language"])
    ]
    if len(eligible) < count:
        raise ValueError(f"Недостаточно непустых гипотез для выбора {count} записей")
    return sorted(eligible, key=lambda row: row["wer"], reverse=True)[:count]
