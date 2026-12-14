"""Возобновляемое локальное выполнение бенчмарка."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import Iterable

from benchmark.dataset import AudioItem
from benchmark.manifest import manifest_path, save_descriptor, validate_descriptor
from benchmark.schema import PredictionRecord, RunDescriptor
from benchmark.metrics import write_metrics
from benchmark.normalize import ScoreSummary, score


@dataclass(frozen=True)
class RunResult:
    descriptor: RunDescriptor
    predictions: list[PredictionRecord]
    completed_items: int
    total_audio_seconds: float
    total_inference_seconds: float

    @property
    def rtf(self) -> float:
        return self.total_inference_seconds / self.total_audio_seconds if self.total_audio_seconds else 0.0

    @cached_property
    def metrics(self) -> ScoreSummary:
        return score([p.reference for p in self.predictions],
                     [p.hypothesis for p in self.predictions], self.descriptor.language)


def _load_predictions(path: Path) -> list[PredictionRecord]:
    if not path.exists():
        return []
    return [PredictionRecord(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line]


def run_benchmark(adapter, items: Iterable[AudioItem], dataset_fingerprint: str, output_dir: Path) -> RunResult:
    items = list(items)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not items or len({item.item_id for item in items}) != len(items):
        raise ValueError("Нужна непустая выборка с уникальными идентификаторами записей")
    descriptor = replace(adapter.descriptor(dataset_fingerprint), expected_items=len(items))
    manifest = manifest_path(output_dir)
    if manifest.exists():
        validate_descriptor(manifest, descriptor)
    else:
        save_descriptor(manifest, descriptor)
    predictions_path = output_dir / "predictions.jsonl"
    predictions = _load_predictions(predictions_path)
    if len(predictions) > len(items):
        raise ValueError("В файле больше предсказаний, чем примеров")
    for record, item in zip(predictions, items):
        if (record.item_id, record.reference, record.language, record.status) != (
            item.item_id, item.reference, descriptor.language, "completed"
        ):
            raise ValueError("Нарушен порядок записей или изменились эталоны")
    if len(predictions) < len(items):
        getattr(adapter, "prepare", lambda: None)()
    with predictions_path.open("a", encoding="utf-8") as handle:
        for item in items[len(predictions):]:
            record = adapter.transcribe(item)
            if record.item_id != item.item_id or record.language != descriptor.language or record.reference != item.reference:
                raise ValueError(f"Ответ адаптера не соответствует записи {item.item_id}")
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
            handle.flush()
            predictions.append(record)
            if len(predictions) % 25 == 0 or len(predictions) == len(items):
                print(f"{descriptor.model_name} {descriptor.language}: {len(predictions)}/{len(items)}", flush=True)
    write_metrics(output_dir, predictions)
    return RunResult(descriptor, predictions, len(predictions), sum(item.audio_seconds for item in items), sum(record.inference_seconds for record in predictions))
