#!/usr/bin/env python3
"""Запускает бенчмарк лабораторной работы 05 без неявного скачивания моделей и набора данных."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.adapters import AdapterSettings, build_adapter
from benchmark.dataset import FLEURS_CONFIGS, fingerprint, load_test_items
from benchmark.metrics import write_metrics
from benchmark.experiment import save_environment, export_audio
from benchmark.report import load_run, write_reports
from benchmark.runner import run_benchmark
from benchmark.storage import configure_storage


def parser() -> argparse.ArgumentParser:
    command = argparse.ArgumentParser(description=__doc__)
    subcommands = command.add_subparsers(dest="command", required=True)
    preflight = subcommands.add_parser("preflight", help="показать зафиксированные настройки моделей и набора данных без скачивания")
    preflight.add_argument("--language", choices=("en", "ru"), required=True)
    run = subcommands.add_parser("run", help="явно скачать компоненты и запустить бенчмарк для одной пары «модель—язык»")
    run.add_argument("--model", choices=("whisper", "nemotron", "gigaam"), required=True)
    run.add_argument("--language", choices=("en", "ru"), required=True)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--allow-download", action="store_true")
    run.add_argument("--acknowledge-model-terms", action="store_true")
    run.add_argument("--smoke", action="store_true", help="проверить одну запись без сохранения результатов")
    run.add_argument("--device", default="cuda")
    run.add_argument("--precision", choices=("float16", "float32"), default="float16")
    report = subcommands.add_parser("report", help="собрать завершённые запуски моделей в канонические сравнительные таблицы")
    report.add_argument("--language", choices=("en", "ru"), required=True)
    report.add_argument("--run-dir", type=Path, action="append", required=True, help="каталог с manifest.json и predictions.jsonl; повторите параметр для каждой модели")
    report.add_argument("--output-dir", type=Path, required=True)
    return command


def main() -> int:
    args = parser().parse_args()
    if args.command == "preflight":
        print(f"FLEURS: google/fleurs / {FLEURS_CONFIGS[args.language]} / test")
        for name in ("whisper", "nemotron", "gigaam"):
            adapter = build_adapter(name, AdapterSettings(language=args.language))
            print(f"{name}: {adapter.descriptor().model_id} revision={adapter.descriptor().model_revision or 'default'}")
        return 0
    if args.command == "report":
        runs = [load_run(path) for path in args.run_dir]
        paths = write_reports(args.language, runs, args.output_dir)
        for path, saved in zip(args.run_dir, runs):
            write_metrics(path, saved.predictions)
        print("\n".join(str(path) for path in paths))
        return 0
    if not (args.allow_download and args.acknowledge_model_terms):
        raise SystemExit("Для реального запуска требуются оба флага: --allow-download и --acknowledge-model-terms.")
    if sys.platform == "win32":
        configure_storage()
    adapter = build_adapter(args.model, AdapterSettings(args.language, args.device, args.precision))
    adapter.preflight()
    items = load_test_items(args.language)
    if args.smoke:
        sample = max(items, key=lambda x: x.audio_seconds) if args.model == "gigaam" else items[0]
        result = adapter.transcribe(sample)
        if not result.hypothesis.strip():
            raise RuntimeError(f"Пустой ответ {args.model} для {sample.item_id}")
        print(args.model, args.language, len(items), sample.item_id, result.hypothesis[:90])
        return 0
    run_benchmark(adapter, items, fingerprint(args.language), args.output_dir)
    save_environment(args.output_dir)
    if args.model == "whisper":
        export_audio(args.output_dir, items)
    print(args.output_dir / "predictions_metrics.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
