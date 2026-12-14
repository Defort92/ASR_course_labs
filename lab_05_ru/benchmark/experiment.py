"""Сборка отчёта из шести локальных прогонов, без загрузки ASR."""

from __future__ import annotations

import html
import json
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from benchmark.dataset import AudioItem, FLEURS_CONFIGS, TEST_SIZE, fingerprint
from benchmark.metrics import worst_examples, write_metrics
from benchmark.report import CANONICAL, load_run, write_reports
from benchmark.runner import RunResult

BEGIN = "<!-- BEGIN LAB05 -->"
END = "<!-- END LAB05 -->"


def save_environment(directory: Path) -> None:
    import torch
    import psutil

    path = directory / "environment.json"
    if path.exists():
        return
    cpu = platform.processor()
    if platform.system() == "Windows":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    packages = {}
    for package in ("torch", "torchaudio", "transformers", "faster-whisper", "ctranslate2",
                    "gigaam", "datasets", "huggingface-hub", "pyarrow", "soundfile", "numpy"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            pass
    gpu = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    data = {
        "os": platform.platform(), "python": platform.python_version(),
        "cpu": cpu, "ram_gib": round(psutil.virtual_memory().total / 2**30, 2),
        "gpu": gpu.name if gpu else "—", "vram_gib": round(gpu.total_memory / 2**30, 2) if gpu else 0,
        "cuda": torch.version.cuda, "packages": packages,
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def export_audio(directory: Path, items: list[AudioItem]) -> None:
    import soundfile as sf

    rows = (directory / "predictions_metrics.jsonl").read_text(encoding="utf-8").splitlines()
    by_id = {item.item_id: item for item in items}
    for row in worst_examples([json.loads(line) for line in rows]):
        item = by_id[row["item_id"]]
        sf.write(directory / audio_name(item.item_id), item.audio, item.sample_rate, subtype="PCM_16")


def audio_name(item_id: str) -> str:
    # Только номер строки, без двоеточия (ограничение имён файлов Windows).
    return f"test_{int(item_id.split(':')[-1])}.wav"


def cell(text: str) -> str:
    return html.escape(" ".join(text.split()), quote=False).replace("|", r"\|") or "∅"


def compare(runs: list[RunResult]) -> str:
    parts = []
    for metric in ("wer", "cer", "rtf"):
        values = {r.descriptor.model_name: r.rtf if metric == "rtf" else getattr(r.metrics, metric)
                  for r in runs}
        minimum = min(values.values())
        best = ", ".join(name for name, value in values.items() if value == minimum)
        formatted = f"{minimum:.4f}" if metric == "rtf" else f"{minimum:.2%}"
        parts.append(f"Минимум {metric.upper()} у {best} ({formatted}).")
    return " ".join(parts)


def build_report(root: Path) -> Path:
    outputs = root / "outputs"
    target = root / "REPORT.md"
    original = target.read_text(encoding="utf-8")
    if original.count(BEGIN) != 1 or original.count(END) != 1 or original.index(BEGIN) > original.index(END):
        raise ValueError("В REPORT.md нужны обе границы автоматически заполняемого раздела")
    sections = []
    page = ['<!doctype html><html lang="ru"><meta charset="utf-8"><title>FLEURS · Разбор ошибок</title>',
            '<style>body{font:17px/1.5 system-ui;margin:3rem auto;max-width:900px;padding:0 1rem}'
            'article{border-top:1px solid #bbb;padding:1rem 0}audio{width:100%}b{color:#145575}</style>',
            '<h1>Разбор ошибок Whisper</h1><p>Прослушайте записи и внесите наблюдения в REPORT.md.</p>']
    environments = {}
    for language in ("ru", "en"):
        config = FLEURS_CONFIGS[language]
        runs = []
        directories = {}
        for name, model_id in CANONICAL.items():
            directory = outputs / f"{name}_{language}"
            directories[name] = directory
            run = load_run(directory)
            desc = run.descriptor
            if (desc.model_name, desc.model_id, desc.language, desc.dataset_fingerprint) != (
                name, model_id, language, fingerprint(language)
            ) or len(run.predictions) != TEST_SIZE[language]:
                raise ValueError(f"Проверьте модель, язык и полноту test в {directory}")
            if name == "gigaam" and desc.model_revision != "rnnt":
                raise ValueError("Нужна ревизия GigaAM rnnt")
            runs.append(run)
            env = (directory / "environment.json").read_text(encoding="utf-8")
            environments.setdefault(env, []).append(directory.name)

        table, _ = write_reports(language, runs, outputs / "tables")
        sections.extend([f"## {config} · {TEST_SIZE[language]} записей", table.read_text(encoding="utf-8").strip()])
        sections.append(compare(runs))
        page.append(f"<h2>{config}</h2>")
        indexed = {}
        for run in runs:
            name = run.descriptor.model_name
            rows = write_metrics(directories[name], run.predictions)
            indexed[name] = {row["item_id"]: row for row in rows}
        selected = worst_examples(list(indexed["whisper"].values()))
        for rank, example in enumerate(selected, 1):
            item_id = example["item_id"]
            clip = directories["whisper"] / audio_name(item_id)
            if not clip.exists():
                raise FileNotFoundError(f"Повторите запуск Whisper для экспорта {clip}")
            title = f"{config} №{rank} · ID {item_id}"
            sections.extend([f"### {title}", f"Эталон — {cell(example['reference'])}",
                             "| Модель | WER | Распознанный текст |\n|---|---:|---|"])
            page.append(f'<article><h3>{html.escape(title)}</h3><audio controls preload="none" '
                        f'src="{clip.relative_to(outputs).as_posix()}"></audio>'
                        f'<p><b>Эталон</b> {html.escape(example["reference"])}</p>')
            lines = []
            for name in CANONICAL:
                row = indexed[name][item_id]
                raw = row["raw_hypothesis"]
                lines.append(f"| {name} | {row['wer']:.2%} | {cell(raw)} |")
                page.append(f'<p><b>{name} · {row["wer"]:.2%}</b> {html.escape(raw) or "∅"}</p>')
            sections[-1] += "\n" + "\n".join(lines)
            page.append("</article>")

    metadata = ["## Аппаратное и программное окружение"]
    for raw, names in environments.items():
        env = json.loads(raw)
        packages = ", ".join(f"{key} {value}" for key, value in env["packages"].items())
        metadata.append(f"**{', '.join(names)}**\n\n"
                        f"- {env['cpu']}, ОЗУ {env['ram_gib']} ГиБ. {env['gpu']}, "
                        f"видеопамять {env['vram_gib']} ГиБ.\n"
                        f"- {env['os']}, Python {env['python']}, CUDA {env['cuda']}.\n"
                        f"- {packages}.")
    (outputs / "listen.html").write_text("\n".join(page + ["</html>"]), encoding="utf-8")
    generated = "\n\n".join(metadata + sections)
    target.write_text(original.split(BEGIN)[0] + BEGIN + "\n\n" + generated + "\n\n" + END
                      + original.split(END)[1], encoding="utf-8")
    return target
