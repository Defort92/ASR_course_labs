"""Подготовка сред, шесть последовательных запусков и локальная сборка отчёта."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
OUTPUTS = LAB / "outputs"
ENVIRONMENTS = {"giga": "requirements_giga_and_whisper.txt", "nemo": "requirements_nemotron.txt"}
sys.path.insert(0, str(LAB))

from benchmark.experiment import build_report
from benchmark.report import CANONICAL
from benchmark.storage import CACHE, configure_storage


def interpreter(env: str) -> Path:
    return ROOT / f".venv-asr-lab05-{env}" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def execute(*command, env=None) -> None:
    print(">", *command, flush=True)
    subprocess.run(command, cwd=LAB, check=True, env=env)


def runtime_env(name: str) -> dict:
    env = os.environ.copy()
    if os.name == "nt":
        # CTranslate2 ищет cuBLAS и cuDNN в PATH. Они уже поставляются с CUDA-сборкой torch.
        binaries = interpreter(name).parents[1] / "Lib/site-packages/torch/lib"
        env["PATH"] = str(binaries) + os.pathsep + env["PATH"]
    return env


def setup() -> None:
    tools = CACHE / "lab05-tools"
    uv = tools / "bin" / ("uv.exe" if os.name == "nt" else "uv")
    existing = ROOT / ".cache/lab05-tools/bin" / uv.name
    if existing.is_file():
        uv = existing
    if not uv.is_file():
        execute(sys.executable, "-m", "pip", "install", "--target", tools, "uv==0.13.15")
    for name, requirements in ENVIRONMENTS.items():
        python = interpreter(name)
        if not python.is_file():
            execute(uv, "venv", "--python", "3.12", python.parents[1])
        execute(uv, "pip", "install", "--python", python, "--index-strategy", "unsafe-best-match",
                "-r", LAB / requirements)
        execute(uv, "pip", "check", "--python", python)
    check()


def check() -> None:
    if not shutil.which("ffmpeg"):
        raise SystemExit("Для GigaAM добавьте ffmpeg в PATH и откройте PowerShell заново.")
    for name in ENVIRONMENTS:
        python = interpreter(name)
        if not python.is_file():
            raise SystemExit("Сначала выполните команду setup.")
        imports = ("import librosa.filters; from transformers import AutoModelForRNNT, AutoProcessor" if name == "nemo" else
                   "import torchaudio, onnxruntime, faster_whisper, ctranslate2; "
                   "from transformers import AutoModel; print(ctranslate2.get_supported_compute_types('cuda'))")
        execute(python, "-c", "import torch, pyarrow.parquet, soundfile, psutil; "
                "print(torch.__version__, torch.cuda.get_device_name(0)); " + imports,
                env=runtime_env(name))


def run_all(smoke=False) -> None:
    check()
    for model in CANONICAL:
        name = "nemo" if model == "nemotron" else "giga"
        for language in ("ru", "en"):
            execute(interpreter(name), LAB / "scripts/run_lab_05.py", "run",
                    "--language", language, "--model", model, "--device", "cuda",
                    "--precision", "float32" if model == "nemotron" else "float16",
                    "--output-dir", OUTPUTS / f"{model}_{language}",
                    "--allow-download", "--acknowledge-model-terms",
                    *(["--smoke"] if smoke else []), env=runtime_env(name))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["setup", "check", "prepare", "smoke", "run", "report"])
    parser.add_argument("--accept-terms", action="store_true", help="подтвердить принятие условий трёх моделей")
    args = parser.parse_args()
    if args.action in ("prepare", "smoke", "run") and not args.accept_terms:
        parser.error("Прочитайте условия в RUN.md. После принятия добавьте --accept-terms.")
    if args.action != "report":
        configure_storage()
    if args.action == "setup":
        setup()
    elif args.action == "check":
        check()
    elif args.action != "report":
        if args.action == "prepare":
            from prefetch import prefetch
            prefetch()
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        run_all(smoke=args.action != "run")
    if args.action in ("run", "report"):
        print("Отчёт:", build_report(LAB))
        sys.path.insert(0, str(ROOT))
        from asr_reports import write_index, write_report
        write_report(5, OUTPUTS)
        write_index()
        print("Прослушивание:", OUTPUTS / "listen.html")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"Остановка с кодом {exc.returncode}. После устранения ошибки повторите команду.") from exc
    except FileNotFoundError as exc:
        raise SystemExit(f"Не найден файл: {exc.filename or exc}. Проверьте полноту запуска.") from exc
