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
CACHE = ROOT / ".cache"
OUTPUTS = LAB / "outputs"
ENVIRONMENTS = {"giga": "requirements_giga_and_whisper.txt", "nemo": "requirements_nemotron.txt"}
sys.path.insert(0, str(LAB))

from benchmark.experiment import build_report
from benchmark.report import CANONICAL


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
        imports = ("from transformers import AutoModelForRNNT, AutoProcessor" if name == "nemo" else
                   "import torchaudio, onnxruntime, faster_whisper, ctranslate2; "
                   "from transformers import AutoModel; print(ctranslate2.get_supported_compute_types('cuda'))")
        execute(python, "-c", "import torch, pyarrow.parquet, soundfile, psutil; "
                "print(torch.__version__, torch.cuda.get_device_name(0)); " + imports,
                env=runtime_env(name))


def run_all() -> None:
    check()
    for model in CANONICAL:
        name = "nemo" if model == "nemotron" else "giga"
        for language in ("ru", "en"):
            execute(interpreter(name), LAB / "scripts/run_lab_05.py", "run",
                    "--language", language, "--model", model, "--device", "cuda",
                    "--precision", "float32" if model == "nemotron" else "float16",
                    "--output-dir", OUTPUTS / f"{model}_{language}",
                    "--allow-download", "--acknowledge-model-terms", env=runtime_env(name))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["setup", "check", "run", "report"])
    parser.add_argument("--accept-terms", action="store_true", help="подтвердить принятие условий трёх моделей")
    args = parser.parse_args()
    os.environ.update(
        PYTHONUTF8="1", HF_HOME=str(CACHE / "lab05-hf"), HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DOWNLOAD_TIMEOUT="180", UV_CACHE_DIR=str(CACHE / "uv"), UV_HTTP_TIMEOUT="180",
        UV_PYTHON_INSTALL_DIR=str(CACHE / "uv-python"), UV_PYTHON_BIN_DIR=str(CACHE / "uv-bin"),
        PIP_CACHE_DIR=str(CACHE / "pip"),
    )
    if args.action == "setup":
        setup()
    elif args.action == "check":
        check()
    else:
        if args.action == "run":
            if not args.accept_terms:
                parser.error("Прочитайте условия в RUN.md. После принятия добавьте --accept-terms.")
            run_all()
        print("Отчёт:", build_report(LAB))
        print("Прослушивание:", OUTPUTS / "listen.html")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"Остановка с кодом {exc.returncode}. После устранения ошибки повторите команду.") from exc
    except FileNotFoundError as exc:
        raise SystemExit(f"Не найден файл: {exc.filename or exc}. Проверьте полноту запуска.") from exc
