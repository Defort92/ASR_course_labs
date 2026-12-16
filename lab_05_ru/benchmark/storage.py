"""Пути загрузок и временных файлов только для текущего процесса и его потомков."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = Path(r"G:\installations\downloads\lab05") if os.name == "nt" else ROOT / ".cache"


def configure_storage() -> None:
    paths = {
        "TEMP": "tmp", "TMP": "tmp", "TMPDIR": "tmp", "XDG_CACHE_HOME": "cache",
        "HF_HOME": "hf", "HF_HUB_CACHE": "hf/hub", "HUGGINGFACE_HUB_CACHE": "hf/hub",
        "HF_MODULES_CACHE": "hf/modules", "HF_DATASETS_CACHE": "hf/datasets",
        "HF_XET_CACHE": "hf/xet", "TORCH_HOME": "torch", "CUDA_CACHE_PATH": "cuda",
        "TORCHINDUCTOR_CACHE_DIR": "inductor", "TRITON_CACHE_DIR": "triton",
        "NUMBA_CACHE_DIR": "numba", "MPLCONFIGDIR": "matplotlib",
    }
    for key, folder in paths.items():
        path = CACHE / folder
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    for key in ("TRANSFORMERS_CACHE", "PYTORCH_TRANSFORMERS_CACHE", "PYTORCH_PRETRAINED_BERT_CACHE"):
        os.environ.pop(key, None)
    os.environ.update(
        PYTHONUTF8="1", HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DOWNLOAD_TIMEOUT="180", UV_CACHE_DIR=str(CACHE / "uv"), UV_HTTP_TIMEOUT="180",
        UV_PYTHON_INSTALL_DIR=str(CACHE / "uv-python"), UV_PYTHON_BIN_DIR=str(CACHE / "uv-bin"),
        PIP_CACHE_DIR=str(CACHE / "pip"),
    )
