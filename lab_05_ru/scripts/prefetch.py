"""Загрузка закреплённых файлов в общий кэш Hugging Face с проверкой хешей."""

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from urllib.request import urlopen

from benchmark.adapters.gigaam import GigaAMAdapter
from benchmark.adapters.nemotron import NemotronAdapter
from benchmark.adapters.whisper import WhisperAdapter
from benchmark.dataset import FLEURS_CONFIGS, FLEURS_REVISION


def fetch(job):
    kind, repo, revision, entry = job
    name = entry["rfilename"]
    root = Path(os.environ["HF_HUB_CACHE"]) / (kind + "--" + repo.replace("/", "--"))
    dest = root / "snapshots" / revision / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    prefix = "datasets/" if kind == "datasets" else ""
    url = f"https://huggingface.co/{prefix}{repo}/resolve/{revision}/{name}"
    partial = dest.with_name(dest.name + ".part")
    for attempt in range(4):
        try:
            if not dest.exists():
                print("Downloading", repo, name, flush=True)
                with urlopen(url, timeout=180) as response, partial.open("wb") as out:
                    for chunk in iter(lambda: response.read(1024 * 1024), b""):
                        out.write(chunk)
            path = dest if dest.exists() else partial
            with path.open("rb") as stream:
                if "lfs" in entry:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                    expected = entry["lfs"]["sha256"]
                else:
                    digest = hashlib.sha1(f"blob {entry['size']}\0".encode() + stream.read()).hexdigest()
                    expected = entry["blobId"]
            if path.stat().st_size != entry["size"] or digest != expected:
                raise ValueError(f"Ошибка проверки {path}")
            if path == partial:
                partial.replace(dest)
            print("OK", repo, name, flush=True)
            return
        except (OSError, ValueError) as error:
            if attempt == 3 or dest.exists():
                raise
            print(repo, name, error, flush=True)
            time.sleep(3 * (attempt + 1))


def prefetch():
    jobs = []
    for repo, revision, files in [
        ("dropbox-dash/faster-whisper-large-v3-turbo", WhisperAdapter.model_revision,
         {"config.json", "model.bin", "preprocessor_config.json", "tokenizer.json", "vocabulary.json"}),
        (GigaAMAdapter.model_id, GigaAMAdapter.commit,
         {"config.json", "model.safetensors", "modeling_gigaam.py", "e2e_tokenizer.model",
          "raw_tokenizer.model", "vad.safetensors", "vad_config.json", "LICENSE"}),
        (NemotronAdapter.model_id, NemotronAdapter.model_revision,
         {"config.json", "generation_config.json", "model.safetensors", "processor_config.json",
          "tokenizer.json", "tokenizer_config.json"}),
        ("google/fleurs", FLEURS_REVISION,
         {f"parquet-data/{config}/test-00000-of-00001.parquet" for config in FLEURS_CONFIGS.values()}),
    ]:
        kind = "datasets" if repo == "google/fleurs" else "models"
        with urlopen(f"https://huggingface.co/api/{kind}/{repo}/revision/{revision}?blobs=true",
                     timeout=90) as response:
            metadata = json.load(response)
        if metadata["sha"] != revision:
            raise ValueError(repo)
        entries = {item["rfilename"]: item for item in metadata["siblings"]}
        jobs.extend((kind, repo, revision, entries[key]) for key in sorted(files))
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch, jobs))
