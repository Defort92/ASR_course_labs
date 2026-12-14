"""Метаданные тестового разбиения FLEURS и явная загрузка набора данных."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from typing import Any

FLEURS_CONFIGS = {"en": "en_us", "ru": "ru_ru"}
FLEURS_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
TEST_SIZE = {"ru": 775, "en": 647}


def fingerprint(language: str) -> str:
    return f"google/fleurs@{FLEURS_REVISION}/{FLEURS_CONFIGS[language]}/test"


@dataclass(frozen=True)
class AudioItem:
    item_id: str
    reference: str
    audio: Any
    audio_seconds: float
    sample_rate: int = 16000


def load_fleurs_test(language: str, revision: str | None = None):
    if language not in FLEURS_CONFIGS:
        raise ValueError("язык должен быть 'en' или 'ru'")
    try:
        from datasets import Audio, load_dataset
    except ImportError as exc:
        raise RuntimeError("Установите зависимости из requirements.txt, чтобы скачать FLEURS.") from exc
    kwargs = {"split": "test", "streaming": True}
    if revision:
        kwargs["revision"] = revision
    return load_dataset("google/fleurs", FLEURS_CONFIGS[language], **kwargs).cast_column("audio", Audio(decode=False))


def decode_audio(audio: dict[str, Any]) -> tuple[Any, int]:
    """Декодирует запись FLEURS через SoundFile вместо TorchCodec."""
    try:
        import soundfile as sf
    except ImportError as exc:
        raise RuntimeError("Установите soundfile для декодирования аудио FLEURS.") from exc
    source = BytesIO(audio["bytes"]) if audio.get("bytes") is not None else audio["path"]
    samples, sample_rate = sf.read(source, dtype="float32")
    return samples, sample_rate


def load_test_items(language: str) -> list[AudioItem]:
    """Один и тот же файл test в обеих средах, без загрузки train и validation."""
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    config = FLEURS_CONFIGS[language]
    path = hf_hub_download(
        repo_type="dataset", repo_id="google/fleurs", revision=FLEURS_REVISION,
        filename=f"parquet-data/{config}/test-00000-of-00001.parquet",
    )
    items = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=16, columns=["id", "audio", "transcription"]):
        for row in batch.to_pylist():
            samples, rate = decode_audio(row["audio"])
            if rate != 16000 or samples.ndim != 1 or not len(samples):
                raise ValueError(f"Некорректное аудио в строке {len(items)}")
            # У нескольких записей одной фразы может совпадать исходный id.
            item_id = f"{row['id']}:{len(items)}"
            items.append(AudioItem(item_id, row["transcription"], samples, len(samples) / rate, rate))
    if len(items) != TEST_SIZE[language]:
        raise ValueError(f"Для {config} ожидалось {TEST_SIZE[language]} строк, получено {len(items)}")
    return items
