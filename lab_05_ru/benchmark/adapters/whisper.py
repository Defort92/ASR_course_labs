from __future__ import annotations

import time

from benchmark.dataset import AudioItem
from benchmark.schema import PredictionRecord
from .base import ASRAdapter


class WhisperAdapter(ASRAdapter):
    model_name = "whisper"
    model_id = "large-v3-turbo"
    model_revision = "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf"

    def decode_settings(self):
        return {"language": self.settings.language, "beam_size": 5, **self.settings.decoding}

    def prepare(self) -> None:
        if hasattr(self, "_model"):
            return
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError("Установите faster-whisper для запуска Whisper.") from exc
        from huggingface_hub import snapshot_download
        checkpoint = snapshot_download("dropbox-dash/faster-whisper-large-v3-turbo", revision=self.model_revision)
        self._model = WhisperModel(checkpoint, device=self.settings.device, compute_type=self.settings.precision)

    def transcribe(self, item: AudioItem) -> PredictionRecord:
        self.prepare()
        started = time.perf_counter()
        segments, _ = self._model.transcribe(item.audio, language=self.settings.language, beam_size=self.decode_settings()["beam_size"])
        text = " ".join(segment.text.strip() for segment in segments)
        return PredictionRecord(item.item_id, self.settings.language, item.reference, text, text, item.audio_seconds, time.perf_counter() - started)
