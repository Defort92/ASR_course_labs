from __future__ import annotations

import time

from benchmark.dataset import AudioItem
from benchmark.schema import PredictionRecord
from .base import ASRAdapter


class NemotronAdapter(ASRAdapter):
    model_name = "nemotron"
    model_id = "nvidia/nemotron-3.5-asr-streaming-0.6b"
    model_revision = "ea30d66debe3740a08b573244286791d423d6b3e"

    def decode_settings(self):
        return {"target_lang": {"en": "en-US", "ru": "ru-RU"}[self.settings.language], "mode": "offline", **self.settings.decoding}

    def prepare(self) -> None:
        if hasattr(self, "_model"):
            return
        try:
            import torch
            from transformers import AutoModelForRNNT, AutoProcessor
        except ImportError as exc:
            raise RuntimeError("Используйте окружение Nemotron с Transformers 5.13.") from exc
        self._torch = torch
        self._device = torch.device(self.settings.device)
        self._processor = AutoProcessor.from_pretrained(self.model_id, revision=self.model_revision)
        self._model = AutoModelForRNNT.from_pretrained(
            self.model_id, revision=self.model_revision, dtype=getattr(torch, self.settings.precision)
        ).to(self._device).eval()

    def transcribe(self, item: AudioItem) -> PredictionRecord:
        self.prepare()
        started = time.perf_counter()
        inputs = self._processor(item.audio, sampling_rate=item.sample_rate,
                                 language=self.decode_settings()["target_lang"], return_tensors="pt")
        inputs = inputs.to(self._device, dtype=self._model.dtype)
        generation_kwargs = self.settings.decoding
        with self._torch.inference_mode():
            output = self._model.generate(**inputs, return_dict_in_generate=True, **generation_kwargs)
        text = self._processor.decode(output.sequences, skip_special_tokens=True)
        if isinstance(text, list):
            text = text[0]
        return PredictionRecord(item.item_id, self.settings.language, item.reference, text, text, item.audio_seconds, time.perf_counter() - started)
