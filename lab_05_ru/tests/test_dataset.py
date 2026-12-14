import sys
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.dataset import FLEURS_CONFIGS, FLEURS_REVISION, decode_audio, load_fleurs_test, load_test_items


class DatasetTests(unittest.TestCase):
    def test_pinned_test_parquet_keeps_repeated_fleurs_ids_in_order(self):
        download = unittest.mock.Mock(return_value="local.parquet")
        pq = unittest.mock.Mock()
        batch = unittest.mock.Mock()
        batch.to_pylist.return_value = [
            {"id": 42, "audio": {"bytes": b"first"}, "transcription": "один"},
            {"id": 42, "audio": {"bytes": b"second"}, "transcription": "один"},
        ]
        pq.ParquetFile.return_value.iter_batches.return_value = [batch]
        modules = {"huggingface_hub": SimpleNamespace(hf_hub_download=download),
                   "pyarrow": SimpleNamespace(parquet=pq), "pyarrow.parquet": pq}
        samples = unittest.mock.MagicMock(ndim=1)
        samples.__len__.return_value = 8000
        with patch.dict(sys.modules, modules), patch("benchmark.dataset.decode_audio", return_value=(samples, 16000)):
            with patch.dict("benchmark.dataset.TEST_SIZE", ru=2):
                items = load_test_items("ru")
            download.assert_called_once_with(repo_type="dataset", repo_id="google/fleurs", revision=FLEURS_REVISION,
                                             filename="parquet-data/ru_ru/test-00000-of-00001.parquet")
            self.assertEqual([x.item_id for x in items], ["42:0", "42:1"])
            self.assertEqual([x.audio_seconds for x in items], [0.5, 0.5])
            with self.assertRaisesRegex(ValueError, "775"):
                load_test_items("ru")

    def test_supported_languages_map_to_required_fleurs_configs(self):
        self.assertEqual(FLEURS_CONFIGS, {"en": "en_us", "ru": "ru_ru"})

    def test_load_fleurs_disables_torchcodec_audio_decoding(self):
        dataset = unittest.mock.Mock()
        audio = unittest.mock.Mock()
        load_dataset = unittest.mock.Mock(return_value=dataset)
        fake_datasets = SimpleNamespace(Audio=lambda *, decode: (audio, decode), load_dataset=load_dataset)
        with patch.dict(sys.modules, {"datasets": fake_datasets}):
            self.assertIs(load_fleurs_test("ru"), dataset.cast_column.return_value)
        load_dataset.assert_called_once_with("google/fleurs", "ru_ru", split="test", streaming=True)
        dataset.cast_column.assert_called_once_with("audio", (audio, False))

    def test_decode_audio_reads_bytes_with_soundfile(self):
        read = unittest.mock.Mock(return_value=([0.25, -0.5], 16000))
        with patch.dict(sys.modules, {"soundfile": SimpleNamespace(read=read)}):
            samples, sample_rate = decode_audio({"path": None, "bytes": b"wave"})
        self.assertEqual(samples, [0.25, -0.5])
        self.assertEqual(sample_rate, 16000)
        self.assertIsInstance(read.call_args.args[0], BytesIO)

    def test_decode_audio_prefers_embedded_bytes_over_a_relative_path(self):
        read = unittest.mock.Mock(return_value=([0.0], 16000))
        with patch.dict(sys.modules, {"soundfile": SimpleNamespace(read=read)}):
            decode_audio({"path": "relative.wav", "bytes": b"wave"})
        self.assertIsInstance(read.call_args.args[0], BytesIO)
