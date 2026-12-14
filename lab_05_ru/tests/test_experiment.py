import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.adapters import AdapterSettings, build_adapter
from benchmark.dataset import AudioItem, fingerprint
from benchmark.experiment import BEGIN, END, build_report, export_audio
from benchmark.metrics import item_metrics, worst_examples
from benchmark.normalize import score
from benchmark.report import CANONICAL, load_run, write_reports
from benchmark.runner import run_benchmark
from benchmark.schema import PredictionRecord
from scripts import lab05


def predicted(item, language="en", text="one"):
    return PredictionRecord(item.item_id, language, item.reference, text, text, item.audio_seconds, 0.1)


class ExperimentTests(unittest.TestCase):
    def test_metrics_and_order(self):
        items = [AudioItem(f"1:{i}", "one two", None, 1) for i in range(5)]
        texts = ["...", "ONE TWO!", "one", "X Y Z", "two"]
        rows = [item_metrics(predicted(item, text=text)) for item, text in zip(items, texts)]
        self.assertEqual([row["wer"] for row in rows], [1, 0, 0.5, 1.5, 0.5])
        self.assertEqual([r["item_id"] for r in worst_examples(rows, 3)], ["1:3", "1:2", "1:4"])
        self.assertEqual(rows[1]["raw_hypothesis"], "ONE TWO!")
        self.assertAlmostEqual(rows[2]["cer"], 0.5)
        with self.assertRaises(ValueError):
            worst_examples(rows)

    def test_corpus_wer_uses_word_counts(self):
        items = [AudioItem("1", "one", None, 1), AudioItem("2", "one two three", None, 1)]
        rows = [item_metrics(predicted(item, text=text)) for item, text in zip(items, ["two", "one two three"])]
        corpus = score([r["reference"] for r in rows], [r["hypothesis"] for r in rows], "en")
        self.assertEqual(sum(r["word_errors"] for r in rows) / sum(r["word_reference_length"] for r in rows),
                         corpus.wer)
        self.assertEqual(corpus.wer, 0.25)

    def test_interruption_and_resume(self):
        adapter = build_adapter("whisper", AdapterSettings("en"))
        adapter.prepare = Mock()
        items = [AudioItem(f"1:{i}", "one two", None, 1.0) for i in range(2)]
        adapter.transcribe = Mock(side_effect=[predicted(items[0]), RuntimeError("interrupt")])
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            with self.assertRaisesRegex(RuntimeError, "interrupt"):
                run_benchmark(adapter, items, "f", directory)
            with self.assertRaisesRegex(ValueError, "Неполный"):
                write_reports("en", [load_run(directory)], directory)
            with self.assertRaisesRegex(ValueError, "порядок"):
                run_benchmark(adapter, items[::-1], "f", directory)
            adapter.transcribe = Mock(side_effect=predicted)
            run_benchmark(adapter, items, "f", directory)
            adapter.transcribe.assert_called_once_with(items[1])
            rows = (directory / "predictions_metrics.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual([json.loads(r)["wer"] for r in rows], [0.5, 0.5])

    def test_six_runs_audio_and_repeatable_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = root / "REPORT.md"
            report.write_text(f"Методика\n{BEGIN}\n{END}\nМои заметки", encoding="utf-8")
            outputs = root / "outputs"
            for language in ("ru", "en"):
                items = [AudioItem(f"10:{i}", "слово" if language == "ru" else "one", [0.1], 1)
                         for i in range(6)]
                for name in CANONICAL:
                    adapter = build_adapter(name, AdapterSettings(language))
                    adapter.prepare = Mock()
                    adapter.transcribe = lambda item: predicted(
                        item, language, "" if item.item_id == "10:0" else f"{name} <x> | {item.item_id}"
                    )
                    directory = outputs / f"{name}_{language}"
                    run_benchmark(adapter, items, fingerprint(language), directory)
                    env = dict(cpu="cpu", ram_gib=16, gpu="gpu", vram_gib=8, os="os",
                               python="3.12", cuda="12.4", packages={"torch": "test"})
                    (directory / "environment.json").write_text(json.dumps(env), encoding="utf-8")
                    if name == "whisper":
                        sound = Mock()
                        sound.write.side_effect = lambda path, *args, **kwargs: path.touch()
                        with patch.dict(sys.modules, {"soundfile": sound}):
                            export_audio(directory, items)
                        self.assertEqual(sound.write.call_count, 5)
            with self.assertRaisesRegex(ValueError, "полноту"):
                build_report(root)
            with patch.dict("benchmark.experiment.TEST_SIZE", ru=6, en=6):
                build_report(root)
                first = report.read_text(encoding="utf-8")
                build_report(root)
                self.assertEqual(report.read_text(encoding="utf-8"), first)
                self.assertIn("Мои заметки", first)
                self.assertEqual(first.count("· ID"), 10)
                self.assertNotIn("ID 10:0", first)
                self.assertIn(r"gigaam &lt;x&gt; \| 10:2", first)
                page = (outputs / "listen.html").read_text(encoding="utf-8")
                self.assertEqual(page.count("<audio controls"), 10)
                self.assertNotIn("<x>", page)
                self.assertEqual(len(list((outputs / "tables").glob("*.csv"))), 2)
                partial = outputs / "nemotron_en/predictions.jsonl"
                partial.write_text("", encoding="utf-8")
                with self.assertRaises(ValueError):
                    build_report(root)
                self.assertEqual(report.read_text(encoding="utf-8"), first)

    def test_run_requires_explicit_consent(self):
        result = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "scripts/lab05.py"), "run"],
                                capture_output=True, encoding="utf-8")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--accept-terms", result.stderr)

    def test_separate_interpreters_and_directories(self):
        with patch.object(lab05, "check"), patch.object(lab05, "execute") as execute:
            lab05.run_all()
        self.assertEqual(execute.call_count, 6)
        destinations = set()
        for call in execute.call_args_list:
            args = call.args
            model = args[args.index("--model") + 1]
            destinations.add(args[args.index("--output-dir") + 1])
            self.assertEqual(args[0], lab05.interpreter("nemo" if model == "nemotron" else "giga"))
            self.assertIn("--acknowledge-model-terms", args)
            self.assertIn("--allow-download", args)
        self.assertEqual(len(destinations), 6)
