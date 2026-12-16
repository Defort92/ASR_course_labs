import hashlib
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark import storage
from scripts import prefetch


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(storage, "CACHE", self.root))
        self.enterContext(patch.dict(os.environ, TRANSFORMERS_CACHE="old"))
        storage.configure_storage()

    def test_override_inherited_paths(self):
        self.assertNotIn("TRANSFORMERS_CACHE", os.environ)
        for key in ("HF_HOME", "HF_HUB_CACHE", "HF_MODULES_CACHE", "HF_DATASETS_CACHE",
                    "TORCH_HOME", "UV_CACHE_DIR", "PIP_CACHE_DIR", "TEMP", "TMP", "TMPDIR"):
            self.assertTrue(Path(os.environ[key]).is_relative_to(self.root), key)

    def test_verified_snapshot_is_reused(self):
        entry = {"rfilename": "file.bin", "size": 3, "lfs": {"sha256": hashlib.sha256(b"abc").hexdigest()}}
        job = ("models", "org/name", "revision", entry)
        with patch.object(prefetch, "urlopen", return_value=io.BytesIO(b"abc")) as request:
            prefetch.fetch(job)
            prefetch.fetch(job)
            request.assert_called_once()
        path = self.root / "hf/hub/models--org--name/snapshots/revision/file.bin"
        self.assertEqual(path.read_bytes(), b"abc")
        path.write_bytes(b"bad")
        with self.assertRaises(ValueError):
            prefetch.fetch(job)
