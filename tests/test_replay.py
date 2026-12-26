from pathlib import Path
import tempfile
import unittest

from benchmark import replay_case
from blackflow.replay import ReplayIntegrityError


class ReplayTest(unittest.TestCase):
    def test_double_pass_and_changed_file(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            replay = replay_case(root, count=2)
            self.assertEqual(replay(), replay())
            (root / "0.png").write_bytes((root / "1.png").read_bytes())
            with self.assertRaises(ReplayIntegrityError):
                replay()
