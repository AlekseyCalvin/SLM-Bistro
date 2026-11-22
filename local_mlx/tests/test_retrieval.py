import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from bistro_local import retrieval as R


def embed(model, texts, **kwargs):
    values = []
    for text in texts:
        text = text.lower()
        values.append([1 + text.count("cat"), 1 + text.count("market"), 1 + text.count("quantum")])
    return np.asarray(values, dtype=np.float32)


class RetrievalTests(unittest.TestCase):
    def test_index_search_sources_and_transactional_replace(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(R, "directory", lambda: Path(temp) / "indexes"):
            cat = Path(temp) / "cat.txt"
            cat.write_text("A cat sleeps on the rug. " * 30)
            market = Path(temp) / "market.txt"
            market.write_text("The market trades shares. " * 30)
            info = R.build("test", [str(cat), str(market)], "fixture", size=128, overlap=20, embed=embed)
            self.assertGreater(info["count"], 2)
            hits = R.search("test", "cat", k=2, embed=embed)
            self.assertTrue(all(h["source"] == str(cat.resolve()) for h in hits))
            self.assertIn("[1]", R.context(hits))
            def fail(*args, **kwargs):
                raise RuntimeError("embedding failed")
            with self.assertRaises(RuntimeError):
                R.build("test", [str(market)], "fixture", embed=fail)
            self.assertEqual(R.search("test", "cat", k=1, embed=embed)[0]["source"], str(cat.resolve()))
            with self.assertRaises(ValueError):
                R.index_path("../escape")

    def test_chunker_advances_and_invalid_overlap_is_rejected(self):
        output = list(R.chunks("word " * 300, 100, 10))
        self.assertGreater(len(output), 2)
        self.assertEqual(sorted({s for s, _, _ in output}), [s for s, _, _ in output])
        with self.assertRaises(ValueError):
            list(R.chunks("x" * 200, 100, 100))


if __name__ == "__main__":
    unittest.main()
