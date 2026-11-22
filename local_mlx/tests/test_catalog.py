from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from bistro_local import hub_catalog as H


class CatalogTests(unittest.TestCase):
    def test_filter_propagation_and_metadata_only(self):
        api = Mock()
        api.list_models.return_value = [SimpleNamespace(id="lab/rare", safetensors={"total": 1000},
                                                        tags=["experimental"], downloads=2)]
        with patch.object(H, "_api", return_value=api):
            out = H.search(H.Search(query="rare", kind="adapter", task="text-generation", tags="custom_code, en",
                                    format="mlx", author="lab"))
        self.assertEqual(out[0]["parameters"], 1000)
        kw = api.list_models.call_args.kwargs
        self.assertEqual(kw["filter"], ["custom_code", "en", "peft", "mlx"])
        self.assertEqual(kw["author"], "lab")
        api.repo_info.assert_not_called()

    def test_favorites_upsert_remove_and_hub_sync(self):
        with tempfile.TemporaryDirectory() as d, patch.object(H, "favorites_path", lambda: Path(d) / "favorites.json"):
            H.favorite("lab/model", note="initial")
            H.favorite("lab/model", note="updated")
            H.favorite("lab/adapter", kind="adapter")
            H.favorite("/my/local/model", note="never upload this path")
            self.assertEqual(len(H.favorites()), 3)
            self.assertEqual(H.favorites()[0]["note"], "updated")
            api = Mock()
            with patch.object(H, "_api", return_value=api):
                self.assertEqual(H.sync_collection("me/collection"), 2)
            self.assertEqual(api.add_collection_item.call_count, 2)
            self.assertTrue(all(c.kwargs["exists_ok"] for c in api.add_collection_item.call_args_list))
            self.assertTrue(all(c.kwargs["item_type"] == "model" for c in api.add_collection_item.call_args_list))
            H.unfavorite("lab/model")
            self.assertEqual(len(H.favorites()), 2)


if __name__ == "__main__":
    unittest.main()
