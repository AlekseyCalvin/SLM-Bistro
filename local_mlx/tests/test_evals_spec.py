import unittest

from bistro_local.evals.spec import check, model_label


class ModelLabelTests(unittest.TestCase):
    def test_hub_id(self):
        self.assertEqual(model_label("HuggingFaceTB/SmolLM2-135M"), "SmolLM2-135M")

    def test_cached_snapshot_is_not_named_by_its_hash(self):
        path = ("/Users/x/.cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-135M/"
                "snapshots/93efa2f097d58c2a74874c7e644dbc9b0cee75a2")
        self.assertEqual(model_label(path), "SmolLM2-135M")

    def test_plain_hash_folder_falls_back(self):
        self.assertEqual(model_label("/x/abc/93efa2f097d58c2a74874c7e644dbc9b0cee75a2"), "model")

    def test_blank_name_uses_the_readable_model(self):
        spec, errors, _ = check({"model": "HuggingFaceTB/SmolLM2-135M", "target": "torch:cpu",
                                 "tasks": [{"task": "meter_ternary", "limit": 1}]})
        self.assertEqual(errors, [])
        self.assertTrue(spec["name"].startswith("SmolLM2-135M · "))


if __name__ == "__main__":
    unittest.main()
