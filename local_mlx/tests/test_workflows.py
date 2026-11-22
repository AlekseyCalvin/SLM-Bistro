import unittest

from bistro_local import workflows as W


class WorkflowTests(unittest.TestCase):
    def test_dependency_order_nested_values_and_resume(self):
        graph = {"nodes": [
            {"id": "answer", "request": {"prompt": "Pick ${source#/items/0/name}", "max_tokens": 20},
             "schema": {"type": "object", "properties": {"choice": {"const": "blue"}}, "required": ["choice"]}},
            {"id": "source", "kind": "value", "value": {"items": [{"name": "blue"}]}},
            {"id": "copy", "kind": "value", "value": "${answer#/choice}"}]}
        def generate(request):
            self.assertEqual(request["prompt"], "Pick blue")
            self.assertIn("response_format", request)
            yield "done", {"text": '{"choice":"blue"}'}
        results = list(W.run(graph, generate=generate))
        self.assertEqual([r["id"] for r in results], ["source", "answer", "copy"])
        self.assertEqual(results[-1]["value"], "blue")
        resumed = list(W.run(graph, initial={"answer": {"choice": "blue"}}, generate=lambda r: self.fail("must resume")))
        self.assertTrue(resumed[1]["resumed"])

    def test_cycles_unknown_references_and_invalid_typed_outputs(self):
        for graph in ({"nodes": [{"id": "a", "kind": "value", "value": "${b}"},
                                 {"id": "b", "kind": "value", "value": "${a}"}]},
                      {"nodes": [{"id": "a", "kind": "value", "value": "${missing}"}]}):
            with self.assertRaises(ValueError):
                W.order(graph)
        with self.assertRaises(Exception):
            W.typed({"prompt": "x"}, {"type": "integer"}, generate=lambda r: iter([("done", {"text": '"oops"'})]))


if __name__ == "__main__":
    unittest.main()
