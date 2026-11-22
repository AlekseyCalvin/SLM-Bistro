import unittest

import gradio as gr
from gradio.state_holder import SessionState

from bistro_local.api import Session


class ApiTests(unittest.TestCase):
    def session(self):
        s = Session()
        with gr.Blocks() as demo:
            text = gr.Textbox(value="initial", label="Input")
            state = gr.State(value=0)
            out = gr.Textbox(label="Output")
            secret = gr.Textbox(value="do-not-export", type="password", label="Secret")
            button = gr.Button("Run")
            def run(text, count):
                yield text + "-first", count + 1
                yield text + "-last", count + 1
            button.click(run, [text, state], [out, state], api_name="run")
            gr.Button("secret").click(lambda token: "ok", secret, out, api_name="secret")
        s.demo, s.state = demo, SessionState(demo)
        s.values = {i: getattr(c, "value", None) for i, c in demo.blocks.items()}
        return s

    def test_catalog_redacts_secrets_and_generators_keep_state(self):
        s = self.session()
        actions = s.actions()
        secret = next(a for a in actions if a["name"] == "secret")
        self.assertIsNone(secret["inputs"][0]["default"])
        self.assertTrue(secret["inputs"][0]["secret"])
        self.assertEqual(s.call("run", {"text": "one"})[0], "one-last")
        self.assertEqual(s.state[next(c._id for c in s.demo.blocks.values() if isinstance(c, gr.State))], 1)
        s.call("run", {"Input": "two"})
        self.assertEqual(s.state[next(c._id for c in s.demo.blocks.values() if isinstance(c, gr.State))], 2)
        with self.assertRaises(ValueError):
            s.call("run", {"unknown": 1})

    def test_native_table_selection_preserves_event_coordinates(self):
        import asyncio
        s=Session()
        with gr.Blocks() as demo:
            table=gr.Dataframe(value=[["a"],["b"]],headers=["Name"])
            out=gr.Textbox()
            def select(event: gr.SelectData):
                return f"{event.index}:{event.value}"
            table.select(select,None,out,api_name="select")
        s.demo,s.state=demo,SessionState(demo)
        s.values={i:getattr(c,"value",None) for i,c in demo.blocks.items()}
        async def run():
            return [e async for e in s.stream("select",[],event_data={"index":[1,0],"value":"b","selected":True})]
        result=asyncio.run(run())
        self.assertEqual(result[-1]["data"],["[1, 0]:b"])


if __name__ == "__main__":
    unittest.main()
