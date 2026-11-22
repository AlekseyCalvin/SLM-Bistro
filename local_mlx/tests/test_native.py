import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from bistro_local import media
from bistro_local.native import Worker, wants


class MediaTest(unittest.TestCase):
    def test_rich_history_is_valid_gradio_data_and_preserves_raw_parts(self):
        import gradio as gr
        from PIL import Image
        from bistro_local.chat_display import rebuild
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "image.png"
            Image.new("RGB", (4, 4), "red").save(path)
            raw = [{"role": "user", "content": [{"type": "image", "image": str(path)},
                {"type": "text", "text": "Describe"}]}, {"role": "assistant", "content": "<think>test</think>red"}]
            result = gr.Chatbot(type="messages").postprocess(rebuild(raw, False))
            self.assertEqual(len(result.root), 3)
            self.assertEqual(result.root[0].content.file.path, str(path))
            self.assertEqual(raw[0]["content"][0]["type"], "image")

    def test_protocol_adapters_preserve_media(self):
        from bistro_local.serve import anthropic_req, _ollama_messages
        from bistro_local.responses_api import normalize_input, to_messages
        raw = {"messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "YQ=="}},
            {"type": "text", "text": "Describe"}]}]}
        self.assertTrue(media.has_media(anthropic_req(raw, "/v1/messages").messages))
        ollama = _ollama_messages([{"role": "user", "content": "Describe", "images": ["YQ=="]}])
        self.assertTrue(media.has_media(ollama))
        items = normalize_input([{"role": "user", "content": [
            {"type": "input_text", "text": "Describe"}, {"type": "input_image", "image_url": "data:image/png;base64,YQ=="}]}])
        messages = to_messages(items, None, set())
        self.assertEqual(messages[0]["content"][1], {"type": "image", "image": "data:image/png;base64,YQ=="})

    def test_media_stays_on_its_turn_through_tool_formatting(self):
        from bistro.tool_format import template_messages
        original = [
            {"role": "user", "content": [{"type": "text", "text": "First "},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,YQ=="}}]},
            {"role": "assistant", "content": "red"},
            {"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "Yg==", "format": "wav"}},
                {"type": "text", "text": "Compare."}]}]
        normalized, assets = media.parts(original)
        marked, records = media.mark(normalized)
        formatted = template_messages(marked, True)
        restored = media.restore(formatted, records)
        self.assertEqual(restored, normalized)
        self.assertEqual(assets["image"], ["data:image/png;base64,YQ=="])
        self.assertEqual(assets["audio"], ["data:audio/wav;base64,Yg=="])
        self.assertTrue(media.has_media(original))

    def test_custom_code_and_config_are_not_mutually_exclusive(self):
        self.assertTrue(wants({"model_type": "experiment", "vision_config": {"width": 64},
                               "auto_map": {"AutoModel": "custom.Experimental"}}))
        self.assertFalse(wants({"model_type": "qwen2", "auto_map": {"AutoModel": "custom.Experimental"}}))
        with self.assertRaisesRegex(ValueError, "needs a URL"):
            media.parts([{"role": "user", "content": [{"type": "image"}]}])


class WorkerTest(unittest.TestCase):
    def test_protocol_backpressure_cancel_and_close(self):
        # Real process and pipes; a slow streaming producer receives a cancel while generating on its main thread.
        script = '''import sys,json,threading,queue,time
q=queue.Queue();stop=threading.Event()
def read():
 for line in sys.stdin:
  r=json.loads(line)
  if r['method']=='cancel': stop.set()
  else:q.put(r)
 q.put(None)
threading.Thread(target=read,daemon=True).start()
def send(i,e,d):print(json.dumps(dict(id=i,event=e,data=d)),flush=True)
while (r:=q.get()) is not None:
 stop.clear();i=r['id']
 if r['method']=='generate':
  for k in range(1000):
   if stop.is_set():break
   send(i,'text',str(k));time.sleep(.002)
  send(i,'done',{'cancelled':stop.is_set()})
 else:send(i,'result',{'ok':True})
 send(i,'end',{})
'''
        worker = Worker([sys.executable, "-u", "-c", script])
        stop = threading.Event()
        try:
            self.assertEqual(worker.call("check"), {"ok": True})
            process = worker.process
            events = []
            for event, data in worker.request("generate", stop=stop):
                events.append((event, data))
                if len(events) == 3:
                    stop.set()
            self.assertTrue(events[-1][1]["cancelled"])
            self.assertEqual(worker.call("check"), {"ok": True})
            worker.close()
            self.assertIsNotNone(process.poll())
            self.assertIsNone(worker.process)
        finally:
            worker.close()

    def test_abandoned_request_does_not_leave_model_process(self):
        script = "import sys,json,time\nr=json.loads(input());print(json.dumps({'id':r['id'],'event':'text','data':'hi'}),flush=True);time.sleep(30)"
        worker = Worker([sys.executable, "-u", "-c", script])
        try:
            stream = worker.request("generate")
            self.assertEqual(next(stream), ("text", "hi"))
            process = worker.process
            stream.close()
            self.assertIsNotNone(process.poll())
        finally:
            worker.close()


if __name__ == "__main__":
    unittest.main()
