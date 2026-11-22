"""Controlled loopback transfer for actual byte-progress UI validation; no Hub download."""
import argparse,hashlib,threading,time,urllib.request
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from bistro_local import paths,progress

p=argparse.ArgumentParser();p.add_argument('--seconds',type=float,default=24);a=p.parse_args()
root=paths.WORK/'progress-check';root.mkdir(parents=True,exist_ok=True)
source=root/'source.bin';dest=root/'received.bin';source.write_bytes(bytes(range(256))*(32768))
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200);self.send_header('Content-Length',str(source.stat().st_size));self.end_headers()
        with source.open('rb') as f:
            for chunk in iter(lambda:f.read(65536),b''):self.wfile.write(chunk);self.wfile.flush();time.sleep(a.seconds/128)
    def log_message(self,*args):pass
server=ThreadingHTTPServer(('127.0.0.1',0),Handler);threading.Thread(target=server.serve_forever,daemon=True).start()
url=f'http://127.0.0.1:{server.server_port}/source.bin'
try:
    with progress.operation('Transfer validation',dest,model='8 MB local transfer fixture',source=url,runtime='HTTP · loopback'):
        bar=progress.download_tqdm()(total=source.stat().st_size,unit='B',desc='source.bin')
        with urllib.request.urlopen(url) as response,dest.open('wb') as out:
            while chunk:=response.read(65536):out.write(chunk);bar.update(len(chunk))
        bar.close()
        assert hashlib.sha256(dest.read_bytes()).digest()==hashlib.sha256(source.read_bytes()).digest()
        progress.update(detail='Byte-for-byte SHA-256 match; disposable local test data')
    progress.flush();print(f'PASS: {dest.stat().st_size} actual bytes transferred with verified SHA-256',flush=True)
finally:
    server.shutdown();server.server_close();source.unlink(missing_ok=True);dest.unlink(missing_ok=True);root.rmdir()
