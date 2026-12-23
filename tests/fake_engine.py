"""A tiny stand-in for an inference engine. Usage: fake_engine.py <port> <mode> <start log>"""

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

port, mode, starts = int(sys.argv[1]), sys.argv[2], sys.argv[3]
with open(starts, "a", encoding="utf-8") as fh:
    fh.write(mode + "\n")
if mode == "crash":
    sys.exit("llama-server: error: unknown argument --made-up")
if mode == "oom":
    sys.exit("ggml: failed to allocate CUDA0 buffer, out of memory")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.send(200, {"data": [{"id": "fake"}], "status": "ok"})

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        if mode == "die":
            os._exit(3)
        if mode == "slow":
            time.sleep(30)
        if mode == "broken":
            return self.send(500, {"error": "bad template"})
        text = "" if mode == "empty" else "ready"
        self.send(200, {"choices": [{"message": {"role": "assistant", "content": text}}]})


print(f"server is listening on http://127.0.0.1:{port}", flush=True)
ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
