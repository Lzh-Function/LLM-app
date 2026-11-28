"""Local Responses endpoint for the pinned Project Maya Chat Completions server."""

import os
import sys
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'codex'))
from llama_responses import make_handler


def main():
    backend = f'http://127.0.0.1:{int(sys.argv[1])}'
    with ThreadingHTTPServer(('127.0.0.1', 0), make_handler(backend)) as server:
        server.daemon_threads = True
        print(server.server_port, flush=True)
        sys.stdout = open(os.devnull, 'w')
        server.serve_forever()


if __name__ == '__main__':
    main()
