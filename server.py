"""
server.py
=========

Zero-dependency web server for the PROTOURISME RAG assistant.

It uses only the Python standard library (http.server) to:
  - serve the chat UI (index.html) at  GET /
  - expose a JSON endpoint at          POST /api/ask   {"message": "...", "mode": "auto"}

The heavy models (embeddings, Chroma, Groq LLM) are loaded once at startup via
`rag_core` (which imports `ask`). LLM/DB calls are serialized with a lock so the
threaded server stays safe.

Run:
    # from the RAG folder, with the venv active:
    python server.py
    # then open http://127.0.0.1:8000

Note: this is a LOCAL development server bound to 127.0.0.1 with no
authentication. Do not expose it directly to the public internet.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOST = os.getenv("RAG_WEB_HOST", "127.0.0.1")
PORT = int(os.getenv("RAG_WEB_PORT", "8000"))
HERE = os.path.dirname(os.path.abspath(__file__))
INDEX_PATH = os.path.join(HERE, "index.html")
IMG_DIR = os.path.join(HERE, "img")

# Minimal content-type map for the static assets we serve.
_CONTENT_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".svg": "image/svg+xml",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
}

# Serialize access to the model/DB (Groq + Chroma) across worker threads.
_rag_lock = threading.Lock()

print("Loading PROTOURISME RAG models (embeddings + Chroma + Groq)...")
import rag_core  # noqa: E402  (import after the message so startup is visible)
print("Models loaded. Starting web server...")


class Handler(BaseHTTPRequestHandler):
    server_version = "ProTourismeRAG/1.0"

    # ---- helpers ---------------------------------------------------------
    def _send(self, code, body, content_type="application/json; charset=utf-8"):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, code, obj):
        self._send(code, json.dumps(obj, ensure_ascii=False), "application/json; charset=utf-8")

    def log_message(self, fmt, *args):
        # Compact logging.
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    # ---- routes ----------------------------------------------------------
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            try:
                with open(INDEX_PATH, "r", encoding="utf-8") as f:
                    html = f.read()
                self._send(200, html, "text/html; charset=utf-8")
            except FileNotFoundError:
                self._send(500, "index.html not found", "text/plain; charset=utf-8")
        elif self.path == "/health":
            self._send_json(200, {"status": "ok"})
        elif self.path.startswith("/img/"):
            self._serve_image(self.path)
        else:
            self._send(404, "Not found", "text/plain; charset=utf-8")

    def _serve_image(self, url_path):
        # Strip query string and decode, then resolve safely inside IMG_DIR.
        from urllib.parse import unquote
        rel = unquote(url_path.split("?", 1)[0])[len("/img/"):]
        target = os.path.normpath(os.path.join(IMG_DIR, rel))
        # Prevent path traversal outside IMG_DIR.
        if not target.startswith(IMG_DIR + os.sep):
            self._send(403, "Forbidden", "text/plain; charset=utf-8")
            return
        ext = os.path.splitext(target)[1].lower()
        ctype = _CONTENT_TYPES.get(ext)
        if ctype is None:
            self._send(404, "Not found", "text/plain; charset=utf-8")
            return
        try:
            with open(target, "rb") as f:
                data = f.read()
        except (FileNotFoundError, IsADirectoryError):
            self._send(404, "Not found", "text/plain; charset=utf-8")
            return
        self._send(200, data, ctype)

    def do_POST(self):
        if self.path != "/api/ask":
            self._send(404, "Not found", "text/plain; charset=utf-8")
            return

        try:
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length) if length else b"{}"
            payload = json.loads(raw.decode("utf-8") or "{}")
        except (ValueError, json.JSONDecodeError):
            self._send_json(400, {"error": "Invalid JSON body."})
            return

        message = (payload.get("message") or "").strip()
        mode = (payload.get("mode") or "auto").strip().lower()
        if not message:
            self._send_json(400, {"error": "Empty message."})
            return

        try:
            with _rag_lock:
                result = rag_core.route(message, forced_mode=mode)
            self._send_json(200, result)
        except Exception as exc:  # noqa: BLE001 - surface the error to the client
            import traceback
            traceback.print_exc()
            self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})


def main():
    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    url = f"http://{HOST}:{PORT}"
    print(f"\n  PROTOURISME AI Assistant is running at:  {url}\n")
    print("  Press Ctrl+C to stop.\n")
    try:
        # Open the browser automatically (best-effort).
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    except Exception:
        pass
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        httpd.shutdown()


if __name__ == "__main__":
    main()
