# /// script
# requires-python = ">=3.12"
# dependencies = ["sentence-transformers"]
# ///
"""
Lightweight HTTP server that embeds text using BAAI/bge-small-en-v1.5.
Stays warm so the model is only loaded once. Used by the Bun server
to embed search queries at request time.

Usage:
    uv run --script ingest/embed_server.py [--port 7900]

API:
    POST /embed  { "text": "query string" }
    Returns:     { "embedding": [0.1, 0.2, ...] }
"""

import argparse
import json
from http.server import HTTPServer, BaseHTTPRequestHandler

from sentence_transformers import SentenceTransformer

model: SentenceTransformer | None = None


class EmbedHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/embed":
            self.send_response(404)
            self.end_headers()
            return

        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        text = body.get("text", "")

        embedding = model.encode(text, normalize_embeddings=True)

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"embedding": embedding.tolist()}).encode())

    def log_message(self, format, *args):
        pass  # silence request logs


def main():
    global model

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7900)
    args = parser.parse_args()

    print(f"Loading model: BAAI/bge-small-en-v1.5...")
    model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    print(f"Model loaded. Serving on http://localhost:{args.port}")

    server = HTTPServer(("127.0.0.1", args.port), EmbedHandler)
    server.serve_forever()


if __name__ == "__main__":
    main()
