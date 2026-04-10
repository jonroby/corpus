# /// script
# requires-python = ">=3.12"
# dependencies = ["sentence-transformers"]
# ///
"""
Lightweight HTTP server that reranks query-document pairs using a cross-encoder.
Stays warm so the model is only loaded once.

Usage:
    uv run --script ingest/rerank_server.py [--port 7901]

API:
    POST /rerank  { "query": "...", "texts": ["doc1", "doc2", ...] }
    Returns:       { "scores": [0.95, 0.12, ...] }
"""

import argparse
import json
from http.server import HTTPServer, BaseHTTPRequestHandler

from sentence_transformers import CrossEncoder

model: CrossEncoder | None = None


class RerankHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/rerank":
            self.send_response(404)
            self.end_headers()
            return

        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        query = body.get("query", "")
        texts = body.get("texts", [])

        if not texts:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"scores": []}).encode())
            return

        pairs = [[query, t] for t in texts]
        scores = model.predict(pairs).tolist()

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"scores": scores}).encode())

    def log_message(self, format, *args):
        pass


def main():
    global model

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7901)
    parser.add_argument("--model", type=str, default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    args = parser.parse_args()

    print(f"Loading model: {args.model}...")
    model = CrossEncoder(args.model)
    print(f"Model loaded. Serving on http://localhost:{args.port}")

    server = HTTPServer(("127.0.0.1", args.port), RerankHandler)
    server.serve_forever()


if __name__ == "__main__":
    main()
