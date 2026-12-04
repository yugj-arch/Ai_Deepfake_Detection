"""
Standalone Zero-Dependency Runner for AI Forensics Dashboard.
Serves the web dashboard and REST API on http://localhost:8000.
Falls back seamlessly to Python's built-in http.server if uvicorn is not yet installed.
"""

import os
import sys
import json
import asyncio
from pathlib import Path
from http.server import HTTPServer, BaseHTTPRequestHandler

# Setup path
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.main import (
    health_check,
    predict_text,
    predict_image,
    TextAnalysisRequest,
    serve_dashboard,
    ImageAnalysisResponse
)

class ForensicsRequestHandler(BaseHTTPRequestHandler):
    def _set_headers(self, status=200, content_type="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.end_headers()

    def do_OPTIONS(self):
        self._set_headers(200, "text/plain")

    def do_GET(self):
        if self.path in ["/", "/index.html"]:
            html = serve_dashboard()
            self._set_headers(200, "text/html; charset=utf-8")
            self.wfile.write(html.encode("utf-8"))
        elif self.path.startswith("/health"):
            data = health_check()
            self._set_headers(200, "application/json")
            self.wfile.write(json.dumps(data).encode("utf-8"))
        elif self.path.startswith("/config"):
            from backend.main import client_config
            self._set_headers(200, "application/json")
            self.wfile.write(json.dumps(client_config()).encode("utf-8"))
        elif self.path.startswith("/benchmarks"):
            from backend.main import get_benchmarks
            data = get_benchmarks()
            self._set_headers(200, "application/json")
            self.wfile.write(json.dumps(data).encode("utf-8"))
        elif self.path in ["/download", "/download/zip", "/download-project", "/ai-forensics-dashboard.zip"]:
            zip_candidates = [
                ROOT_DIR / "ai-forensics-dashboard.zip",
                ROOT_DIR.parent / "ai-forensics-dashboard.zip"
            ]
            zip_file = next((p for p in zip_candidates if p.exists()), None)
            if zip_file:
                data = zip_file.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Disposition", 'attachment; filename="ai-forensics-dashboard.zip"')
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                self._set_headers(404, "application/json")
                self.wfile.write(json.dumps({"error": "Archive not found"}).encode("utf-8"))
        else:
            self._set_headers(404, "application/json")
            self.wfile.write(json.dumps({"error": "Not Found"}).encode("utf-8"))


    def do_POST(self):
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length)

        if self.path.startswith("/predict/text"):
            try:
                payload = json.loads(body.decode("utf-8"))
                req = TextAnalysisRequest(text=payload.get("text", ""))
                res = asyncio.run(predict_text(req))
                self._set_headers(200, "application/json")
                self.wfile.write(res.model_dump_json().encode("utf-8"))
            except Exception as e:
                self._set_headers(400, "application/json")
                self.wfile.write(json.dumps({"error": str(e)}).encode("utf-8"))

        elif self.path.startswith("/predict/image"):
            try:
                # Extract image payload from multipart or raw bytes
                class DummyUploadFile:
                    def __init__(self, content):
                        self._content = content
                    async def read(self):
                        return self._content

                # Find boundary if multipart
                content_type = self.headers.get("Content-Type", "")
                if "boundary=" in content_type:
                    boundary = content_type.split("boundary=")[1].strip().encode()
                    parts = body.split(b"--" + boundary)
                    image_bytes = None
                    for part in parts:
                        if b"filename=" in part:
                            header_end = part.find(b"\r\n\r\n")
                            if header_end != -1:
                                image_bytes = part[header_end + 4:].rstrip(b"\r\n")
                                break
                    if not image_bytes:
                        image_bytes = body
                else:
                    image_bytes = body

                upload = DummyUploadFile(image_bytes)
                res = asyncio.run(predict_image(upload))
                self._set_headers(200, "application/json")
                self.wfile.write(res.model_dump_json().encode("utf-8"))
            except Exception as e:
                self._set_headers(400, "application/json")
                self.wfile.write(json.dumps({"error": str(e)}).encode("utf-8"))
        else:
            self._set_headers(404, "application/json")
            self.wfile.write(json.dumps({"error": "Endpoint not found"}).encode("utf-8"))

    def log_message(self, format, *args):
        # Clean logging
        print(f"[HTTP {self.command}] {args[0]} -> {args[1]}")


def start_server(host="0.0.0.0", port=8000):
    try:
        import uvicorn
        print(f"\n[INFO] Starting FastAPI server via Uvicorn on http://{host}:{port}")
        uvicorn.run("backend.main:app", host=host, port=port, reload=False)
    except ImportError:
        print(f"\n=======================================================")
        print(f"🚀 AI FORENSICS DASHBOARD ACTIVE")
        print(f"=======================================================")
        print(f"  * Dashboard URL: http://localhost:{port}/")
        print(f"  * Health API:    http://localhost:{port}/health")
        print(f"  * Text API:      http://localhost:{port}/predict/text")
        print(f"  * Image API:     http://localhost:{port}/predict/image")
        print(f"=======================================================\n")
        server = HTTPServer((host, port), ForensicsRequestHandler)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down Forensics server...")
            server.server_close()


if __name__ == "__main__":
    port = 8000
    if len(sys.argv) > 1 and sys.argv[1].isdigit():
        port = int(sys.argv[1])
    start_server(port=port)
