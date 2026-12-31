"""A local-only report reader. No remote assets, file-path API or database."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import BoundedSemaphore

from .agent import Agent


def serve(agent, text, port, use_graph, runner, open_browser=False):
    html = Path(__file__).with_name("desk.html").read_bytes()
    ask = runner(agent, use_graph)
    gate = BoundedSemaphore(2)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self, data, status=200):
            binary = isinstance(data, bytes)
            raw = data if binary else json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header(
                "Content-Type",
                ("text/html" if binary else "application/json") + "; charset=utf-8",
            )
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; connect-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
            )
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def allowed(self):
            host = self.headers.get("Host", "")
            return (
                host
                in (
                    f"127.0.0.1:{self.server.server_port}",
                    f"localhost:{self.server.server_port}",
                )
                and self.headers.get("Origin", "http://" + host) == "http://" + host
            )

        def do_GET(self):
            if not self.allowed():
                return self.respond({}, 403)
            if self.path == "/":
                return self.respond(html)
            if self.path == "/corpus":
                return self.respond(
                    {
                        "text": text,
                        "backend": agent.index.backend,
                        "graph": use_graph,
                        "docs": len(agent.index.by_doc),
                        "rows": len(agent.docs),
                    }
                )
            self.respond({}, 404)

        def do_POST(self):
            if (
                not self.allowed()
                or self.path != "/ask"
                or self.headers.get_content_type() != "application/json"
            ):
                return self.respond({}, 403)
            try:
                n = int(self.headers.get("Content-Length", 0))
                if not 0 < n <= 650000:
                    return self.respond({"error": "材料过长或请求为空。"}, 413)
                request = json.loads(self.rfile.read(n))
                if not isinstance(request, dict) or any(
                    not isinstance(request.get(k, ""), str)
                    for k in ("question", "docs")
                ):
                    raise ValueError("请提交问题和文档文本。")
                with gate:
                    raw = request.get("docs", text)
                    current = agent if raw == text else Agent(raw, agent.index.encoder)
                    q = request.get("question", "")
                    result = (ask if current is agent else runner(current, use_graph))(
                        q
                    )
                    result.update(
                        docs=len(current.index.by_doc), rows=len(current.docs)
                    )
                    return self.respond(result)
            except ValueError as exc:
                self.respond({"error": str(exc)}, 400)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"http://127.0.0.1:{server.server_port}  ·  Ctrl+C 停止", flush=True)
        if open_browser:
            import webbrowser
            from threading import Timer

            Timer(
                0.35, webbrowser.open, args=(f"http://127.0.0.1:{server.server_port}",)
            ).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
