# -*- coding: utf-8 -*-
"""《资治通鉴》企业管理知识库 · 本地服务（Python 标准库，零依赖）

启动：python 知识库/server.py  然后浏览器打开 http://127.0.0.1:8765
"""
import os, json, sys, socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine import Engine
from llm_pipeline import LLMPipeline

BASE = os.path.dirname(os.path.abspath(__file__))
engine = Engine()
llm = LLMPipeline()   # 缺配置/密钥时自动降级为纯本地 L0，不影响原服务


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlparse(self.path).path
        # 默认首页 / 一律给移动端 H5 版（手机优先）；桌面版保留在 /desktop
        if path in ("/", "/mobile.html"):
            self._send(200, open(BASE + "/mobile.html", encoding="utf-8").read(),
                       "text/html; charset=utf-8")
        # 桌面版（/desktop、/index.html）；/h5、/m 兼容旧入口
        elif path in ("/desktop", "/index.html"):
            self._send(200, open(BASE + "/index.html", encoding="utf-8").read(),
                       "text/html; charset=utf-8")
        elif path in ("/h5", "/m"):
            self._send(200, open(BASE + "/mobile.html", encoding="utf-8").read(),
                       "text/html; charset=utf-8")
        elif path == "/api/stats":
            self._send(200, json.dumps(engine.stats(), ensure_ascii=False))
        elif path == "/api/health":
            self._send(200, json.dumps({"ok": True, "units": len(engine.uids)}))
        else:
            self._send(404, json.dumps({"error": "not found"}, ensure_ascii=False))

    def do_POST(self):
        path = urlparse(self.path).path
        n = int(self.headers.get("Content-Length", 0))
        try:
            data = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
        except Exception:
            return self._send(400, json.dumps({"error": "bad json"}, ensure_ascii=False))
        q = (data.get("q") or "").strip()
        if not q:
            return self._send(400, json.dumps({"error": "empty query"}, ensure_ascii=False))
        if path == "/api/search":
            self._send(200, json.dumps({"ok": True, "results": engine.search(q, 8),
                                        "query": q}, ensure_ascii=False))
        elif path == "/api/ask":
            self._send(200, json.dumps(engine.answer(q), ensure_ascii=False))
        elif path == "/api/ask-llm":
            # 三段式：语义分析 → 本地检索 → 带溯源回复；任何失败自动回退 L0
            use_llm = data.get("llm", True)
            self._send(200, json.dumps(llm.answer_with_llm(engine, q, use_llm), ensure_ascii=False))
        else:
            self._send(404, json.dumps({"error": "not found"}, ensure_ascii=False))

    def log_message(self, fmt, *args):
        pass  # 静默日志


def lan_ip():
    """取本机局域网 IP，供同一 WiFi 下的手机访问。"""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


if __name__ == "__main__":
    # 优先级：命令行参数 > PORT 环境变量（容器/沙箱注入） > 默认 8765
    port = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("PORT", 8765))
    ip = lan_ip()
    print(f"《资治通鉴》知识库已启动")
    print(f"  本机:    http://127.0.0.1:{port}       （桌面版首页）")
    print(f"  本机H5:  http://127.0.0.1:{port}/h5     （手机/H5 版）")
    print(f"  手机H5:  http://{ip}:{port}/h5   （同一 WiFi 下扫码/输入）")
    print(f"语料: {len(engine.uids)} 单元, {engine.stats()['chars']} 字")
    print("按 Ctrl+C 停止")
    # 绑定 0.0.0.0：允许局域网内手机访问；Windows 首次可能弹防火墙允许提示
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
