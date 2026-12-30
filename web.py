"""이 컴퓨터 안에서만 열리는 작은 웹 서버. 주소의 첫 칸이 열쇠이고, 열쇠가 다르면 아무것도 알려 주지 않는다."""
import dataclasses
import hmac
import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl, unquote, urlsplit

LOCAL, LONGEST_REQUEST = "127.0.0.1", 10_000
GUARD = {
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "default-src 'self' 'unsafe-inline'",   # 화면이 바깥 주소를 부르지 못하게 막는다
}


@dataclasses.dataclass
class Reply:
    body: bytes
    kind: str = "application/json; charset=utf-8"
    status: HTTPStatus = HTTPStatus.OK
    keep: int = 0   # 브라우저가 기억해 둘 시간(초)

    @classmethod
    def data(cls, value, status=HTTPStatus.OK):
        return cls(json.dumps(value, ensure_ascii=False).encode(), status=status)


MISSING = Reply.data({}, HTTPStatus.NOT_FOUND)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"   # 윈도우에서는 켜 두면 쓰고 있는 번호를 빼앗는다


class Site:
    """pages[이름](나머지 주소, 질의) 와 receive(내용) 이 Reply 를 돌려준다."""

    def __init__(self, secret, pages, receive):
        self.secret, self.pages, self.receive = secret, pages, receive

    def find(self, host, target, port):
        address = urlsplit(target)
        _, secret, *rest = unquote(address.path).split("/") + [""]
        if host != f"{LOCAL}:{port}" or not hmac.compare_digest(secret.encode(), self.secret.encode()):
            return None
        return rest[0], [part for part in rest[1:] if part], dict(parse_qsl(address.query))

    def open(self, preferred):
        site = self

        class Visitor(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def answer(self, make):
                found = site.find(self.headers.get("Host"), self.path, self.server.server_port)
                try:
                    reply = make(*found) if found else MISSING
                except (ValueError, KeyError, TypeError) as problem:
                    reply = Reply.data({"error": f"잘못된 요청: {problem}"}, HTTPStatus.BAD_REQUEST)
                head = GUARD | {"Content-Type": reply.kind, "Content-Length": len(reply.body), "Cache-Control": f"private, max-age={reply.keep}" if reply.keep else "no-store"}
                try:
                    self.send_response(reply.status)
                    for name, value in head.items():
                        self.send_header(name, str(value))
                    self.end_headers()
                    self.wfile.write(reply.body)
                except ConnectionError:
                    self.close_connection = True   # 사진을 넘기다 그만 본 경우

            def do_GET(self):
                self.answer(lambda name, rest, query: site.pages[name](rest, query) if name in site.pages else MISSING)

            def do_POST(self):
                size = int(self.headers.get("Content-Length", 0))
                if size > LONGEST_REQUEST:
                    self.close_connection = True
                    return self.answer(lambda *_: MISSING)
                sent = self.rfile.read(size)
                self.answer(lambda name, *_: site.receive(json.loads(sent)) if name == "act" else MISSING)

            def log_request(self, *_):
                """주소에 열쇠가 들어 있어 기록하지 않는다."""

        for port in (preferred, 0):   # 쓰던 번호가 차 있으면 빈 번호를 받는다
            try:
                server = Server((LOCAL, port), Visitor)
                return server, f"http://{LOCAL}:{server.server_port}/{self.secret}/"
            except OSError:
                if not port:
                    raise
