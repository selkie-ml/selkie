"""Run the threaded HTTP server on loopback or local pipes in restricted environments."""
from contextlib import contextmanager
from http.client import HTTPConnection
import json
import os
import socket
import threading

from selkie.serve import EchoServeEngine, create_server, server


class _Pipe:
    """Duplex test transport for sandboxes without socket send or bind."""
    def __init__(self, reader, writer):
        self.reader = os.fdopen(reader, "rb")
        self.writer = os.fdopen(writer, "wb", buffering=0)

    def makefile(self, mode, buffering=-1):
        return os.fdopen(os.dup(self.reader.fileno()), mode, buffering)

    def sendall(self, data):
        self.writer.write(data)

    def close(self):
        self.reader.close()
        self.writer.close()

    def shutdown(self, how):
        self.writer.close()

    def settimeout(self, timeout):
        pass

    def setsockopt(self, level, option, value):
        # HTTPConnection enables TCP_NODELAY after connecting.
        assert (level, option) == (socket.IPPROTO_TCP, socket.TCP_NODELAY)


class _Client:
    def __init__(self, httpd, paired):
        self.server, self.paired = httpd, paired

    def connect(self):
        conn = HTTPConnection(*self.server.server_address, timeout=5)
        if self.paired:
            conn.sock = self.pipe_connection(self.server.server_address)
        return conn

    def pipe_connection(self, address, timeout=None, source_address=None):
        assert address == self.server.server_address
        request, writer = os.pipe()
        response, reply = os.pipe()
        peer = _Pipe(request, reply)
        self.server.process_request(peer, ("localhost", 0))
        return _Pipe(response, writer)

    def __call__(self, path, body=None, *, method=None, headers=None, status=200):
        conn = self.connect()
        try:
            if body is not None and not isinstance(body, bytes):
                body = json.dumps(body).encode()
            conn.request(method or ("GET" if body is None else "POST"), path, body, headers or {})
            resp = conn.getresponse()
            raw = resp.read()
            assert resp.status == status, raw
            assert resp.headers.get("Access-Control-Allow-Origin") == self.server.cors_origin
            if resp.headers.get_content_type() == "text/event-stream":
                assert resp.headers["Cache-Control"] == "no-cache"
                assert resp.headers["X-Accel-Buffering"] == "no"
                assert resp.headers["Connection"] == "close"
                chunks = raw.decode().split("\n\n")
                assert chunks[-2:] == ["data: [DONE]", ""]
                assert all(chunk.startswith("data: ") for chunk in chunks[:-2])
                return [json.loads(chunk[6:]) for chunk in chunks[:-2]]
            if status == 204:
                assert not raw
                return resp.headers
            if status == 405:
                assert "OPTIONS" in resp.headers["Allow"]
            obj = json.loads(raw)
            if status == 503:
                assert {"message", "type", "param", "code"} <= obj["error"].keys()
            elif status >= 400:
                assert set(obj["error"]) == {"message", "type", "param", "code"}
            return obj
        finally:
            conn.close()


@contextmanager
def running(engine=None, api_key=None, cors_origin=None):
    engine = engine or EchoServeEngine("test", max_model_len=128)
    try:
        httpd = create_server(engine, port=0, api_key=api_key, cors_origin=cors_origin)
    except PermissionError:
        # Some sandboxes deny bind and AF_INET. Exercise the same threaded
        # dispatch and HTTP wire protocol over a pair of local pipes.
        class PairedServer(server._Server):
            address_family = socket.AF_UNIX

            def server_bind(self):
                pass

            def server_activate(self):
                pass

        httpd = PairedServer(("localhost", 0), engine, api_key, cors_origin)
        with httpd:
            yield _Client(httpd, True)
    else:
        with httpd:
            thread = threading.Thread(target=httpd.serve_forever, args=(0.02,), daemon=True)
            thread.start()
            try:
                yield _Client(httpd, False)
            finally:
                httpd.shutdown()
                thread.join(timeout=2)
                assert not thread.is_alive()
