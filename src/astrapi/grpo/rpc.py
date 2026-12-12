"""One trusted cluster, TLS and authenticated JSON. Never unpickle remote inputs."""

import hmac
import json
import os
import socket
import ssl
import traceback
from pathlib import Path

LIMIT = 128 << 20


def send(sock, body):
    data = json.dumps(body, allow_nan=False, separators=(",", ":")).encode()
    if len(data) > LIMIT:
        raise ValueError("RPC too large")
    sock.sendall(len(data).to_bytes(8, "big") + data)


def read(sock):
    with sock.makefile("rb") as f:
        return read_frame(f)


def read_frame(f):
    n = int.from_bytes(f.read(8), "big")
    if not 0 < n <= LIMIT:
        raise ValueError("Invalid RPC size")
    return json.loads(f.read(n))


def key():
    return (Path(os.environ["CLUSTER_DIR"]) / "token").read_text().strip()


def call(host, port, *, on_row=None, **body):
    ctx = ssl.create_default_context(
        cafile=str(Path(os.environ["CLUSTER_DIR"]) / "server.crt")
    )
    with (
        socket.create_connection((host, port), timeout=21600) as raw,
        ctx.wrap_socket(raw, server_hostname=host) as sock,
    ):
        sock.settimeout(21600)
        send(sock, [key(), body])
        # Keep one buffered reader for the whole stream, including coalesced frames.
        with sock.makefile("rb") as f:
            while True:
                reply = read_frame(f)
                if "row" not in reply:
                    break
                if on_row is None:
                    raise ValueError("Unexpected row")
                if on_row(reply["row"]) is False:
                    return None
                sock.sendall(b"+")
    if "error" in reply:
        raise RuntimeError(reply["error"])
    return reply["ok"]


def serve(host, port, handle, workers=1):
    from concurrent.futures import ThreadPoolExecutor

    root = Path(os.environ["CLUSTER_DIR"])
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(root / "server.crt", root / "server.key")

    def serve_one(raw):
        try:
            with raw, ctx.wrap_socket(raw, server_side=True) as sock:
                sock.settimeout(21600)
                secret, body = read(sock)
                if not hmac.compare_digest(secret, key()):
                    return
                try:
                    if body.pop("_stream", False):

                        def publish(row):
                            send(sock, dict(row=row))
                            if sock.recv(1) != b"+":
                                raise ConnectionAbortedError("stream closed")

                        body["publish"] = publish
                    send(sock, dict(ok=handle(**body)))
                except (ConnectionAbortedError, BrokenPipeError, ConnectionResetError):
                    return
                except Exception as exc:
                    traceback.print_exc()
                    send(sock, dict(error=str(exc)[:500]))
        except (ValueError, OSError):
            traceback.print_exc()

    with ThreadPoolExecutor(workers) as pool:
        with socket.create_server((host, port)) as server:
            print("ready", host, port, flush=True)
            while True:
                raw, _ = server.accept()
                pool.submit(serve_one, raw)
