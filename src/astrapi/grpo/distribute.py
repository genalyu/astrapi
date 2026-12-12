"""Serve immutable GRPO weight shards over the authenticated cluster network."""

from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import hmac, os, re, ssl
from pathlib import Path
from . import rpc


class Shards(SimpleHTTPRequestHandler):
    def do_GET(self):
        if not hmac.compare_digest(self.headers.get("Authorization", ""), rpc.key()):
            return self.send_error(403)
        if not re.fullmatch(
            r"/export/[0-9]+/(?:manifest\.json|part-[0-9]+\.safetensors)", self.path
        ):
            return self.send_error(404)
        super().do_GET()

    def do_HEAD(self):
        self.send_error(403)


def main():
    root = Path(os.environ["CLUSTER_DIR"]).resolve()
    os.chdir(root)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain("server.crt", "server.key")
    with ThreadingHTTPServer((os.environ["TRAIN_HOST"], 24689), Shards) as server:
        server.socket = ctx.wrap_socket(server.socket, server_side=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
