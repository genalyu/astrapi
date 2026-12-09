"""Unix-socket transport for a configured Astra planning worker."""
import json
import socket


def request(endpoint, packet, timeout=450):
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as client:
        client.settimeout(timeout)
        client.connect(str(endpoint))
        client.sendall(json.dumps(packet).encode()+b"\n")
        with client.makefile("rb") as stream:
            reply=json.loads(stream.readline(1<<20))
    if "error" in reply: raise RuntimeError(reply["error"])
    return reply
