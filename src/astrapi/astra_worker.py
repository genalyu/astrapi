"""Run Codex locally or relay a planning call to the machine with the active login."""
import argparse
import base64
import json
import os
from pathlib import Path
import select
import socket
import subprocess
import sys
import tempfile


def generate(packet, executable="codex", model="gpt-6.2-astra", timeout=180):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root/"schema.json").write_text(json.dumps(packet["schema"]))
        images = []
        for i, encoded in enumerate(packet["images"]):
            path = root/f"view{i}.jpg"
            path.write_bytes(base64.b64decode(encoded, validate=True))
            images.extend(["-i", str(path)])
        cmd = [executable,"exec","--ephemeral","--skip-git-repo-check","--sandbox","read-only",
               "-m",model,"-c",'model_reasoning_effort="low"', "--output-schema",str(root/"schema.json"),
               "-o",str(root/"answer.json"),*images,"-"]
        result = subprocess.run(cmd, input=packet["prompt"], text=True, cwd=root, capture_output=True,
                                timeout=timeout)
        if result.returncode:
            errors = [s for s in result.stderr.splitlines() if s.startswith("ERROR:")]
            raise RuntimeError((errors[-1] if errors else f"Codex exited {result.returncode}")[:400])
        return json.loads((root/"answer.json").read_text())


def relay(endpoint):
    # SSH stdio is the only route to the authenticated worker. Bind privately.
    os.umask(0o077)
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(endpoint)
        try:
            listener.listen(1)
            while True:
                ready, _, _ = select.select([listener, sys.stdin.buffer], [], [])
                if sys.stdin.buffer in ready:
                    return
                conn, _ = listener.accept()
                with conn, conn.makefile("rb") as stream:
                    line = stream.readline(8 << 20)
                    if not line.endswith(b"\n"):
                        continue
                    sys.stdout.buffer.write(line)
                    sys.stdout.buffer.flush()
                    answer = sys.stdin.buffer.readline(1<<20)
                    if not answer:
                        return
                    try:
                        conn.sendall(answer)
                    except BrokenPipeError:
                        pass
        finally:
            os.unlink(endpoint)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--listen")
    p.add_argument("--model", default="gpt-6.2-astra")
    p.add_argument("command", nargs=argparse.REMAINDER, help="SSH command starting remote --listen")
    args = p.parse_args()
    if args.listen:
        return relay(args.listen)
    if not args.command:
        p.error("Provide --listen or an SSH relay command")
    with subprocess.Popen(args.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as ssh:
        for line in ssh.stdout:
            try:
                reply = generate(json.loads(line), model=args.model)
            except Exception as exc:
                reply = {"error":str(exc)}
            ssh.stdin.write(json.dumps(reply)+"\n")
            ssh.stdin.flush()


if __name__ == "__main__":
    main()
