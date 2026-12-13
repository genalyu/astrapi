"""Qwen4-Max multimodal planner using the DashScope compatible API."""

import json
import os
import urllib.request


def read_stream(response, model, on_row):
    text = ""
    count = 0
    decoder = json.JSONDecoder()
    cursor = None
    for line in response:
        if not line.startswith(b"data:"):
            continue
        raw = line[5:].strip()
        if raw == b"[DONE]":
            break
        event = json.loads(raw)
        if "error" in event or event.get("model", model) != model:
            raise ValueError("Invalid planner stream")
        if not event.get("choices"):
            continue
        text += event["choices"][0]["delta"].get("content") or ""
        if cursor is None:
            import re

            match = re.match(r'\s*\{\s*"anchors"\s*:\s*\[', text)
            if not match:
                continue
            cursor = match.end()
        while True:
            while cursor < len(text) and text[cursor] in " \n\r\t,":
                cursor += 1
            if cursor == len(text) or text[cursor] != "[":
                break
            try:
                row, cursor = decoder.raw_decode(text, cursor)
            except json.JSONDecodeError:
                break
            if len(row) != 7:
                raise ValueError("Invalid anchor width")
            if on_row({"anchor": row}) is False:
                return count
            count += 1
    if not count or count != len(json.loads(text)["anchors"]):
        raise ValueError("Incomplete anchor stream")
    return count


def request(planner, packet, *, timeout=180, on_row=None):
    if planner == "astra":
        if os.environ.get("ASTRA_SOCKET"):
            from .astra import request as call

            return call(os.environ["ASTRA_SOCKET"], packet)
        from .astra_worker import generate

        return generate(packet)
    if planner not in ("max", "qwen38"):
        raise ValueError(planner)
    text = packet["prompt"]
    content = [{"type": "text", "text": text}]
    for image in packet["images"]:
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64," + image},
            }
        )
    body = {
        "model": "qwen4-max",
        "messages": [{"role": "user", "content": content}],
        "enable_thinking": False,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "robot_plan",
                "strict": True,
                "schema": packet["schema"],
            },
        },
    }
    headers = {"Content-Type": "application/json"}
    if planner == "max":
        url = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
        headers["Authorization"] = "Bearer " + os.environ["DASHSCOPE_API_KEY"]
    else:
        url = os.environ["QWEN38_ENDPOINT"]
        body["model"] = os.getenv("QWEN38_MODEL", "Qwen3.8-27B")
        body.pop("enable_thinking")
        body["chat_template_kwargs"] = {"enable_thinking": False}
        if os.getenv("QWEN38_API_KEY"):
            headers["Authorization"] = "Bearer " + os.environ["QWEN38_API_KEY"]
    if on_row is not None:
        body["stream"] = True
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        if on_row is not None:
            return read_stream(response, body["model"], on_row)
        reply = json.load(response)
    if reply["model"] != body["model"]:
        raise ValueError("Unexpected planner model " + reply["model"])
    return json.loads(reply["choices"][0]["message"]["content"])
