"""Qwen4-Max multimodal planner using the DashScope compatible API."""

import json
import os
import urllib.request


def request(planner, packet, *, timeout=180):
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
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        reply = json.load(response)
    if reply["model"] != body["model"]:
        raise ValueError("Unexpected planner model " + reply["model"])
    return json.loads(reply["choices"][0]["message"]["content"])
