"""Qwen4-Max multimodal planner using the DashScope compatible API."""
import json
import os
import urllib.request


def generate(packet, *, timeout=180):
    text = packet["prompt"]
    content = [{"type": "text", "text": text}]
    for image in packet["images"]:
        content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + image}})
    body = {"model": "qwen4-max", "messages": [{"role": "user", "content": content}],
            "enable_thinking": False, "response_format": {"type": "json_schema", "json_schema": {
                "name": "robot_plan", "strict": True, "schema": packet["schema"]}}}
    req = urllib.request.Request("https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json",
                                 "Authorization": "Bearer " + os.environ["DASHSCOPE_API_KEY"]})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        reply = json.load(response)
    if reply["model"] != body["model"]:
        raise ValueError("Unexpected planner model " + reply["model"])
    return json.loads(reply["choices"][0]["message"]["content"])
