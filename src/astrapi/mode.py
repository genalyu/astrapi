"""Shared rollout and trainer configuration."""

import os


def stream_anchors():
    value = os.getenv("ASTRAPI_STREAM_ANCHORS", "1").strip().lower()
    if value not in {"1", "0", "true", "false", "on", "off"}:
        raise ValueError("ASTRAPI_STREAM_ANCHORS must be 1 or 0")
    return value in {"1", "true", "on"}
