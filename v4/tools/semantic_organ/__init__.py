"""SynapticContinuum V4 — Independently Stateful Semantic Model Organ Service."""

from .protocol import (
    FRAME_CAP_BYTES,
    FRAME_MAGIC,
    FRAME_VERSION,
    MSG_ACK,
    MSG_FEEDBACK,
    MSG_HELLO,
    MSG_QUERY,
    MSG_RESPONSE,
    STATUS_BUSY,
    STATUS_ERROR_UNKNOWN,
    STATUS_INCOMPATIBLE,
    STATUS_OK,
    STATUS_REFUSED,
    STATUS_TIMEOUT,
)

__all__ = [
    "FRAME_CAP_BYTES",
    "FRAME_MAGIC",
    "FRAME_VERSION",
    "MSG_ACK",
    "MSG_FEEDBACK",
    "MSG_HELLO",
    "MSG_QUERY",
    "MSG_RESPONSE",
    "STATUS_BUSY",
    "STATUS_ERROR_UNKNOWN",
    "STATUS_INCOMPATIBLE",
    "STATUS_OK",
    "STATUS_REFUSED",
    "STATUS_TIMEOUT",
]
