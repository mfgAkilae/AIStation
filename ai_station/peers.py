"""Opt-in inference peers. Only the configured model and origin are used."""

from dataclasses import dataclass
import http.client
import json
import logging
import os
import re
import time
from urllib.parse import urlsplit


@dataclass
class Peer:
    name: str
    origin: str
    model: str
    aliases: tuple
    capacity: int
    context: int
    key_env: str
    active: int = 0
    retry_at: float = 0

    @property
    def alias(self):
        return "station/host/" + self.name

    def snapshot(self):
        return dict(id=self.alias, model=self.model, active=self.active, slots=self.capacity,
                    context=self.context, overflow=self.aliases,
                    state="missing key" if self.key_env and not os.getenv(self.key_env) else
                    "cooldown" if self.retry_at > time.monotonic() else
                    "busy" if self.active >= self.capacity else "available")

    def connect(self):
        url = urlsplit(self.origin)
        cls = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
        conn = cls(url.hostname, url.port, timeout=5)
        conn.connect()
        conn.sock.settimeout(180)
        return conn


def parse(data, aliases):
    if not isinstance(data, list) or len(data) > 16:
        raise ValueError("Expected up to 16 peers")
    result = {}
    for item in data:
        if not isinstance(item, dict) or set(item) - {"name", "origin", "model", "overflow", "slots", "context", "key_env"}:
            raise ValueError("Invalid peer fields")
        name, origin, model = (item[k] for k in ("name", "origin", "model"))
        url = urlsplit(origin)
        slots, context = item.get("slots", 1), item.get("context", 4096)
        key = item.get("key_env", "")
        overflow = item.get("overflow", [])
        if (not re.fullmatch("[a-z][a-z0-9-]{0,39}", name)
                or not isinstance(model, str) or not model.strip() or model.startswith("station/")
                or not url.hostname or url.username is not None or url.path not in ("", "/")
                or url.query or url.fragment or url.port == 0
                or (url.scheme != "https" and not (url.scheme == "http" and url.hostname in ("127.0.0.1", "::1")))
                or type(slots) is not int or not 1 <= slots <= 128
                or type(context) is not int or not 512 <= context <= 2**24
                or not isinstance(overflow, list) or any(a not in aliases or a == "station/vision" for a in overflow)
                or not isinstance(key, str) or (key and not re.fullmatch("AI_STATION_PEER_[A-Z0-9_]+", key))):
            raise ValueError("Invalid peer configuration")
        peer = Peer(name, origin, model, tuple(overflow), slots, context, key)
        if peer.alias in result:
            raise ValueError("Duplicate peer")
        result[peer.alias] = peer
    return result


def load(config, aliases):
    path = config.save_path().with_suffix(".peers.json")
    try:
        return parse(json.loads(path.read_text(encoding="utf-8")), aliases)
    except FileNotFoundError:
        return {}
    except (OSError, KeyError, TypeError, ValueError, AttributeError, RecursionError):
        logging.getLogger(__name__).warning("Invalid inference peer file. Remote inference disabled.")
        return {}
