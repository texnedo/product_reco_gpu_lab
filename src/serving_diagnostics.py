"""Opt-in JSONL diagnostics for comparing inference runs."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


def fingerprint(value: object) -> str:
    """Hash structured inputs without retaining prompt token IDs in logs."""
    encoded = json.dumps(value, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("ascii")).hexdigest()


class ServingDiagnostics:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = uuid4().hex
        self.handler = logging.FileHandler(path, encoding="utf-8")
        self.logger = logging.Logger("esci-serving-diagnostics", logging.INFO)
        self.logger.addHandler(self.handler)

    def write(self, event: str, **fields: object) -> None:
        self.logger.info(
            "%s",
            json.dumps({
                "event": event,
                "run_id": self.run_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                **fields,
            }),
        )

    def close(self) -> None:
        self.handler.close()
