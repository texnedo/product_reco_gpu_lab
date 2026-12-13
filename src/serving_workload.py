"""Shared HTTP and workload helpers for the ESCI serving tools."""

from __future__ import annotations

import json
import random
from http.client import IncompleteRead
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class ServerUnavailable(RuntimeError):
    """A transient failure that requires reloading the query bank."""


def request_json(
    method: str, url: str, timeout_seconds: float, payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(
        url, data=body, method=method,
        headers={
            "Accept": "application/json",
            **({"Content-Type": "application/json"} if body is not None else {}),
        },
    )
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        if exc.code in (502, 503, 504):
            raise ServerUnavailable(f"HTTP {exc.code} from {url}") from exc
        response_body = exc.read().decode("utf-8", errors="replace")
        if exc.code == 404 and "Query is not in the startup sample" in response_body:
            raise ServerUnavailable(f"The server query bank changed at {url}") from exc
        raise RuntimeError(f"HTTP {exc.code} from {url}: {response_body}") from exc
    except (URLError, ConnectionError, TimeoutError, IncompleteRead) as exc:
        raise ServerUnavailable(f"Connection to {url} failed: {exc}") from exc


def query_texts(response: dict[str, Any]) -> list[str]:
    queries = response.get("queries")
    if not isinstance(queries, list):
        raise RuntimeError("GET /queries response has no queries list")
    result = []
    for item in queries:
        value = item.get("query") if isinstance(item, dict) else item
        if not isinstance(value, str) or not value.strip():
            raise RuntimeError(f"Invalid query entry: {item!r}")
        result.append(value)
    return result


def read_query_file(path: Path) -> list[str]:
    queries = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(queries, list) or not queries
        or any(not isinstance(query, str) or not query.strip() for query in queries)
        or len(set(queries)) != len(queries)
    ):
        raise ValueError(f"{path}: expected a nonempty JSON array of distinct query strings")
    return queries


def seeded_query_order(queries: list[str], seed: int) -> list[str]:
    ordered = sorted(queries)
    random.Random(seed).shuffle(ordered)
    return ordered
