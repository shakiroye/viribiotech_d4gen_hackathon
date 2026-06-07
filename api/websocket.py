"""WebSocket connection manager -- broadcasts readings to all dashboard clients."""
from __future__ import annotations

import json
from typing import Set

from fastapi import WebSocket


class ConnectionManager:
    def __init__(self):
        self._active: Set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._active.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self._active.discard(ws)

    async def broadcast(self, payload: dict) -> None:
        message = json.dumps(payload, default=str)
        dead = set()
        for ws in self._active:
            try:
                await ws.send_text(message)
            except Exception:
                dead.add(ws)
        self._active -= dead

    @property
    def n_clients(self) -> int:
        return len(self._active)


manager = ConnectionManager()
