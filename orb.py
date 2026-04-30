"""Orb State Manager — Broadcasts pipeline state via WebSocket"""

import asyncio
import logging
from enum import Enum
from typing import Set

from fastapi import WebSocket

logger = logging.getLogger(__name__)


class PipelineState(str, Enum):
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"


class OrbStateManager:
    """Manages orb state and broadcasts changes to connected WebSocket clients."""

    def __init__(self):
        self.state = PipelineState.IDLE
        self.connections: Set[WebSocket] = set()

    def add_connection(self, ws: WebSocket):
        self.connections.add(ws)

    def remove_connection(self, ws: WebSocket):
        self.connections.discard(ws)

    async def set_state(self, new_state: PipelineState):
        """Update state and broadcast to all clients."""
        if self.state == new_state:
            return
        old = self.state
        self.state = new_state
        logger.info("Orb state: %s → %s", old.value, new_state.value)
        await self._broadcast({"type": "orb_state", "state": new_state.value})

    async def send_to_all(self, message: dict):
        """Send arbitrary JSON message to all connected clients."""
        await self._broadcast(message)

    async def _broadcast(self, message: dict):
        """Send message to all connected WebSockets."""
        disconnected = set()
        for ws in self.connections:
            try:
                await ws.send_json(message)
            except Exception:
                disconnected.add(ws)

        self.connections -= disconnected

    @property
    def current_state(self) -> PipelineState:
        return self.state


# Singleton
orb_manager = OrbStateManager()
