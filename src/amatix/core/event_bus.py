"""Backward-compatible event bus entry point.

This module preserves the older ``EventBus`` import path used by the
existing test suite while delegating to the hardened event bus
implementation that the runtime now uses.
"""

from __future__ import annotations

from amatix.core.event_bus_v2 import HardenedEventBusV2


class EventBus(HardenedEventBusV2):
    """Compatibility wrapper for the hardened event bus implementation."""

    def __init__(self, enable_journaling: bool = True, max_queue_size: int = 10_000, max_subscribers: int = 1000) -> None:
        super().__init__(
            enable_journaling=enable_journaling,
            max_queue_size=max_queue_size,
            max_subscribers=max_subscribers,
        )
