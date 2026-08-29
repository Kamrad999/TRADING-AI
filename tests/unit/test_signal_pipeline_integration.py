"""Regression test for SignalPipeline market data integration.

This test verifies that SignalPipeline correctly handles MARKET_DATA_RECEIVED
events through its internal event subscription, without requiring external
manual intervention or non-existent methods.

This is a regression test for the bug where app.py was calling
signal_pipeline.process_market_data() which didn't exist.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from decimal import Decimal

from amatix.core.event_bus_v2 import HardenedEventBusV2
from amatix.core.event_models import EventType
from amatix.data.market.models import OHLCV, Symbol
from amatix.signals.engines.momentum_engine import MomentumEngine
from amatix.signals.pipeline import SignalPipeline


async def test_signal_pipeline_auto_processes_market_data() -> None:
    """Verify SignalPipeline automatically processes market data via event subscription."""
    event_bus = HardenedEventBusV2(enable_journaling=False)
    await event_bus.start()

    # Create pipeline with engines
    pipeline = SignalPipeline(event_bus=event_bus)
    momentum_engine = MomentumEngine(event_bus=event_bus)
    await momentum_engine.initialize({})
    pipeline.register_engine(momentum_engine)

    # Track signals generated
    signals_received = []

    @event_bus.on(EventType.SIGNAL_GENERATED)
    async def on_signal(event) -> None:
        signals_received.append(event.payload)

    # Create market data event
    now = datetime.utcnow()
    bars = []
    prices = [100.0, 101.0, 102.0, 103.0, 104.0, 110.0, 115.0, 120.0, 125.0, 130.0]
    for i, price in enumerate(prices):
        bars.append(
            OHLCV(
                symbol=Symbol(base="AAPL", exchange="NASDAQ"),
                timestamp=now - timedelta(minutes=30 - i),
                open=Decimal(str(price)),
                high=Decimal(str(price + 1)),
                low=Decimal(str(price - 1)),
                close=Decimal(str(price)),
                volume=Decimal("1000"),
                source="alpaca",
            )
        )

    # Emit market data event (as the data provider would)
    await event_bus.emit_new(
        EventType.MARKET_DATA_RECEIVED,
        {
            "symbol": "AAPL",
            "bars": bars,
            "price": Decimal("130"),
        },
        source="test",
    )

    # Allow event processing
    await asyncio.sleep(0.1)

    # Verify signal was generated through the pipeline's automatic processing
    assert len(signals_received) > 0, "SignalPipeline should auto-process market data events"
    
    # Verify the signal contains expected data
    signal = signals_received[0]
    assert signal.get("symbol") == "AAPL"
    assert signal.get("direction") in ["long", "short"]
    assert signal.get("confidence", 0.0) > 0.0

    await event_bus.stop()


async def test_signal_pipeline_no_manual_intervention_required() -> None:
    """Verify that SignalPipeline doesn't require manual process_market_data() calls."""
    event_bus = HardenedEventBusV2(enable_journaling=False)
    await event_bus.start()

    pipeline = SignalPipeline(event_bus=event_bus)
    momentum_engine = MomentumEngine(event_bus=event_bus)
    await momentum_engine.initialize({})
    pipeline.register_engine(momentum_engine)

    # Verify the non-existent method is not present
    assert not hasattr(pipeline, "process_market_data"), \
        "SignalPipeline should not have process_market_data() method"

    # Verify the correct method exists
    assert hasattr(pipeline, "process"), \
        "SignalPipeline should have process() method"

    await event_bus.stop()


if __name__ == "__main__":
    asyncio.run(test_signal_pipeline_auto_processes_market_data())
    asyncio.run(test_signal_pipeline_no_manual_intervention_required())
    print("All regression tests passed!")
