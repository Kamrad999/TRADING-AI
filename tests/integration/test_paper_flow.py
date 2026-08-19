from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from decimal import Decimal
from uuid import uuid4

from amatix.core.event_models import EventType
from amatix.core.event_bus_v2 import HardenedEventBusV2
from amatix.data.market.models import OHLCV, Symbol
from amatix.execution.oms.order_manager_hardened import HardenedOrderManager
from amatix.interfaces import Order, OrderSide, OrderType
from amatix.portfolio.manager import PortfolioManager
from amatix.risk.engine import RiskEngine
from amatix.risk.models import RiskConfig
from amatix.signals.engines.momentum_engine import MomentumEngine
from amatix.signals.pipeline import SignalPipeline


async def test_paper_market_data_to_portfolio_flow() -> None:
    event_bus = HardenedEventBusV2(enable_journaling=False)
    await event_bus.start()

    order_manager = HardenedOrderManager(event_bus=event_bus, max_active_orders=100, enable_reconciliation=False)
    await order_manager.initialize()

    risk_engine = RiskEngine(event_bus=event_bus, config=RiskConfig(max_position_size=Decimal("100000"), max_position_pct=0.50))
    await risk_engine.initialize()

    portfolio_manager = PortfolioManager(event_bus=event_bus, initial_cash=Decimal("100000"))

    pipeline = SignalPipeline(event_bus=event_bus)
    momentum_engine = MomentumEngine(event_bus=event_bus)
    await momentum_engine.initialize({})
    pipeline.register_engine(momentum_engine)

    seen_signals: list[dict] = []
    created_orders: list[object] = []

    @event_bus.on(EventType.SIGNAL_GENERATED)
    async def on_signal(event) -> None:
        seen_signals.append(event.payload)
        symbol_str = event.payload.get("symbol")
        direction = event.payload.get("direction")
        confidence = float(event.payload.get("confidence", 0.0))
        if not symbol_str or confidence < 0.6:
            return

        order = Order(
            symbol=Symbol(base=symbol_str, exchange="NASDAQ"),
            side=OrderSide.BUY if direction == "long" else OrderSide.SELL,
            quantity=Decimal("100"),
            order_type=OrderType.MARKET,
        )
        assessment = await risk_engine.assess_order(order, {}, {"price": Decimal("100")})
        if assessment.verdict.name != "APPROVED":
            return

        entry = await order_manager.create_order(symbol=symbol_str, side="buy", quantity=Decimal("100"), order_type="market")
        await order_manager.mark_submitted(entry.order_id, broker_order_id=f"paper-{uuid4().hex[:8]}")
        await order_manager.update_fill(
            entry.order_id,
            execution_id=f"exec-{uuid4().hex[:8]}",
            filled_quantity=Decimal("100"),
            filled_price=Decimal("100.00"),
            commission=Decimal("0"),
        )
        created_orders.append(entry)

    now = datetime.utcnow()
    bars = []
    prices = [100.0, 101.0, 102.0, 103.0, 104.0, 110.0, 115.0, 120.0, 125.0, 130.0, 135.0, 140.0]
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
            )
        )

    await event_bus.emit_new(
        EventType.MARKET_DATA_RECEIVED,
        {"symbol": "AAPL", "bars": bars, "price": Decimal("140")},
        source="test",
    )
    await asyncio.sleep(0.1)

    assert seen_signals, "A signal should be generated from market data"
    assert created_orders, "A paper order should be created from the signal"

    order = await order_manager.get_order(created_orders[0].order_id)
    assert order is not None
    assert order.is_filled is True

    position = portfolio_manager.get_position("AAPL")
    assert position is not None
    assert position.quantity == Decimal("100")

    await order_manager.shutdown()
    await event_bus.stop()
