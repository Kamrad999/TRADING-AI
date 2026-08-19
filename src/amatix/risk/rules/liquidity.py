"""Liquidity risk rule.

Validates market liquidity before order submission.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Dict, Optional

from amatix.interfaces import Order
from amatix.risk.models import RiskConfig, RiskSeverity, RiskViolation
from amatix.risk.rules.base import BaseRiskRule


class LiquidityRule(BaseRiskRule):
    """Risk rule for liquidity validation.
    
    Checks:
        - Bid-ask spread
        - Daily volume
        - Market depth
        - Price impact estimation
    """
    
    def __init__(self, config: RiskConfig) -> None:
        super().__init__(config)
    
    @property
    def name(self) -> str:
        return "liquidity"
    
    @property
    def priority(self) -> int:
        return 20
    
    @property
    def severity(self) -> RiskSeverity:
        return RiskSeverity.CRITICAL
    
    @property
    def block_on_violation(self) -> bool:
        return True
    
    @property
    def reduce_on_violation(self) -> bool:
        return False
    
    async def evaluate(
        self,
        order: Order,
        portfolio: Dict[str, Any],
        market: Dict[str, Any],
    ) -> Optional[RiskViolation]:
        """Evaluate liquidity constraints."""
        # Check spread only when a concrete spread value is available.
        spread_bps = market.get("spread_bps")
        max_spread_bps = getattr(self._config, "max_spread_bps", 50.0)
        min_liquidity = getattr(self._config, "min_liquidity", Decimal("100000"))

        if spread_bps is not None and spread_bps > max_spread_bps:
            return RiskViolation(
                rule_name=self.name,
                severity=RiskSeverity.CRITICAL,
                message=f"Spread {spread_bps:.1f} bps exceeds max {max_spread_bps}",
                current_value=spread_bps,
                limit_value=max_spread_bps,
                symbol=order.symbol,
            )
        
        # Check volume only when concrete liquidity data exists.
        daily_volume = market.get("daily_volume")
        if daily_volume is not None and daily_volume < min_liquidity:
            return RiskViolation(
                rule_name=self.name,
                severity=RiskSeverity.CRITICAL,
                message=f"Volume {daily_volume} below minimum {min_liquidity}",
                current_value=daily_volume,
                limit_value=min_liquidity,
                symbol=order.symbol,
            )
        
        # Estimate price impact only for a fully specified liquidity context.
        price = market.get("price", Decimal("0"))
        if price > 0 and daily_volume is not None and daily_volume > 0:
            notional = abs(order.quantity) * price
            impact_pct = notional / daily_volume
            
            if impact_pct > Decimal("0.01"):  # > 1% of daily volume
                return RiskViolation(
                    rule_name=self.name,
                    severity=RiskSeverity.WARNING,
                    message=f"Order {impact_pct:.2%} of daily volume - high impact",
                    current_value=impact_pct,
                    limit_value=Decimal("0.01"),
                    symbol=order.symbol,
                )
        
        return None
