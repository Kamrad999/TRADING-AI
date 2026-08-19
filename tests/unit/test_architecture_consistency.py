from decimal import Decimal

from amatix.core.config import RiskConfig as CoreRiskConfig, Settings
from amatix.risk.models import RiskConfig


def test_risk_config_is_canonical_across_layers() -> None:
    assert CoreRiskConfig is RiskConfig


def test_settings_expose_risk_limits_via_nested_config() -> None:
    settings = Settings()

    assert settings.risk.max_position_size == Decimal("100000")
    assert settings.risk.max_position_pct == 0.20
    assert settings.risk.max_daily_drawdown == 0.025
