"""Portfolio intelligence foundation for AMATIS.

Institutional-grade portfolio management with:
    - Exposure aggregation
    - Risk parity allocation
    - Dynamic position sizing
    - Capital allocation engine
"""

from amatix.portfolio.manager import PortfolioManager

__all__ = ["PortfolioManager"]

try:
    from amatix.portfolio.analytics import PortfolioAnalytics  # type: ignore
    __all__.append("PortfolioAnalytics")
except ImportError:
    PortfolioAnalytics = None  # type: ignore[assignment]

try:
    from amatix.portfolio.allocation import CapitalAllocator  # type: ignore
    __all__.append("CapitalAllocator")
except ImportError:
    CapitalAllocator = None  # type: ignore[assignment]

try:
    from amatix.portfolio.sizing import PositionSizer  # type: ignore
    __all__.append("PositionSizer")
except ImportError:
    PositionSizer = None  # type: ignore[assignment]

try:
    from amatix.portfolio.exposure import ExposureMonitor  # type: ignore
    __all__.append("ExposureMonitor")
except ImportError:
    ExposureMonitor = None  # type: ignore[assignment]
