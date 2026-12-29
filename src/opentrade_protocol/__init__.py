"""OpenTrade Protocol: Universal Strictly-Causal Trading Model I/O & Risk Standard (`opentrade-io-v1.0`).

Pure open standard (zero proprietary models, zero ML framework lock-in, NumPy-only):
  - Data contracts & hard causal guards (`CausalObservation`, `PolicyDecision`, `CausalLeakageError`)
  - Standardized model, feed & broker interfaces (`CausalPolicyModel`, `MarketFeed`, `Broker`, `CausalBarFeed`)
  - Exchange-agnostic downward risk projector (`RiskProjector`, `ROUND_FLOOR`, two-step reversal safety)
  - Automated protocol compliance & zero-lookahead verifiers (`verify_policy_compliance`, `verify_feed_zero_lookahead`)
"""

from .duplex import (
    DUPLEX_PROTOCOL_VERSION,
    DuplexChannel,
    DuplexSessionStats,
    EgressEvent,
    FullDuplexPolicyModel,
    FullDuplexSession,
    HalfDuplexAdapter,
    IngressEvent,
    StreamEnvelope,
)
from .interfaces import (
    Broker,
    CausalBarFeed,
    CausalPolicyModel,
    FlatPolicy,
    MarketFeed,
    RandomControlPolicy,
)
from .risk import RiskProjector, make_deterministic_client_id, round_floor_step, round_price_tick
from .schema import (
    CANONICAL_ACCOUNT_CHANNELS,
    CANONICAL_GLOBAL_CHANNELS,
    CANONICAL_GLOBAL_PARITY,
    CANONICAL_MARKET_CHANNELS,
    CANONICAL_MARKET_PARITY,
    CANONICAL_PORTFOLIO_CHANNELS,
    SCHEMA_VERSION,
    AccountSnapshot,
    CausalLeakageError,
    CausalObservation,
    ContractSpec,
    FillEvent,
    OrderIntent,
    OrderReceipt,
    PolicyDecision,
    PositionSnapshot,
    ProjectionAudit,
    RiskLimits,
)
from .verify import (
    ComplianceReport,
    DuplexComplianceReport,
    verify_duplex_compliance,
    verify_feed_zero_lookahead,
    verify_policy_compliance,
)

__version__ = "1.1.0"

__all__ = [
    "__version__",
    "SCHEMA_VERSION",
    "DUPLEX_PROTOCOL_VERSION",
    "CANONICAL_MARKET_CHANNELS",
    "CANONICAL_MARKET_PARITY",
    "CANONICAL_GLOBAL_CHANNELS",
    "CANONICAL_GLOBAL_PARITY",
    "CANONICAL_PORTFOLIO_CHANNELS",
    "CANONICAL_ACCOUNT_CHANNELS",
    "CausalLeakageError",
    "ContractSpec",
    "PositionSnapshot",
    "AccountSnapshot",
    "CausalObservation",
    "PolicyDecision",
    "RiskLimits",
    "OrderIntent",
    "OrderReceipt",
    "FillEvent",
    "ProjectionAudit",
    "CausalPolicyModel",
    "FlatPolicy",
    "RandomControlPolicy",
    "MarketFeed",
    "Broker",
    "CausalBarFeed",
    "RiskProjector",
    "round_floor_step",
    "round_price_tick",
    "make_deterministic_client_id",
    "StreamEnvelope",
    "IngressEvent",
    "EgressEvent",
    "DuplexChannel",
    "FullDuplexPolicyModel",
    "HalfDuplexAdapter",
    "DuplexSessionStats",
    "FullDuplexSession",
    "ComplianceReport",
    "DuplexComplianceReport",
    "verify_policy_compliance",
    "verify_duplex_compliance",
    "verify_feed_zero_lookahead",
]
