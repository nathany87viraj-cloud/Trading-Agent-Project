"""
The council roster: 20 agents, 10 bull and 10 bear.

The deliberate parallel to `universe.py` -- that file says which 20 stocks,
this one says which 20 agents. Both are configuration data, both are pure
Python with no I/O, and both are meant to be edited by hand.

ARCHITECTURE.md section 1.1 calls for a "hybrid council of 20" whose members
"fail in different, decorrelated ways". Ten bulls that all read the same
P/E and all reason with the same model do NOT fail differently -- they fail
together, which is the worst possible property for a council, because
unanimous agreement then looks like strong evidence when it is really one
opinion counted twenty times.

So each side's ten mandates are pinned to different, mostly non-overlapping
evidence, and each is asked a different question:

    bulls                                bears
    ─────────────────────────────        ─────────────────────────────
    value        cheap vs earnings       valuation-risk  priced for perfection
    quality      durable returns         margin-erosion  returns decaying
    growth       accelerating top line   growth-stall    deceleration
    income       dividend is durable     dividend-trap   payout unsustainable
    momentum     trend persists          trend-break     trend has rolled over
    reversion    oversold vs itself      crowding        overextended vs itself
    sector       leads its sector        sector-headwind lags its sector
    catalyst     news flow is turning    news-risk       news flow is adverse
    balance      balance sheet capacity  leverage        balance sheet fragility
    defensive    compounds through vol   fragility       breaks in a drawdown

Each pair shares a signal but asks the opposite question of it, which is
what makes the debate substantive: the bull and bear looking at
`DEBT_TO_EQUITY` are reading the same number and genuinely disagreeing about
what it implies, rather than talking past each other about different numbers.

`AgentFamily` is spread on purpose (section 1.1's decorrelation argument):
the mandates that reduce to a computable screen are QUANT, the ones that
need to read prose are LLM, and the two that exist to attack whatever
consensus forms are ADVERSARIAL.
"""
from __future__ import annotations

from invest_platform.domain.enums import AgentFamily, DebateStance, RiskProfile, Signal
from invest_platform.domain.models.mandate import AgentMandate

_S = Signal
_BULL, _BEAR = DebateStance.BULL, DebateStance.BEAR
_QUANT, _LLM, _ADVERSARIAL = AgentFamily.QUANT, AgentFamily.LLM, AgentFamily.ADVERSARIAL
_AVERSE, _NEUTRAL, _SEEKING = RiskProfile.AVERSE, RiskProfile.NEUTRAL, RiskProfile.SEEKING


BULL_MANDATES: tuple[AgentMandate, ...] = (
    AgentMandate(
        key="bull-value",
        display_name="Value (bull)",
        stance=_BULL, family=_QUANT, risk_profile=_NEUTRAL,
        thesis="The multiple is low relative to earnings power, so the market is "
               "underpaying for profits it is already receiving.",
        primary_signals=(_S.PE_RATIO, _S.ROE),
    ),
    AgentMandate(
        key="bull-quality",
        display_name="Quality (bull)",
        stance=_BULL, family=_QUANT, risk_profile=_AVERSE,
        thesis="Returns on equity are high and stable, indicating a durable "
               "advantage that compounds regardless of the entry multiple.",
        primary_signals=(_S.ROE, _S.DEBT_TO_EQUITY),
    ),
    AgentMandate(
        key="bull-growth",
        display_name="Growth (bull)",
        stance=_BULL, family=_LLM, risk_profile=_SEEKING,
        thesis="Revenue is accelerating and the forward multiple has not yet "
               "repriced for it.",
        primary_signals=(_S.PE_RATIO, _S.NEWS),
    ),
    AgentMandate(
        key="bull-income",
        display_name="Income (bull)",
        stance=_BULL, family=_QUANT, risk_profile=_AVERSE,
        thesis="The dividend is well covered and the yield compensates for the "
               "risk, so total return holds up even in a flat tape.",
        primary_signals=(_S.DIVIDEND, _S.ROE),
    ),
    AgentMandate(
        key="bull-momentum",
        display_name="Momentum (bull)",
        stance=_BULL, family=_QUANT, risk_profile=_SEEKING,
        thesis="The trend is intact and trends persist longer than mean-reversion "
               "intuition expects.",
        primary_signals=(_S.PRICE_TREND,),
    ),
    AgentMandate(
        key="bull-reversion",
        display_name="Mean reversion (bull)",
        stance=_BULL, family=_QUANT, risk_profile=_NEUTRAL,
        thesis="The drawdown from recent highs is larger than the change in "
               "fundamentals justifies, so price should snap back toward trend.",
        primary_signals=(_S.PRICE_TREND, _S.PE_RATIO),
    ),
    AgentMandate(
        key="bull-sector",
        display_name="Sector leadership (bull)",
        stance=_BULL, family=_QUANT, risk_profile=_NEUTRAL,
        thesis="It is outperforming its own sector, which is where relative "
               "strength shows up before it shows up in the absolute price.",
        primary_signals=(_S.SECTOR_TREND, _S.PRICE_TREND),
    ),
    AgentMandate(
        key="bull-catalyst",
        display_name="Catalyst (bull)",
        stance=_BULL, family=_LLM, risk_profile=_SEEKING,
        thesis="Recent news flow contains a concrete, dated catalyst the current "
               "price does not appear to reflect.",
        primary_signals=(_S.NEWS,),
    ),
    AgentMandate(
        key="bull-balance-sheet",
        display_name="Balance sheet capacity (bull)",
        stance=_BULL, family=_QUANT, risk_profile=_AVERSE,
        thesis="Low leverage leaves room to buy back stock, raise the dividend, or "
               "absorb a shock competitors cannot.",
        primary_signals=(_S.DEBT_TO_EQUITY, _S.DIVIDEND),
    ),
    AgentMandate(
        key="bull-contrarian",
        display_name="Contrarian (bull)",
        stance=_BULL, family=_ADVERSARIAL, risk_profile=_SEEKING,
        thesis="Exists to attack the bear consensus: whatever the short case rests "
               "on, find where it is already in the price.",
        primary_signals=(_S.NEWS, _S.PRICE_TREND, _S.PE_RATIO),
    ),
)


BEAR_MANDATES: tuple[AgentMandate, ...] = (
    AgentMandate(
        key="bear-valuation-risk",
        display_name="Valuation risk (bear)",
        stance=_BEAR, family=_QUANT, risk_profile=_AVERSE,
        thesis="The multiple already assumes flawless execution, so ordinary "
               "results are enough to cause a de-rating.",
        primary_signals=(_S.PE_RATIO, _S.ROE),
    ),
    AgentMandate(
        key="bear-margin-erosion",
        display_name="Margin erosion (bear)",
        stance=_BEAR, family=_QUANT, risk_profile=_NEUTRAL,
        thesis="Returns on equity are decaying relative to sector peers, so this is "
               "a company-specific loss of edge rather than an industry cycle.",
        primary_signals=(_S.ROE, _S.SECTOR_TREND),
    ),
    AgentMandate(
        key="bear-growth-stall",
        display_name="Growth stall (bear)",
        stance=_BEAR, family=_LLM, risk_profile=_NEUTRAL,
        thesis="Growth is decelerating while the stock is still priced as a growth "
               "asset -- the most expensive kind of disappointment.",
        primary_signals=(_S.PE_RATIO, _S.NEWS),
    ),
    AgentMandate(
        key="bear-dividend-trap",
        display_name="Dividend trap (bear)",
        stance=_BEAR, family=_QUANT, risk_profile=_AVERSE,
        thesis="The payout ratio leaves no cushion; the yield is high because the "
               "market doubts the dividend, not because it is a gift.",
        primary_signals=(_S.DIVIDEND, _S.DEBT_TO_EQUITY),
    ),
    AgentMandate(
        key="bear-trend-break",
        display_name="Trend break (bear)",
        stance=_BEAR, family=_QUANT, risk_profile=_NEUTRAL,
        thesis="The uptrend has already rolled over; the first leg down is rarely "
               "the last.",
        primary_signals=(_S.PRICE_TREND,),
    ),
    AgentMandate(
        key="bear-crowding",
        display_name="Crowding (bear)",
        stance=_BEAR, family=_QUANT, risk_profile=_AVERSE,
        thesis="Price is extended far above its own trend, which is where "
               "positioning unwinds hurt most.",
        primary_signals=(_S.PRICE_TREND, _S.PE_RATIO),
    ),
    AgentMandate(
        key="bear-sector-headwind",
        display_name="Sector headwind (bear)",
        stance=_BEAR, family=_QUANT, risk_profile=_NEUTRAL,
        thesis="It is lagging its own sector, so the problem is company-specific "
               "rather than a rising tide that will lift it.",
        primary_signals=(_S.SECTOR_TREND, _S.PRICE_TREND),
    ),
    AgentMandate(
        key="bear-news-risk",
        display_name="News risk (bear)",
        stance=_BEAR, family=_LLM, risk_profile=_AVERSE,
        thesis="Recent coverage contains an unresolved, dated risk -- litigation, "
               "regulation, guidance -- that the price has not discounted.",
        primary_signals=(_S.NEWS,),
    ),
    AgentMandate(
        key="bear-leverage",
        display_name="Leverage (bear)",
        stance=_BEAR, family=_QUANT, risk_profile=_AVERSE,
        thesis="Debt to equity is high enough that a normal downturn becomes a "
               "solvency conversation rather than an earnings one -- and the "
               "headline ROE is flattered by that leverage rather than earned.",
        primary_signals=(_S.DEBT_TO_EQUITY, _S.ROE),
    ),
    AgentMandate(
        key="bear-devil",
        display_name="Devil's advocate (bear)",
        stance=_BEAR, family=_ADVERSARIAL, risk_profile=_NEUTRAL,
        thesis="Exists to attack the bull consensus: take whatever the long case "
               "rests on and find the assumption it cannot survive without.",
        primary_signals=(_S.NEWS, _S.PRICE_TREND, _S.ROE),
    ),
)


COUNCIL: tuple[AgentMandate, ...] = BULL_MANDATES + BEAR_MANDATES


def _validate_roster() -> None:
    """
    Import-time invariants. These are cheap, and every one of them is a
    mistake that would otherwise be found much later -- a duplicate key
    silently merges two agents' score histories, and an unbalanced roster
    quietly biases every debate it runs.
    """
    keys = [m.key for m in COUNCIL]
    duplicates = {k for k in keys if keys.count(k) > 1}
    if duplicates:
        raise ValueError(f"duplicate agent keys in roster: {sorted(duplicates)}")

    bulls = sum(1 for m in COUNCIL if m.stance == DebateStance.BULL)
    bears = len(COUNCIL) - bulls
    if bulls != bears:
        raise ValueError(
            f"roster must be balanced so neither side wins on headcount, "
            f"got {bulls} bull / {bears} bear"
        )

    # The decorrelation invariant, enforced rather than intended. Two agents
    # on the SAME side with the same signal set are reading the same numbers
    # and arguing the same direction -- they will agree, and their agreement
    # will look like corroboration when it is one lens counted twice. Across
    # opposite sides an identical set is not just allowed but wanted: that is
    # the mirror pair genuinely disagreeing about what a number implies.
    for stance in (DebateStance.BULL, DebateStance.BEAR):
        seen: dict[frozenset[Signal], str] = {}
        for mandate in COUNCIL:
            if mandate.stance != stance:
                continue
            fingerprint = frozenset(mandate.primary_signals)
            if fingerprint in seen:
                raise ValueError(
                    f"{mandate.key} and {seen[fingerprint]} are both {stance.value} "
                    f"agents drawing on the same signals "
                    f"({sorted(s.value for s in fingerprint)}) -- give one of them a "
                    f"distinct lens or the roster is running the same agent twice"
                )
            seen[fingerprint] = mandate.key


_validate_roster()


def by_key(key: str) -> AgentMandate:
    for mandate in COUNCIL:
        if mandate.key == key:
            return mandate
    raise KeyError(f"no agent mandate with key {key!r}")


def mirror_pairs() -> tuple[tuple[str, str], ...]:
    """
    Bull/bear pairs that read the SAME signals and ask opposite questions of
    them, as (bull_key, bear_key).

    These are the only honest two-agent councils. Any other pair is either two
    agents arguing past each other about different evidence, or -- worse, and
    the obvious thing a "run the first N agents" control would do -- two agents
    on the same side, producing a council that cannot reach the opposite
    conclusion no matter what the data says.

    Derived from the declared signal sets rather than hardcoded, so it stays
    correct when a mandate's lens is retuned.
    """
    pairs = []
    for bull in BULL_MANDATES:
        fingerprint = frozenset(bull.primary_signals)
        for bear in BEAR_MANDATES:
            if frozenset(bear.primary_signals) == fingerprint:
                pairs.append((bull.key, bear.key))
    return tuple(pairs)
