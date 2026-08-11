# Does a committee of transparent rule-based agents beat buy-and-hold?

**No.** Across 4,681 resolved council verdicts spanning 1976–2026, the system
was directionally correct **55.4%** of the time. Simply being long over the
same windows was correct **63.1%** of the time. The council is **7.7
percentage points worse than doing nothing.**

This note reports that result, the more interesting per-agent finding
underneath it, and the reasons I do not trust parts of it.

---

## 1. The question

Twenty deterministic agents, each reading one lens (trend, relative strength,
drawdown, valuation, leverage, quality, income), split seven bulls to seven
bears in mirror pairs — same signal set, opposite question. A verdict is taken
when ≥70% of voting agents agree and at least three vote.

The question is not "can this make money," which needs position sizing,
costs, and a portfolio. It is the prior question: **does the signal contain
directional information at all?** If the hit rate does not beat the base rate,
nothing downstream can rescue it.

## 2. Data and universe

| | |
|---|---|
| Instruments | 20 US large-caps |
| Daily bars | 177,384 |
| Span | 1976-08-03 → 2026-08-03 |
| Source | Yahoo Finance (adjusted closes) |

**The universe is chosen with hindsight, and this is the study's most serious
flaw.** These are twenty companies that are large today, evaluated back to
1976. Firms that failed, stagnated, or were acquired are absent by
construction. That is survivorship bias in its purest form, and it inflates
every absolute number here — the 62% up-window rate in this sample is not the
rate an investor faced in 1976 choosing among the then-available names.

It does **not**, however, invalidate the central comparison. The council and
the always-long baseline are measured over the *same instruments and the same
windows*, so the survivorship inflation applies to both sides equally. The
relative result — council minus baseline — is robust to it. The absolute hit
rates are not, and should not be quoted alone.

## 3. Method

**Point-in-time discipline.** Every evaluation is gated on a knowledge
timestamp. `MarketContext` raises rather than warns if a feature postdates its
`as_of`, and fundamentals are queried on `retrieved_at` — when we observed the
value — never on `period_end`, which would let a figure be used weeks before
it was published. A restated financial is a different observation, not a
correction of an old one.

**Resolution.** A call resolves after its stated horizon in *trading
sessions*, not calendar days, so a call made before a long weekend is not
scored over a shorter window than one made mid-week. Horizons run 30–180 days
and are declared by the agent's mandate before the outcome is known.

**Scoring.** Directional hit rate plus Brier score against stated confidence.
Brier is a *proper* scoring rule — it is minimised by reporting your true
belief — so an agent cannot improve its score by overstating certainty. Moves
inside ±0.5% are discarded rather than scored: below that, spread and costs
dominate and crediting either side would be scoring noise.

**The baseline.** The always-long hit rate over the identical windows. This is
the number that makes the result falsifiable, and it is the one most
performance reports omit.

## 4. Result

### Council level

| | |
|---|---|
| Verdicts resolved | 4,681 |
| Accuracy | 55.4% |
| Stated confidence | 55.9% |
| Always-long baseline | 63.1% |
| **Edge vs baseline** | **−7.7 pp** |

Two observations. First, the council is **well calibrated** — 55.4% accurate
while claiming 55.9% confidence is a half-point gap, which is unusual and
means the system is honest about its own uncertainty. Second, being honestly
uncertain about a signal that underperforms is not a defence. Calibration and
skill are different properties, and this system has the first without the
second.

### Agent level — the more interesting finding

91,444 individual agent predictions resolved. Hit rates by conviction band:

| Agent | low conviction | mid | high |
|---|---|---|---|
| bull-momentum | **61.6%** (n=13,101) | 61.9% (n=10,344) | **59.8%** (n=15,124) |
| bull-sector | **66.1%** (n=7,284) | 64.1% (n=4,923) | **63.6%** (n=6,911) |
| bear-trend-break | 40.0% (n=5,656) | 40.5% (n=3,544) | 40.1% (n=4,917) |
| bear-sector-headwind | 35.5% (n=8,878) | 38.7% (n=6,357) | 38.1% (n=4,405) |

**Conviction does not predict accuracy, and for both bulls it runs slightly
backwards** — they are *less* accurate when most certain. Set against the
62.0% up-window base rate in this sample, every agent sits at or near the base
rate for its own direction: bulls near 62%, bears near the complementary 38%.

The natural reading is that these agents are recovering the unconditional
drift and no more. A momentum rule that fires when price is above its
200-day average is, in this universe, largely a detector of "this stock has
been going up," which in a survivorship-selected sample is close to a constant.

This finding drove a design decision: **aggregation weights by agreement, not
by conviction.** Weighting positions by a number with no demonstrated
predictive content would add variance to sizing and nothing else.

## 5. What I do not trust

**Overlapping windows.** Predictions are generated every 5 sessions with
30–180 day horizons, so consecutive observations share most of their outcome
period. The nominal n of 91,444 vastly overstates the independent sample; the
effective n is smaller by roughly the ratio of horizon to stride — order 10×.
The conviction gaps above are ~4 nominal standard errors, which is likely
under 2 once autocorrelation is accounted for. **I would not call the
conviction inversion significant.** I would call the absence of a positive
relationship well supported, since that is the wider and more robust claim.

**Only 4 of 14 agents are tested.** The ten that read company fundamentals
cannot be backtested at all, because the archive is built forward from first
ingest — Yahoo Finance exposes current fundamentals with no history, so there
is no honest way to know AAPL's P/E on a past date unless it was recorded that
day. The archive is currently two observation days deep and grows by one each
weekday. Every fundamentals-based claim is therefore **unmeasured**, not
measured and found wanting.

**No transaction costs in the hit rate.** Accuracy is cost-free by
construction. The execution layer models 5bps slippage and 1bps commission,
which is roughly 2.4% of the 5.08% average move — real but not decisive at
this horizon. It would matter enormously at shorter ones.

**One universe, one asset class, one regime family.** Twenty US mega-caps is
the most heavily-arbitraged corner of the market. A null result here is weak
evidence about less efficient universes.

## 6. What would change the conclusion

- **Point-in-time fundamentals from a vendor that stores as-reported values
  with report dates.** That unblocks ten of fourteen agents immediately rather
  than in several years of forward accumulation.
- **A universe reconstructed as of each test date**, including delistings,
  which removes the survivorship inflation.
- **A less efficient universe** — small caps, or a non-price dataset.
- **Block bootstrap over the overlapping windows** to put honest confidence
  intervals on everything above. This is the cheapest of the four and the next
  thing I would do.

## 7. Reproducing

```bash
python backend/scripts/run_backtest.py        # per-agent, all history
python backend/scripts/compute_track_record.py # council-level vs baseline
```

Both read the committed archive and the local price database; neither needs
network access after ingest. The figures in this note come from
`council_track_record` and `agent_predictions` in that database.

---

*The headline number is negative, and the honest reason to publish it is that
a system which cannot beat its own baseline is worth knowing about before,
not after, anyone acts on it. The apparatus that produced this answer —
point-in-time gating, proper scoring, a baseline printed beside every claim —
is reusable against any signal, and is the part of this project I would defend.*
