"""
Tests for the data behind the four council layouts.

`_pairing` and `_evidence` are regroupings of the same agent rows, and the
property that matters for both is *completeness*: every agent and every claim
has to survive the regrouping. A view that silently drops an agent looks
perfectly fine on screen — there is no gap to notice — which is exactly why it
needs a test rather than a glance.
"""
import pytest

from invest_platform.services import council_service as cs


def row(key, *, stance="BULL", direction="FLAT", weight=0.0, claims=(), status="OK"):
    """A minimal agent row in the shape run_council emits."""
    return {
        "agent_key": key,
        "display_name": key.replace("-", " ").title(),
        "stance": stance,
        "status": status,
        "direction": direction,
        "target_weight_pct": weight,
        "claims": [
            {"signal": "PE_RATIO", "metric": m, "value": v, "interpretation": f"{m} is {v}"}
            for m, v in claims
        ],
    }


class TestPairing:
    def test_every_agent_lands_in_a_pair_or_solo(self) -> None:
        """
        The completeness invariant. 14 agents must come back as 14 — a face-off
        that quietly omitted two would be indistinguishable from one that
        didn't.
        """
        rows = [
            row(a.key, stance=a.mandate.stance.value) for a in cs._AGENTS
        ]
        p = cs._pairing(rows)
        accounted = {k for pair in p["pairs"] for k in (pair["bull"], pair["bear"])}
        accounted |= set(p["solo"])
        assert accounted == {r["agent_key"] for r in rows}

    def test_six_pairs_and_two_solo_for_the_full_roster(self) -> None:
        rows = [row(a.key, stance=a.mandate.stance.value) for a in cs._AGENTS]
        p = cs._pairing(rows)
        assert len(p["pairs"]) == 6
        assert sorted(p["solo"]) == ["bear-margin-erosion", "bull-income"]

    def test_shared_fact_comes_from_claims_both_agents_made(self) -> None:
        """
        Not from the declared signals. A mandate declares what it MAY use; on a
        given instrument it cites what was actually available, so the declared
        overlap can name a metric one of them had to skip.
        """
        rows = [
            row("bull-value", claims=[("trailing_pe", 40.9), ("roe", 1.41)]),
            row("bear-valuation-risk", stance="BEAR", claims=[("roe", 1.41)]),
        ]
        pair = cs._pairing(rows)["pairs"][0]
        # trailing_pe is declared by both mandates but only the bull cited it.
        assert pair["shared_metric"] == "roe"

    def test_no_shared_claim_yields_a_null_fact_rather_than_a_guess(self) -> None:
        rows = [
            row("bull-value", claims=[("trailing_pe", 40.9)]),
            row("bear-valuation-risk", stance="BEAR", claims=[("roe", 1.41)]),
        ]
        pair = cs._pairing(rows)["pairs"][0]
        assert pair["shared_metric"] is None
        assert pair["shared_value"] is None

    def test_split_requires_both_sides_to_commit(self) -> None:
        both = cs._pairing([
            row("bull-quality", direction="LONG", weight=5.0, claims=[("debt_to_equity", 139.0)]),
            row("bear-leverage", stance="BEAR", direction="SHORT", weight=3.0,
                claims=[("debt_to_equity", 139.0)]),
        ])["pairs"][0]
        assert both["split"] is True

    @pytest.mark.parametrize(
        ("bull_dir", "bear_dir"),
        [("LONG", "FLAT"), ("FLAT", "SHORT"), ("FLAT", "FLAT")],
    )
    def test_one_sided_or_empty_pairs_are_not_splits(self, bull_dir, bear_dir) -> None:
        """
        A bear shorting while the bull passed is not a disagreement — only one
        lens spoke. Marking it as a split would make the highlight meaningless,
        since it fires on ~3% of pair-instances precisely because it's strict.
        """
        pair = cs._pairing([
            row("bull-quality", direction=bull_dir, claims=[("debt_to_equity", 139.0)]),
            row("bear-leverage", stance="BEAR", direction=bear_dir,
                claims=[("debt_to_equity", 139.0)]),
        ])["pairs"][0]
        assert pair["split"] is False

    def test_abstention_never_counts_as_a_split(self) -> None:
        pair = cs._pairing([
            row("bull-quality", direction="LONG", weight=5.0, claims=[("debt_to_equity", 139.0)]),
            row("bear-leverage", stance="BEAR", status="ABSTAINED", direction=None),
        ])["pairs"][0]
        assert pair["split"] is False

    def test_a_subset_run_pairs_only_what_ran(self) -> None:
        """With one half of a pair filtered out, the other must appear as solo."""
        p = cs._pairing([row("bull-value", claims=[("trailing_pe", 40.9)])])
        assert p["pairs"] == []
        assert p["solo"] == ["bull-value"]


class TestEvidence:
    def test_each_metric_appears_exactly_once(self) -> None:
        rows = [
            row("a", claims=[("trailing_pe", 40.9), ("roe", 1.41)]),
            row("b", claims=[("trailing_pe", 40.9)]),
            row("c", claims=[("trailing_pe", 40.9)]),
        ]
        ev = cs._evidence(rows)
        assert [f["metric"] for f in ev].count("trailing_pe") == 1

    def test_no_claim_is_lost_in_the_regrouping(self) -> None:
        rows = [
            row("a", claims=[("trailing_pe", 40.9), ("roe", 1.41)]),
            row("b", claims=[("trailing_pe", 40.9)]),
        ]
        total_claims = sum(len(r["claims"]) for r in rows)
        assert sum(len(f["readers"]) for f in cs._evidence(rows)) == total_claims

    def test_ordered_by_how_many_agents_read_it(self) -> None:
        rows = [
            row("a", claims=[("roe", 1.0)]),
            row("b", claims=[("trailing_pe", 40.9)]),
            row("c", claims=[("trailing_pe", 40.9)]),
        ]
        assert cs._evidence(rows)[0]["metric"] == "trailing_pe"

    def test_each_reader_keeps_its_own_interpretation(self) -> None:
        """
        Same number, different lens — that is the whole point of grouping by
        fact, so the per-agent reading must survive the merge.
        """
        rows = [
            row("bull-quality", direction="LONG", weight=5.0, claims=[("roe", 1.41)]),
            row("bear-leverage", stance="BEAR", direction="SHORT", weight=3.0,
                claims=[("roe", 1.41)]),
        ]
        readers = cs._evidence(rows)[0]["readers"]
        assert len(readers) == 2
        assert {r["direction"] for r in readers} == {"LONG", "SHORT"}
        assert all(r["interpretation"] for r in readers)

    def test_abstentions_contribute_nothing(self) -> None:
        """An abstention carries no claims, so it cannot appear as a reader."""
        rows = [
            row("a", claims=[("roe", 1.41)]),
            row("b", status="ABSTAINED", direction=None),
        ]
        ev = cs._evidence(rows)
        assert len(ev) == 1
        assert [r["agent_key"] for r in ev[0]["readers"]] == ["a"]

    def test_empty_input_is_empty_output(self) -> None:
        assert cs._evidence([]) == []
