"""
Tests for agent-subset selection.

The property under test is that a subset stays *honest*: it never silently
drops an agent, it always reports what it ran over, and the UI can never
present a 2-agent net stance as though it were the council's.

`mirror_pairs` gets its own coverage because it is what makes a small council
meaningful. The obvious alternative — a "run the first N agents" control —
slices a roster ordered seven bulls then seven bears, so N=2 yields two bulls
and a council that cannot reach a short view at any input.
"""
import pytest

from invest_platform.config import roster
from invest_platform.domain.enums import DebateStance


class TestMirrorPairs:
    def test_pairs_share_a_signal_set(self) -> None:
        for bull_key, bear_key in roster.mirror_pairs():
            bull, bear = roster.by_key(bull_key), roster.by_key(bear_key)
            assert set(bull.primary_signals) == set(bear.primary_signals)

    def test_pairs_are_one_bull_and_one_bear(self) -> None:
        """The whole point: either conclusion has to stay reachable."""
        for bull_key, bear_key in roster.mirror_pairs():
            assert roster.by_key(bull_key).stance == DebateStance.BULL
            assert roster.by_key(bear_key).stance == DebateStance.BEAR

    def test_every_bull_has_at_most_one_mirror(self) -> None:
        """
        Same-side lens collisions are already forbidden, so a bull's signal set
        can match at most one bear. A duplicate here would mean that invariant
        had regressed.
        """
        bulls = [b for b, _ in roster.mirror_pairs()]
        assert len(bulls) == len(set(bulls))

    def test_finds_the_known_pairs(self) -> None:
        pairs = dict(roster.mirror_pairs())
        assert pairs["bull-value"] == "bear-valuation-risk"
        assert pairs["bull-momentum"] == "bear-trend-break"


class TestSelection:
    """
    Exercises council_service._select. Imported inside the class so the rest of
    this module stays importable if the service layer grows a heavier
    dependency later.
    """

    def _select(self, keys):
        from invest_platform.services import council_service

        return council_service._select(keys)

    def test_none_means_the_whole_council(self) -> None:
        from invest_platform.services import council_service

        assert len(self._select(None)) == len(council_service._AGENTS)

    def test_subset_returns_only_what_was_asked_for(self) -> None:
        chosen = self._select(["bull-value", "bear-valuation-risk"])
        assert [a.key for a in chosen] == ["bull-value", "bear-valuation-risk"]

    def test_order_is_roster_order_not_request_order(self) -> None:
        """Two callers asking for the same set must get identical output."""
        forward = self._select(["bull-value", "bear-leverage"])
        backward = self._select(["bear-leverage", "bull-value"])
        assert [a.key for a in forward] == [a.key for a in backward]

    def test_unknown_key_raises_rather_than_being_ignored(self) -> None:
        """
        Silently dropping a typo'd key would change every aggregate while the
        caller believed the full set had run.
        """
        with pytest.raises(KeyError, match="unknown agent keys"):
            self._select(["bull-value", "bull-typo"])

    def test_llm_key_explains_itself(self) -> None:
        with pytest.raises(KeyError, match="language model"):
            self._select(["bear-devil"])

    def test_empty_selection_raises(self) -> None:
        with pytest.raises(KeyError, match="no agents selected"):
            self._select([])

    def test_duplicate_keys_do_not_duplicate_agents(self) -> None:
        """A repeated key would otherwise double that agent's weight."""
        chosen = self._select(["bull-value", "bull-value"])
        assert len(chosen) == 1


class TestPresets:
    def _presets(self):
        from invest_platform.services import council_service

        return council_service.presets()

    def test_all_preset_covers_every_deterministic_agent(self) -> None:
        from invest_platform.services import council_service

        assert len(self._presets()["all"]) == len(council_service._AGENTS)

    def test_bulls_and_bears_partition_the_roster(self) -> None:
        p = self._presets()
        assert set(p["bulls"]) | set(p["bears"]) == set(p["all"])
        assert not (set(p["bulls"]) & set(p["bears"]))

    def test_mirror_pair_presets_are_all_runnable(self) -> None:
        """
        Four of the roster's eight mirror pairs involve an LLM mandate; those
        cannot run yet and must not be offered as a selectable option.
        """
        p = self._presets()
        runnable = set(p["all"])
        for pair in p["mirror_pairs"]:
            assert pair["bull"] in runnable
            assert pair["bear"] in runnable

    def test_every_agent_entry_carries_what_the_ui_needs(self) -> None:
        for entry in self._presets()["agents"]:
            assert entry["key"] and entry["display_name"]
            assert entry["stance"] in {"BULL", "BEAR"}
            assert entry["signals"]
