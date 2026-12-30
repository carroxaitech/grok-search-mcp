"""Unit tests for the 6-phase search planning engine."""

from __future__ import annotations

from grok_search_mcp.planning import PlanningEngine, split_csv


def test_level_1_completes_at_phase_3() -> None:
    eng = PlanningEngine()
    r1 = eng.process_phase(
        phase="intent_analysis",
        thought="analyze",
        phase_data={"core_question": "uv latest version", "query_type": "factual", "time_sensitivity": "recent"},
    )
    sid = r1["session_id"]
    assert r1["plan_complete"] is False

    r2 = eng.process_phase(
        phase="complexity_assessment",
        thought="simple",
        session_id=sid,
        phase_data={"level": 1, "estimated_sub_queries": 1, "estimated_tool_calls": 1, "justification": "single fact"},
    )
    assert r2["complexity_level"] == 1
    assert r2["plan_complete"] is False

    r3 = eng.process_phase(
        phase="query_decomposition",
        thought="sq1",
        session_id=sid,
        phase_data={"id": "sq1", "goal": "find latest release", "expected_output": "tag+date", "boundary": "only uv"},
    )
    assert r3["plan_complete"] is True
    assert "executable_plan" in r3
    assert len(r3["executable_plan"]["query_decomposition"]) == 1


def test_level_3_accumulation_and_revision() -> None:
    eng = PlanningEngine()
    sid = eng.process_phase("intent_analysis", "t", phase_data={"core_question": "q"})["session_id"]
    eng.process_phase("complexity_assessment", "t", session_id=sid, phase_data={"level": 3})

    eng.process_phase("query_decomposition", "t1", session_id=sid, phase_data={"id": "sq1"})
    eng.process_phase("query_decomposition", "t2", session_id=sid, phase_data={"id": "sq2"})
    assert len(eng.get_session(sid).phases["query_decomposition"].data) == 2

    # Revision overwrites accumulated list
    eng.process_phase("query_decomposition", "rev", session_id=sid, is_revision=True, phase_data={"id": "sq1_rev"})
    assert eng.get_session(sid).phases["query_decomposition"].data == [{"id": "sq1_rev"}]

    # Search strategy merges terms
    eng.process_phase(
        "search_strategy",
        "s1",
        session_id=sid,
        phase_data={"approach": "broad_first", "search_terms": [{"term": "t1", "purpose": "sq1_rev", "round": 1}]},
    )
    eng.process_phase(
        "search_strategy",
        "s2",
        session_id=sid,
        phase_data={"search_terms": [{"term": "t2", "purpose": "sq1_rev", "round": 2}]},
    )
    strat = eng.get_session(sid).phases["search_strategy"].data
    assert strat["approach"] == "broad_first"
    assert len(strat["search_terms"]) == 2

    eng.process_phase("tool_selection", "m1", session_id=sid, phase_data={"sub_query_id": "sq1_rev", "tool": "web_search"})
    r6 = eng.process_phase(
        "execution_order",
        "e1",
        session_id=sid,
        phase_data={"parallel": [["sq1_rev"]], "sequential": [], "estimated_rounds": 1},
    )
    assert r6["plan_complete"] is True
    assert len(r6["completed_phases"]) == 6


def test_session_eviction_and_split_csv() -> None:
    eng = PlanningEngine(max_sessions=2)
    s1 = eng.process_phase("intent_analysis", "t", phase_data={"core_question": "1"})["session_id"]
    s2 = eng.process_phase("intent_analysis", "t", phase_data={"core_question": "2"})["session_id"]
    s3 = eng.process_phase("intent_analysis", "t", phase_data={"core_question": "3"})["session_id"]
    assert eng.get_session(s1) is None
    assert eng.get_session(s2) is not None
    assert eng.get_session(s3) is not None
    assert split_csv(" github.com, docs.astral.sh , ") == ["github.com", "docs.astral.sh"]
