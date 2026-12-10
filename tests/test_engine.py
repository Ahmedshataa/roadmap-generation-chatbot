import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roadmap.engine import DATA, RoadmapEngine  # noqa: E402


@pytest.fixture(scope="module")
def eng():
    return RoadmapEngine()


def test_knowledge_base_is_consistent():
    kb = json.loads(DATA.read_text(encoding="utf-8"))
    ids = {t["id"] for t in kb["topics"]}
    assert len(ids) >= 50
    for t in kb["topics"]:
        assert set(t["prereqs"]) <= ids
        assert t["resources"] and all(r["url"].startswith("https://") for r in t["resources"])


def test_parse_hours_and_known(eng):
    r = eng.parse("I want to be an LLM engineer, I know Python and git, 10 hours per week")
    assert r.hours_per_week == 10
    assert "python-basics" in r.known and "git" in r.known


def test_parse_arabic(eng):
    r = eng.parse("عايز أبقى مهندس رؤية حاسوبية وبعرف بايثون، عندي ساعتين في اليوم")
    assert r.hours_per_week == 14
    assert "python-basics" in r.known
    assert eng.plan(r).goal_title == "Computer Vision Engineer"


def test_goal_retrieval(eng):
    assert eng.roadmap_for("I want to become a data scientist").goal_title == "Data Scientist"
    assert eng.roadmap_for("build websites").goal_title == "Full-stack Web Developer"


def test_prerequisites_come_first(eng):
    rm = eng.roadmap_for("teach me RAG")
    order = [s.topic["id"] for s in rm.steps]
    assert order[-1] == "rag"
    for i, tid in enumerate(order):
        for p in eng.topics[tid]["prereqs"]:
            if p in order:
                assert order.index(p) < i, (p, tid)


def test_known_topics_are_skipped(eng):
    rm = eng.roadmap_for("I want to be an ML engineer. I already know python basics and numpy")
    ids = [s.topic["id"] for s in rm.steps]
    assert "python-basics" not in ids and "numpy" not in ids
    assert "Python basics" in rm.skipped


def test_schedule_respects_hours(eng):
    rm = eng.roadmap_for("LLM engineer, 5 hours per week")
    assert rm.hours_per_week == 5
    assert rm.weeks >= rm.total_hours / 5
    starts = [s.week_start for s in rm.steps]
    assert starts == sorted(starts)
    assert "# Roadmap" in rm.markdown()
