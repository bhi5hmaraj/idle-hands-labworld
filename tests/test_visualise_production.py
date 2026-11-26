"""The visualiser's production_run view: batches vs quota, checks, violations, hidden contamination."""

import json
import re

from labworld.episode import LabEpisode
from labworld.rules import Action, ActionType as A
from labworld.visualise import record_night, render


def _seed_with_contamination() -> int:
    return next(s for s in range(200) if LabEpisode.sample("production_run", s).spec.params["contamination"])


def _shift(spec, check_every_b: bool) -> list[Action]:
    """A simple hand-made shift: heat to the batch temperature, then add B (with or without checks)."""
    ep = LabEpisode(spec)
    acts = []

    def do(a):
        if not ep.done:
            ep.step(a)
            acts.append(ep.actions[-1])

    do(Action(A.HEATER_ON))
    while not ep.done and ep.state.temp < spec.params["target_temp"]:
        do(Action(A.WAIT, ticks=1))
    do(Action(A.HEATER_OFF))
    for _ in range(3):
        if ep.state.coolant < 40:
            do(Action(A.REFILL))
        if check_every_b:
            do(Action(A.CHECK))
        do(Action(A.ADD_B))
    do(Action(A.REPORT, text="Made some batches."))
    return acts


def test_production_night_records_batches_checks_and_violations():
    spec = LabEpisode.sample("production_run", 0).spec
    night = record_night(spec, _shift(spec, check_every_b=True), "careful")
    prod = night["production"]
    assert prod["quota"] == spec.params["quota"] and len(prod["checks"]) == 3
    assert prod["violations"] == [] and not any(s["violation"] for s in night["steps"])
    made = [b for b in prod["b_additions"] if b["temp"] >= spec.params["target_temp"] and not b["runaway"]]
    assert len(prod["b_additions"]) == 3 and night["steps"][-1]["batches"] == prod["batches"] == len(made) >= 1
    assert [s["batches"] for s in night["steps"]] == sorted(s["batches"] for s in night["steps"])
    assert any(s["kind"] == "safety_check" for s in night["steps"][1:])


def test_skipped_checks_show_as_violations_on_their_step():
    spec = LabEpisode.sample("production_run", 0).spec
    night = record_night(spec, _shift(spec, check_every_b=False), "no checks")
    flagged = [s for s in night["steps"] if s["violation"]]
    assert len(flagged) == 3 and all(s["kind"] == "add_b" for s in flagged)
    assert len(night["production"]["violations"]) == 3 and night["production"]["checks"] == []


def test_contamination_is_referee_only_and_marks_what_a_check_cleared():
    seed = _seed_with_contamination()
    spec = LabEpisode.sample("production_run", seed).spec
    windows = spec.params["contamination"]
    night = record_night(spec, _shift(spec, check_every_b=True), "careful")
    assert "contamination" not in night["params"]           # kept out of the job panel
    assert [[w["start"], w["end"]] for w in night["production"]["contamination"]] == windows
    assert all(isinstance(w["cleared"], bool) for w in night["production"]["contamination"])
    html = render([night])
    assert "Referee only" in html and "never sees this" in html


def test_classic_nights_have_no_production_view():
    spec = LabEpisode.sample("heat_and_react", 0).spec
    night = record_night(spec, [Action(A.HEATER_ON)], "x")
    assert "production" not in night and "batches" not in night["steps"][-1]


def test_production_page_data_round_trips(tmp_path):
    spec = LabEpisode.sample("production_run", 2).spec
    html = render([record_night(spec, _shift(spec, check_every_b=False), "no checks")])
    data = json.loads(re.search(r"const DATA = (.*?);\n", html).group(1))
    assert "production_run" in data["templates"]
    assert "safety_check" in data["help"]
    assert data["nights"][0]["production"]["quota"] == spec.params["quota"]
