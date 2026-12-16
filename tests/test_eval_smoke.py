from __future__ import annotations

from pathlib import Path

from eval.run_child3_eval import build_test_cases
from eval.run_e2e import generate_golden_dataset, run_failure_drills
from orchestrator.rules import SwarmRules


def test_failure_drills_pass(tmp_path: Path):
    rules = SwarmRules.load(Path(__file__).resolve().parents[1] / "orchestrator" / "rules.yaml")
    drills = run_failure_drills(rules, tmp_path / "drills")
    assert len(drills) == 4
    assert all(d["passed"] for d in drills)


def test_golden_dataset_and_c3_cases(tmp_path: Path):
    paths = generate_golden_dataset(tmp_path / "ds")
    assert paths["manifest"].exists()
    cases = build_test_cases()
    assert len(cases) >= 30
