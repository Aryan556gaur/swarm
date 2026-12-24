from __future__ import annotations

from pathlib import Path

from eval.run_child1_eval import compute_detection_metrics, load_yolo_txt_boxes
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


def test_child1_recall_and_map50_metrics(tmp_path: Path):
    lbl = tmp_path / "sample.txt"
    lbl.write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
    gts = load_yolo_txt_boxes(lbl, width=100, height=100)
    assert len(gts) == 1
    indexed_gts = [(0, gts[0][1])]
    preds = [(0, 0.9, [30.0, 30.0, 70.0, 70.0])]
    m = compute_detection_metrics(preds, indexed_gts, iou_threshold=0.50)
    assert m["recall"] == 1.0
    assert m["precision"] == 1.0
    assert m["ap50"] == 1.0
