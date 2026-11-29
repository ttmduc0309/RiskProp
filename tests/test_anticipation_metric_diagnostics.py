import json

import numpy as np

from taa.metrics import AnticipationMetric


def test_validation_metrics_dump_per_video_scores_but_skip_hidden_test(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    metric = AnticipationMetric()
    metric.diagnostics_dir = tmp_path / "diagnostics"
    metric.epoch = 7

    frame_inds = np.arange(30)
    results = [
        {
            "pred": np.linspace(0.1, 0.9, 30).reshape(30, 1),
            "target": True,
            "abnormal_start_ind": 8,
            "accident_ind": 29,
            "video_id": "positive-1",
            "dataset": "nexar",
            "frame_dir": None,
            "filename_tmpl": None,
            "type": None,
            "frame_inds": frame_inds,
            "abnormal_start_frame": np.int64(8),
            "accident_frame": np.int64(29),
            "is_val": True,
            "is_test": False,
        },
        {
            "pred": np.linspace(0.0, 0.2, 30).reshape(30, 1),
            "target": False,
            "abnormal_start_ind": 0,
            "accident_ind": 0,
            "video_id": "negative-1",
            "dataset": "nexar",
            "frame_dir": None,
            "filename_tmpl": None,
            "type": None,
            "frame_inds": frame_inds,
            "abnormal_start_frame": None,
            "accident_frame": None,
            "is_val": True,
            "is_test": False,
        },
        {
            "pred": np.linspace(0.2, 0.8, 30).reshape(30, 1),
            "target": None,
            "abnormal_start_ind": 0,
            "accident_ind": 0,
            "video_id": "hidden-test-1",
            "dataset": "nexar",
            "frame_dir": None,
            "filename_tmpl": None,
            "type": None,
            "frame_inds": frame_inds,
            "abnormal_start_frame": None,
            "accident_frame": None,
            "is_val": False,
            "is_test": True,
        },
    ]

    metric.compute_metrics(results)

    output = metric.diagnostics_dir / "validation_predictions_epoch_007.jsonl"
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert [row["video_id"] for row in rows] == ["positive-1", "negative-1"]
    assert len(rows[0]["risk_scores"]) == 30
    assert rows[0]["frame_indices"] == list(range(30))
    assert rows[0]["target"] is True
    assert rows[0]["abnormal_start_frame"] == 8
    assert isinstance(rows[0]["abnormal_start_frame"], int)
