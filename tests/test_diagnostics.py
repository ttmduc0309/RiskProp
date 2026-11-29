import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from taa.diagnostics import RunDiagnosticsHook
from taa.models import AnticipationHead
from mmaction.structures import ActionDataSample


def _sample_with_ffr(scores, target=True):
    sample = SimpleNamespace(
        target=target,
        video_id="00123",
        sample_idx=17,
        filename="/data/nexar/00123.mp4",
        frame_inds=np.arange(15),
        clip_len=5,
        fps=30,
        crop_bbox=np.array([1, 2, 100, 101]),
        flip=False,
    )
    diagnostics = {}
    AnticipationHead._future_frame_regularization_loss(
        scores.reshape(1, -1), [sample], diagnostics=diagnostics)
    diagnostics["loss_weight"] = 1.5
    AnticipationHead._attach_ffr_diagnostics([sample], diagnostics)
    return sample


def _runner():
    return SimpleNamespace(
        epoch=0,
        iter=1,
        message_hub=SimpleNamespace(log_scalars={}),
        optim_wrapper=SimpleNamespace(clip_grad_kwargs={"max_norm": 40}),
    )


def test_batch_diagnostics_write_video_frame_ffr_and_logits_for_anomaly(tmp_path):
    sample = _sample_with_ffr(torch.tensor([0.0, 1.0, 3.0]))
    hook = RunDiagnosticsHook()
    hook.diagnostics_dir = tmp_path

    hook.after_train_iter(
        _runner(),
        batch_idx=0,
        data_batch={"data_samples": [sample]},
        outputs={"loss": torch.tensor(1.0), "loss_ffr": torch.tensor(3.75)},
    )

    batch_row = json.loads((tmp_path / "training_batch_metrics_rank_0.jsonl").read_text())
    assert batch_row["losses_finite"] is True
    assert batch_row["ffr_batch"]["global_positive_count"] == 1.0
    assert batch_row["ffr_batch"]["global_raw_mean"] == 2.5

    sample_row = json.loads(
        (tmp_path / "training_ffr_sample_metrics_rank_0.jsonl").read_text()
    )
    assert sample_row["video_id"] == "00123"
    assert sample_row["sample_idx"] == 17
    assert sample_row["sampled_frame_indices"] == [
        [0, 1, 2, 3, 4],
        [5, 6, 7, 8, 9],
        [10, 11, 12, 13, 14],
    ]
    assert sample_row["clip_end_frame_indices"] == [4, 9, 14]
    assert sample_row["ffr_raw"] == 2.5
    assert sample_row["risk_logits"] == [0.0, 1.0, 3.0]
    assert sample_row["augmentation"]["flip"] is False


def test_batch_diagnostics_omit_full_logits_for_normal_sample(tmp_path):
    sample = _sample_with_ffr(torch.tensor([0.0, 0.1, 0.2]))
    hook = RunDiagnosticsHook()
    hook.diagnostics_dir = tmp_path

    hook.after_train_iter(
        _runner(),
        batch_idx=1,
        data_batch={"data_samples": [sample]},
        outputs={"loss": torch.tensor(0.1), "loss_ffr": torch.tensor(0.015)},
    )

    sample_row = json.loads(
        (tmp_path / "training_ffr_sample_metrics_rank_0.jsonl").read_text()
    )
    assert sample_row["ffr_raw"] == pytest.approx(0.01)
    assert "risk_logits" not in sample_row


def test_batch_diagnostics_read_ffr_from_model_head_after_forward(tmp_path):
    sample = SimpleNamespace(
        target=True,
        video_id="00123",
        sample_idx=17,
        filename="/data/nexar/00123.mp4",
        frame_inds=np.arange(15),
        clip_len=5,
        fps=30,
        crop_bbox=np.array([1, 2, 100, 101]),
        flip=False,
    )
    diagnostics = {}
    AnticipationHead._future_frame_regularization_loss(
        torch.tensor([[0.0, 1.0, 3.0]]), [sample], diagnostics=diagnostics
    )
    diagnostics["loss_weight"] = 1.5
    runner = _runner()
    runner.model = SimpleNamespace(
        module=SimpleNamespace(
            cls_head=SimpleNamespace(_last_ffr_diagnostics=diagnostics)
        )
    )
    hook = RunDiagnosticsHook()
    hook.diagnostics_dir = tmp_path

    hook.after_train_iter(
        runner,
        batch_idx=0,
        data_batch={"data_samples": [sample]},
        outputs={"loss": torch.tensor(1.0), "loss_ffr": torch.tensor(3.75)},
    )

    batch_row = json.loads(
        (tmp_path / "training_batch_metrics_rank_0.jsonl").read_text()
    )
    assert batch_row["ffr_batch"]["global_positive_count"] == 1.0
    sample_row = json.loads(
        (tmp_path / "training_ffr_sample_metrics_rank_0.jsonl").read_text()
    )
    assert sample_row["video_id"] == "00123"
    assert sample_row["risk_logits"] == [0.0, 1.0, 3.0]


def test_gradient_clipping_triggers_logit_trajectory_even_for_small_ffr(tmp_path):
    sample = _sample_with_ffr(torch.tensor([0.0, 0.1, 0.2]))
    hook = RunDiagnosticsHook()
    hook.diagnostics_dir = tmp_path
    runner = _runner()
    runner.message_hub.log_scalars = {
        "train/grad_norm": SimpleNamespace(
            data=([41.0], [1]), current=lambda: torch.tensor(41.0)
        )
    }

    hook.after_train_iter(
        runner,
        batch_idx=2,
        data_batch={"data_samples": [sample]},
        outputs={"loss": torch.tensor(0.1), "loss_ffr": torch.tensor(0.015)},
    )

    sample_row = json.loads(
        (tmp_path / "training_ffr_sample_metrics_rank_0.jsonl").read_text()
    )
    assert sample_row["trigger_reasons"] == ["gradient_clipped"]
    assert sample_row["risk_logits"] == pytest.approx([0.0, 0.1, 0.2])


def test_validation_hook_passes_run_diagnostics_path_to_metric(tmp_path):
    class Metric:
        def set_diagnostics_dir(self, path):
            self.path = path

    metric = Metric()
    hook = RunDiagnosticsHook()
    hook.diagnostics_dir = tmp_path / "diagnostics"
    runner = _runner()
    runner.val_evaluator = SimpleNamespace(metrics=[metric])

    hook.before_val(runner)

    assert metric.path == hook.diagnostics_dir


def test_ffr_diagnostics_attach_to_action_data_sample_metainfo():
    sample = ActionDataSample()
    sample.set_field(True, "target")
    sample.set_field("00042", "video_id")
    sample.set_field(np.arange(10), "frame_inds")
    sample.set_field(5, "clip_len")
    diagnostics = {}
    scores = torch.tensor([[0.0, 1.0]], requires_grad=True)

    AnticipationHead._future_frame_regularization_loss(
        scores, [sample], diagnostics=diagnostics)
    diagnostics["loss_weight"] = 1.5
    AnticipationHead._attach_ffr_diagnostics([sample], diagnostics)

    sample_ffr, batch_ffr = RunDiagnosticsHook._ffr_diagnostics(sample)
    assert sample_ffr["ffr_raw"].item() == 1.0
    assert batch_ffr["global_positive_count"].item() == 1.0
    assert RunDiagnosticsHook._sample_value(sample, "video_id") == "00042"
