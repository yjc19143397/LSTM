# -*- coding: utf-8 -*-
"""权重保存/加载与设备解析测试。"""
import _path_setup  # noqa: F401

import os

import pytest
import torch

from llm_lab.checkpoint import load_checkpoint, save_checkpoint
from llm_lab.config import (ARTIFACTS_DIR, CHECKPOINT_DIR, DEVICE_CHOICES,
                            MERGES_PATH, ROOT_DIR, resolve_device, resolve_project_path)
from llm_lab.models import GPT


def test_training_artifacts_are_inside_project():
    from llm_lab.cli.main import build_parser

    parser = build_parser()
    char_args = parser.parse_args(["char-lstm"])
    transformer_args = parser.parse_args(["transformer"])
    assert not os.path.isabs(ARTIFACTS_DIR)
    artifact_root = resolve_project_path(ARTIFACTS_DIR)
    assert os.path.commonpath([ROOT_DIR, artifact_root]) == ROOT_DIR
    artifact_paths = [CHECKPOINT_DIR, MERGES_PATH, char_args.checkpoint,
                      transformer_args.checkpoint]
    assert all(not os.path.isabs(path) for path in artifact_paths)
    resolved_paths = [resolve_project_path(path) for path in artifact_paths]
    assert os.path.commonpath([artifact_root, *resolved_paths]) == artifact_root


def test_checkpoint_roundtrip(tmp_path):
    path = tmp_path / "gpt.pt"
    model = GPT(32, 16, 1, 2, 16)
    save_checkpoint(
        str(path),
        model_type="gpt",
        state_dict=model.state_dict(),
        model_config={"vocab_size": 32, "block_size": 16, "n_layer": 1,
                      "n_head": 2, "n_embd": 16},
    )

    ckpt = load_checkpoint(str(path))
    assert ckpt["model_type"] == "gpt"
    assert ckpt["model_config"]["n_embd"] == 16
    for key, value in model.state_dict().items():
        assert torch.equal(value, ckpt["state_dict"][key])


def test_load_missing_checkpoint():
    with pytest.raises(FileNotFoundError):
        load_checkpoint("definitely_not_exists.pt")


def test_resolve_device_explicit():
    assert resolve_device("cpu") == "cpu"
    if torch.cuda.is_available():
        assert resolve_device("cuda") == "cuda"
    else:
        with pytest.raises(SystemExit):
            resolve_device("cuda")


def test_resolve_device_npu_requires_torch_npu():
    from llm_lab.config import _npu_available

    if _npu_available():
        assert resolve_device("npu") == "npu"
    else:
        with pytest.raises(SystemExit):
            resolve_device("npu")


def test_resolve_device_auto():
    assert resolve_device("auto") in (set(DEVICE_CHOICES) - {"auto"})


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))
