# -*- coding: utf-8 -*-
"""PyQt6 参数拼装测试，不显示窗口也不启动子进程。"""
import _path_setup  # noqa: F401

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt6.QtWidgets")

from PyQt6.QtWidgets import QApplication

from llm_lab.config import DEVICE_CHOICES
from llm_lab.gui import MainWindow


@pytest.fixture
def window():
    app = QApplication.instance() or QApplication([])
    instance = MainWindow()
    yield instance
    instance.close()
    app.processEvents()


def test_char_lstm_never_passes_custom_data(window):
    window.model_combo.setCurrentText("char-lstm")
    window.custom_data_edit.setText("should_not_be_used.txt")

    arguments = window._build_arguments()

    assert "--data" not in arguments
    assert arguments[arguments.index("--corpus") + 1] == "poetry"
    assert [window.device_combo.itemText(i)
            for i in range(window.device_combo.count())] == DEVICE_CHOICES


def test_transformer_custom_data_replaces_corpus(window, tmp_path):
    data_path = tmp_path / "custom.txt"
    data_path.write_text("custom corpus", encoding="utf-8")
    window.model_combo.setCurrentText("transformer")
    window.custom_data_edit.setText(str(data_path))

    arguments = window._build_arguments()

    assert arguments[arguments.index("--data") + 1] == str(data_path)
    assert "--corpus" not in arguments


def test_transformer_quick_run_arguments(window):
    window.model_combo.setCurrentText("transformer")
    window.quick_run_checkbox.setChecked(True)

    arguments = window._build_arguments()

    expected = {
        "--n-layer": "4",
        "--n-head": "4",
        "--n-embd": "192",
        "--block-size": "128",
        "--batch-size": "16",
    }
    for flag, value in expected.items():
        assert arguments[arguments.index(flag) + 1] == value
