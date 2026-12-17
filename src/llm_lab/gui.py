# -*- coding: utf-8 -*-
"""通过现有命令行入口运行训练与生成的 PyQt6 桌面界面。"""
from __future__ import annotations

import codecs
import os
import re
import sys

from PyQt6.QtCore import QProcess, QProcessEnvironment
from PyQt6.QtGui import QCloseEvent
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .config import CHECKPOINT_DIR, DEVICE_CHOICES


# 从 src/llm_lab/gui.py 上溯三级得到项目根目录。
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUN_SCRIPT = os.path.join(PROJECT_ROOT, "run.py")
LOG_SEPARATOR_RE = re.compile(r"\r\n|\r|\n")
TQDM_PERCENT_RE = re.compile(r"(?<!\d)(100|\d{1,2})%")


class MainWindow(QMainWindow):
    """模型参数设置、子进程控制与日志展示窗口。"""

    def __init__(self) -> None:
        super().__init__()
        self._running = False
        self._cancelling = False
        self._active_steps = 0
        self._output_buffer = ""
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

        self._process = QProcess(self)
        self._process.setWorkingDirectory(PROJECT_ROOT)
        self._process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert("PYTHONUNBUFFERED", "1")
        environment.insert("PYTHONIOENCODING", "utf-8")
        self._process.setProcessEnvironment(environment)

        self._build_ui()
        self._process.readyReadStandardOutput.connect(self._read_process_output)
        self._process.finished.connect(self._on_process_finished)
        self._process.errorOccurred.connect(self._on_process_error)

    def _build_ui(self) -> None:
        """创建可随窗口缩放的中文参数区、操作区和日志区。"""
        self.setWindowTitle("LLM Lab - 模型训练与文本生成")
        self.resize(980, 760)
        self.setMinimumSize(760, 600)

        central = QWidget(self)
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(14, 14, 14, 14)
        main_layout.setSpacing(10)

        description = QLabel("使用现有 Python CLI 训练模型或加载权重生成文本。")
        main_layout.addWidget(description)

        self.settings_group = QGroupBox("运行参数")
        grid = QGridLayout(self.settings_group)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(9)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)

        self.model_combo = QComboBox()
        self.model_combo.addItems(["char-lstm", "transformer"])
        grid.addWidget(QLabel("模型"), 0, 0)
        grid.addWidget(self.model_combo, 0, 1)

        self.steps_spin = QSpinBox()
        self.steps_spin.setRange(0, 10_000_000)
        self.steps_spin.setValue(2000)
        self.steps_spin.setToolTip(
            "设为 0 时仅生成；Transformer 大模型建议先用 200–500 步，快速试跑可降低模型规模")
        grid.addWidget(QLabel("训练步数（0 = 只生成）"), 0, 2)
        grid.addWidget(self.steps_spin, 0, 3)

        self.corpus_combo = QComboBox()
        grid.addWidget(QLabel("内置语料"), 1, 0)
        grid.addWidget(self.corpus_combo, 1, 1)

        self.max_tokens_spin = QSpinBox()
        self.max_tokens_spin.setRange(0, 1_000_000)
        self.max_tokens_spin.setValue(100)
        grid.addWidget(QLabel("最大生成长度"), 1, 2)
        grid.addWidget(self.max_tokens_spin, 1, 3)

        self.custom_data_edit = QLineEdit()
        self.custom_data_edit.setClearButtonEnabled(True)
        self.custom_data_edit.setPlaceholderText("可选；填写后使用 --data，并不再传 --corpus")
        self.custom_data_edit.setToolTip("仅 transformer 支持自定义 UTF-8 文本语料")
        custom_data_row, self.custom_data_button = self._make_path_row(
            self.custom_data_edit, self._browse_custom_data)
        grid.addWidget(QLabel("自定义 UTF-8 语料"), 2, 0)
        grid.addWidget(custom_data_row, 2, 1, 1, 3)

        self.prompt_edit = QLineEdit()
        self.prompt_edit.setClearButtonEnabled(True)
        self.prompt_edit.setPlaceholderText("可选；留空则使用 CLI 内置生成示例")
        grid.addWidget(QLabel("生成提示词（prompt）"), 3, 0)
        grid.addWidget(self.prompt_edit, 3, 1, 1, 3)

        self.temperature_spin = QDoubleSpinBox()
        self.temperature_spin.setRange(0.0, 10.0)
        self.temperature_spin.setDecimals(2)
        self.temperature_spin.setSingleStep(0.1)
        self.temperature_spin.setValue(0.9)
        grid.addWidget(QLabel("采样温度（temperature）"), 4, 0)
        grid.addWidget(self.temperature_spin, 4, 1)

        self.top_k_spin = QSpinBox()
        self.top_k_spin.setRange(1, 1_000_000)
        self.top_k_spin.setValue(40)
        grid.addWidget(QLabel("Top-k"), 4, 2)
        grid.addWidget(self.top_k_spin, 4, 3)

        self.device_combo = QComboBox()
        self.device_combo.addItems(DEVICE_CHOICES)
        grid.addWidget(QLabel("运行设备"), 5, 0)
        grid.addWidget(self.device_combo, 5, 1)

        self.quick_run_checkbox = QCheckBox("Transformer 快速试跑")
        self.quick_run_checkbox.setToolTip(
            "新训练使用 4 层、4 头、192 维、上下文 128、批大小 16；加载权重时以权重配置为准")
        grid.addWidget(self.quick_run_checkbox, 5, 2, 1, 2)

        self.checkpoint_edit = QLineEdit()
        self.checkpoint_edit.setClearButtonEnabled(True)
        checkpoint_row, _ = self._make_path_row(
            self.checkpoint_edit, self._browse_checkpoint)
        grid.addWidget(QLabel("权重保存路径"), 6, 0)
        grid.addWidget(checkpoint_row, 6, 1, 1, 3)

        self.load_edit = QLineEdit()
        self.load_edit.setClearButtonEnabled(True)
        self.load_edit.setPlaceholderText("可选；加载已有 .pt 权重，配合训练步数 0 可只生成")
        load_row, _ = self._make_path_row(self.load_edit, self._browse_load)
        grid.addWidget(QLabel("加载权重（可选）"), 7, 0)
        grid.addWidget(load_row, 7, 1, 1, 3)

        main_layout.addWidget(self.settings_group)

        button_layout = QHBoxLayout()
        self.status_label = QLabel("就绪")
        button_layout.addWidget(self.status_label)
        button_layout.addStretch(1)
        self.start_button = QPushButton("开始")
        self.start_button.setDefault(True)
        self.cancel_button = QPushButton("取消")
        self.cancel_button.setEnabled(False)
        button_layout.addWidget(self.start_button)
        button_layout.addWidget(self.cancel_button)
        main_layout.addLayout(button_layout)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("%p%")
        main_layout.addWidget(self.progress_bar)

        log_group = QGroupBox("运行日志")
        log_layout = QVBoxLayout(log_group)
        self.log_edit = QPlainTextEdit()
        self.log_edit.setReadOnly(True)
        self.log_edit.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.log_edit.setMaximumBlockCount(20_000)
        self.log_edit.setPlaceholderText("子进程的标准输出和错误输出将在这里合并显示。")
        log_layout.addWidget(self.log_edit)
        main_layout.addWidget(log_group, 1)

        self.start_button.clicked.connect(self._start_process)
        self.cancel_button.clicked.connect(self._cancel_process)
        self.model_combo.currentTextChanged.connect(self._on_model_changed)
        self.custom_data_edit.textChanged.connect(self._update_corpus_availability)
        self._on_model_changed(self.model_combo.currentText())

    def _make_path_row(self, line_edit: QLineEdit, callback) -> tuple[QWidget, QPushButton]:
        """组成路径输入框和浏览按钮，避免路径区在缩放时挤压按钮。"""
        container = QWidget()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        button = QPushButton("浏览…")
        button.clicked.connect(callback)
        layout.addWidget(line_edit, 1)
        layout.addWidget(button)
        return container, button

    def _on_model_changed(self, _model: str) -> None:
        """切换语料选项、自定义文件可用性及默认权重路径。"""
        is_transformer = self.model_combo.currentText() == "transformer"
        corpora = (["shakespeare", "nltk-words"] if is_transformer
                   else ["poetry", "nltk-words"])
        self.corpus_combo.blockSignals(True)
        self.corpus_combo.clear()
        self.corpus_combo.addItems(corpora)
        self.corpus_combo.blockSignals(False)

        self.custom_data_edit.setEnabled(is_transformer)
        self.custom_data_button.setEnabled(is_transformer)
        self.quick_run_checkbox.setEnabled(is_transformer)
        self._update_corpus_availability()

        checkpoint_name = "transformer.pt" if is_transformer else "char_lstm.pt"
        default_checkpoint = os.path.join(CHECKPOINT_DIR, checkpoint_name)
        self.checkpoint_edit.setText(default_checkpoint)

    def _update_corpus_availability(self) -> None:
        """自定义语料非空时禁用内置语料，直观对应 CLI 的互斥参数。"""
        has_custom_data = bool(self.custom_data_edit.text().strip())
        is_transformer = self.model_combo.currentText() == "transformer"
        self.corpus_combo.setEnabled(not (is_transformer and has_custom_data))

    def _browse_checkpoint(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "选择权重保存路径", self.checkpoint_edit.text(),
            "PyTorch 权重 (*.pt);;所有文件 (*)")
        if path:
            self.checkpoint_edit.setText(path)

    def _browse_load(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择要加载的权重", self.load_edit.text() or PROJECT_ROOT,
            "PyTorch 权重 (*.pt);;所有文件 (*)")
        if path:
            self.load_edit.setText(path)

    def _browse_custom_data(self) -> None:
        initial = self.custom_data_edit.text() or os.path.join(PROJECT_ROOT, "data")
        path, _ = QFileDialog.getOpenFileName(
            self, "选择 UTF-8 语料文件", initial,
            "文本文件 (*.txt);;所有文件 (*)")
        if path:
            self.custom_data_edit.setText(path)

    def _build_arguments(self) -> list[str]:
        """按当前控件值建立参数列表，不经过 shell 拼接或解析。"""
        model = self.model_combo.currentText()
        arguments = [
            RUN_SCRIPT,
            model,
            "--steps", str(self.steps_spin.value()),
            "--max-new-tokens", str(self.max_tokens_spin.value()),
            "--temperature", f"{self.temperature_spin.value():g}",
            "--top-k", str(self.top_k_spin.value()),
            "--device", self.device_combo.currentText(),
            "--checkpoint", self.checkpoint_edit.text().strip(),
        ]
        if model == "transformer" and self.quick_run_checkbox.isChecked():
            arguments.extend([
                "--n-layer", "4", "--n-head", "4", "--n-embd", "192",
                "--block-size", "128", "--batch-size", "16",
            ])

        custom_data = self.custom_data_edit.text().strip()
        if model == "transformer" and custom_data:
            arguments.extend(["--data", custom_data])
        else:
            arguments.extend(["--corpus", self.corpus_combo.currentText()])

        prompt = self.prompt_edit.text()
        if prompt.strip():
            arguments.extend(["--prompt", prompt])
        load_path = self.load_edit.text().strip()
        if load_path:
            arguments.extend(["--load", load_path])
        return arguments

    def _start_process(self) -> None:
        """启动项目根目录下的 run.py，始终显式传入 checkpoint。"""
        if self._process.state() != QProcess.ProcessState.NotRunning:
            return
        if not self.checkpoint_edit.text().strip():
            QMessageBox.warning(self, "缺少权重保存路径", "请填写 checkpoint 保存路径。")
            return

        self._active_steps = self.steps_spin.value()
        self._cancelling = False
        self._output_buffer = ""
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.log_edit.clear()
        if self._active_steps == 0:
            self.progress_bar.setRange(0, 0)
            self.progress_bar.setFormat("正在生成…")
        else:
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("%p%")

        self._process.setProgram(sys.executable)
        self._process.setArguments(self._build_arguments())
        self._set_running(True)
        self.status_label.setText("正在训练并生成…" if self._active_steps else "正在生成…")
        self._process.start()

    def _set_running(self, running: bool) -> None:
        self._running = running
        self.settings_group.setEnabled(not running)
        self.start_button.setEnabled(not running)
        self.cancel_button.setEnabled(running)

    def _cancel_process(self) -> None:
        """按任务要求直接 kill 子进程，不发送交互输入。"""
        if self._process.state() == QProcess.ProcessState.NotRunning:
            return
        self._cancelling = True
        self.cancel_button.setEnabled(False)
        self.status_label.setText("正在取消…")
        self._process.kill()

    def _read_process_output(self) -> None:
        self._consume_process_output(final=False)

    def _consume_process_output(self, final: bool) -> None:
        """增量解码 UTF-8，避免多字节字符跨读取边界时被截断。"""
        data = bytes(self._process.readAllStandardOutput())
        text = self._decoder.decode(data, final=final)
        self._feed_output_text(text, final=final)
        if final:
            self._decoder.reset()

    def _feed_output_text(self, text: str, final: bool = False) -> None:
        """把换行符及 tqdm 的回车符统一整理为逐行日志。"""
        self._output_buffer += text
        while True:
            match = LOG_SEPARATOR_RE.search(self._output_buffer)
            if match is None:
                break
            # 回车位于块尾时暂候下一块，以识别跨块的 CRLF。
            if (not final and match.group() == "\r"
                    and match.end() == len(self._output_buffer)):
                break
            line = self._output_buffer[:match.start()]
            self._output_buffer = self._output_buffer[match.end():]
            self._append_log_line(line)

        if final:
            if self._output_buffer:
                self._append_log_line(self._output_buffer)
            self._output_buffer = ""
        elif self._output_buffer:
            # 即使 tqdm 尚未写下一次回车，也尽量采用当前最新百分比。
            self._update_progress_from_line(self._output_buffer)

    def _append_log_line(self, line: str) -> None:
        if line:
            self.log_edit.appendPlainText(line)
        self._update_progress_from_line(line)

    def _update_progress_from_line(self, line: str) -> None:
        if self._active_steps <= 0:
            return
        matches = TQDM_PERCENT_RE.findall(line)
        if matches:
            self.progress_bar.setValue(int(matches[-1]))

    def _on_process_finished(self, exit_code: int, exit_status: QProcess.ExitStatus) -> None:
        if not self._running:
            return
        self._consume_process_output(final=True)
        self._set_running(False)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setFormat("%p%")

        succeeded = (exit_status == QProcess.ExitStatus.NormalExit and exit_code == 0)
        if self._cancelling:
            self.status_label.setText("已取消")
            self._append_log_line("任务已取消。")
        elif succeeded:
            self.status_label.setText("已完成")
            self.progress_bar.setValue(100)
            self._append_log_line("进程正常结束（退出码 0）。")
        else:
            self.status_label.setText("运行失败")
            self._append_log_line(f"进程异常结束（退出码 {exit_code}）。")
        self._cancelling = False

    def _on_process_error(self, error: QProcess.ProcessError) -> None:
        if self._cancelling and error == QProcess.ProcessError.Crashed:
            return
        self._append_log_line(f"进程错误：{self._process.errorString()}")
        if error == QProcess.ProcessError.FailedToStart:
            self._set_running(False)
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("%p%")
            self.status_label.setText("启动失败")
            self._cancelling = False

    def closeEvent(self, event: QCloseEvent) -> None:
        """关闭窗口前终止并回收仍在运行的子进程。"""
        if self._process.state() != QProcess.ProcessState.NotRunning:
            self._cancelling = True
            self._process.kill()
            self._process.waitForFinished(5000)
        event.accept()


def main() -> None:
    """启动独立桌面应用。"""
    app = QApplication(sys.argv)
    app.setApplicationName("LLM Lab")
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
