"""AI settings + 'AI describe' result dialog."""
from __future__ import annotations
from typing import Optional, Callable
from PySide6.QtCore import Qt, QSettings, QThread, Signal
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QFormLayout, QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox,
    QDialogButtonBox, QLabel, QTextEdit, QPushButton, QHBoxLayout,
    QMessageBox, QPlainTextEdit,
)
from PySide6.QtGui import QGuiApplication

from ...ai import AISettings


_QS_GROUP = "pydeax/ai"


def load_settings() -> AISettings:
    qs = QSettings("pydeax", "pydeax-app")
    qs.beginGroup(_QS_GROUP)
    s = AISettings(
        api_key  = qs.value("api_key", "", type=str),
        base_url = qs.value("base_url", "https://api.openai.com/v1", type=str),
        model    = qs.value("model", "gpt-4o-mini", type=str),
        vision_model = qs.value("vision_model", "gpt-4o-mini", type=str),
        max_tokens = qs.value("max_tokens", 800, type=int),
        temperature = qs.value("temperature", 0.3, type=float),
    )
    qs.endGroup()
    if not s.api_key:
        # Fall back to env var if QSettings empty
        env = AISettings.from_env()
        if env.api_key:
            return env
    return s


def save_settings(s: AISettings):
    qs = QSettings("pydeax", "pydeax-app")
    qs.beginGroup(_QS_GROUP)
    qs.setValue("api_key", s.api_key)
    qs.setValue("base_url", s.base_url)
    qs.setValue("model", s.model)
    qs.setValue("vision_model", s.vision_model)
    qs.setValue("max_tokens", s.max_tokens)
    qs.setValue("temperature", s.temperature)
    qs.endGroup()


class AISettingsDialog(QDialog):
    """Configure LLM endpoint (OpenAI-compatible)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("AI Settings")
        self.setMinimumWidth(520)
        s = load_settings()
        lay = QVBoxLayout(self)
        intro = QLabel(
            "Configure an OpenAI-compatible LLM endpoint. Works with "
            "<b>OpenAI</b>, <b>OpenRouter</b> (Anthropic, Google, Llama models), "
            "<b>Ollama</b> (local), <b>vLLM</b>, etc.")
        intro.setWordWrap(True)
        lay.addWidget(intro)

        f = QFormLayout()
        self.ed_key = QLineEdit(s.api_key); self.ed_key.setEchoMode(QLineEdit.Password)
        f.addRow("API key:", self.ed_key)

        # ---- Provider (Base URL) — known endpoints + Other ----------
        self.cb_provider = QComboBox()
        # (label, base_url) — empty url means "Other (custom)"
        self._provider_options = [
            ("OpenAI",                    "https://api.openai.com/v1"),
            ("OpenRouter",                "https://openrouter.ai/api/v1"),
            ("Anthropic (via OpenRouter)", "https://openrouter.ai/api/v1"),
            ("Groq",                      "https://api.groq.com/openai/v1"),
            ("Ollama (local)",            "http://localhost:11434/v1"),
            ("vLLM (local)",              "http://localhost:8000/v1"),
            ("Other (custom URL)...",     ""),
        ]
        for label, _url in self._provider_options:
            self.cb_provider.addItem(label)
        self.cb_provider.currentIndexChanged.connect(self._on_provider_changed)
        f.addRow("Provider:", self.cb_provider)
        self.ed_url = QLineEdit(s.base_url)
        self.ed_url.setPlaceholderText("https://api.openai.com/v1")
        f.addRow("Base URL:", self.ed_url)
        # Pre-select provider matching the saved URL (or "Other")
        try:
            for i, (_lbl, url) in enumerate(self._provider_options):
                if url and url.rstrip("/") == s.base_url.rstrip("/"):
                    self.cb_provider.setCurrentIndex(i); break
            else:
                self.cb_provider.setCurrentIndex(len(self._provider_options) - 1)
        except Exception:
            pass

        # ---- Text model — preset list + "Other" ----------------------
        self.cb_model = QComboBox(); self.cb_model.setEditable(True)
        self._text_models = [
            "gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "gpt-4.1",
            "claude-3-5-sonnet", "claude-3-5-haiku",
            "gemini-2.0-flash-exp", "gemini-1.5-pro",
            "llama-3.3-70b-versatile", "llama-3.1-8b-instant",
            "qwen2.5-72b-instruct",
            "deepseek-chat", "deepseek-r1",
            "Other (type custom name)...",
        ]
        for m in self._text_models:
            self.cb_model.addItem(m)
        self.cb_model.setCurrentText(s.model or "gpt-4o-mini")
        self.cb_model.currentIndexChanged.connect(self._on_text_model_changed)
        f.addRow("Text model:", self.cb_model)

        # ---- Vision model — preset list + "Other" --------------------
        self.cb_vision = QComboBox(); self.cb_vision.setEditable(True)
        self._vision_models = [
            "gpt-4o-mini", "gpt-4o", "gpt-4.1-mini",
            "claude-3-5-sonnet",
            "gemini-2.0-flash-exp", "gemini-1.5-pro",
            "llama-3.2-90b-vision",
            "Other (type custom name)...",
        ]
        for m in self._vision_models:
            self.cb_vision.addItem(m)
        self.cb_vision.setCurrentText(s.vision_model or "gpt-4o-mini")
        self.cb_vision.currentIndexChanged.connect(self._on_vision_model_changed)
        f.addRow("Vision model:", self.cb_vision)
        self.sb_tok = QSpinBox(); self.sb_tok.setRange(50, 4000); self.sb_tok.setValue(s.max_tokens)
        f.addRow("Max tokens:", self.sb_tok)
        self.sb_temp = QDoubleSpinBox(); self.sb_temp.setRange(0, 2)
        self.sb_temp.setSingleStep(0.1); self.sb_temp.setValue(s.temperature)
        f.addRow("Temperature:", self.sb_temp)
        lay.addLayout(f)

        # Test button
        test_row = QHBoxLayout()
        self.btn_test = QPushButton("Test connection")
        self.btn_test.clicked.connect(self._test)
        test_row.addWidget(self.btn_test); test_row.addStretch(1)
        lay.addLayout(test_row)
        self.lbl_test = QLabel(""); self.lbl_test.setWordWrap(True)
        lay.addWidget(self.lbl_test)

        bb = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept); bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    # ----- handlers for the provider/model dropdowns ---------------
    def _on_provider_changed(self, idx: int):
        """When user picks a provider, fill the Base URL and let them edit
        it (or open the field for custom URL on the 'Other' option)."""
        try:
            label, url = self._provider_options[idx]
        except IndexError:
            return
        if url:
            self.ed_url.setText(url)
            self.ed_url.setReadOnly(False)
        else:
            # "Other" -- clear and let user type
            self.ed_url.setReadOnly(False)
            self.ed_url.setFocus()
            if not self.ed_url.text().strip():
                self.ed_url.setPlaceholderText("https://your-endpoint/v1")

    def _on_text_model_changed(self, idx: int):
        # If user picks "Other", clear the field so they can type
        if idx >= 0 and self._text_models[idx].startswith("Other"):
            self.cb_model.setEditText("")
            self.cb_model.lineEdit().setFocus()

    def _on_vision_model_changed(self, idx: int):
        if idx >= 0 and self._vision_models[idx].startswith("Other"):
            self.cb_vision.setEditText("")
            self.cb_vision.lineEdit().setFocus()

    def values(self) -> AISettings:
        text_model = self.cb_model.currentText().strip()
        if text_model.startswith("Other"):
            text_model = ""
        vision_model = self.cb_vision.currentText().strip()
        if vision_model.startswith("Other"):
            vision_model = ""
        return AISettings(
            api_key=self.ed_key.text().strip(),
            base_url=self.ed_url.text().strip() or "https://api.openai.com/v1",
            model=text_model or "gpt-4o-mini",
            vision_model=vision_model or "gpt-4o-mini",
            max_tokens=self.sb_tok.value(),
            temperature=self.sb_temp.value(),
        )

    def _test(self):
        try:
            from ...ai import chat_complete
            reply = chat_complete("Reply with exactly: OK", settings=self.values(),
                                    system="You are a test bot.")
            self.lbl_test.setText(f'<span style="color:#2E933C;">Connection OK. '
                                    f'Reply: <i>{reply[:120]}</i></span>')
        except Exception as e:
            self.lbl_test.setText(f'<span style="color:#C44536;">Failed: {e}</span>')


class AIDescribeDialog(QDialog):
    """Two-pane dialog: editable prompt on the left, result on the right.

    Used for the 'AI describe loaded result' menu item. The runner
    callable is invoked in a worker QThread so the GUI stays responsive
    while the LLM thinks.
    """

    def __init__(self, default_prompt: str, runner: Callable[[str], str],
                 parent=None, title: str = "AI describe"):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(1100, 700)
        self._runner = runner
        lay = QVBoxLayout(self)
        intro = QLabel("Edit the prompt on the left, then click <b>Run</b>. "
                        "Output appears on the right and can be copied.")
        intro.setWordWrap(True)
        lay.addWidget(intro)

        body = QHBoxLayout()
        self.txt_prompt = QPlainTextEdit(default_prompt)
        self.txt_prompt.setMinimumWidth(420)
        body.addWidget(self.txt_prompt, 1)
        self.txt_out = QTextEdit(); self.txt_out.setReadOnly(True)
        self.txt_out.setMinimumWidth(480)
        body.addWidget(self.txt_out, 1)
        lay.addLayout(body, 1)

        ctrl = QHBoxLayout()
        self.btn_run = QPushButton("Run")
        self.btn_run.clicked.connect(self._run)
        ctrl.addWidget(self.btn_run)
        self.btn_copy = QPushButton("Copy result")
        self.btn_copy.clicked.connect(self._copy)
        ctrl.addWidget(self.btn_copy)
        ctrl.addStretch(1)
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        bb.rejected.connect(self.reject)
        ctrl.addWidget(bb)
        lay.addLayout(ctrl)

    def _run(self):
        prompt = self.txt_prompt.toPlainText()
        if not prompt.strip():
            return
        self.btn_run.setEnabled(False)
        self.txt_out.setHtml("<i>Thinking...</i>")
        try:
            reply = self._runner(prompt)
            self.txt_out.setPlainText(reply)
        except Exception as e:
            self.txt_out.setHtml(
                f'<span style="color:#C44536;">Error: {e}</span>')
        finally:
            self.btn_run.setEnabled(True)

    def _copy(self):
        QGuiApplication.clipboard().setText(self.txt_out.toPlainText())


class AIResultDialog(QDialog):
    """Simple read-only dialog that displays an AI-generated text result."""

    def __init__(self, text: str, title: str = "AI result", parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(820, 580)
        lay = QVBoxLayout(self)
        self.txt = QTextEdit(); self.txt.setReadOnly(True)
        self.txt.setPlainText(text)
        lay.addWidget(self.txt, 1)
        ctrl = QHBoxLayout()
        btn_copy = QPushButton("Copy to clipboard")
        btn_copy.clicked.connect(
            lambda: QGuiApplication.clipboard().setText(self.txt.toPlainText()))
        ctrl.addWidget(btn_copy)
        ctrl.addStretch(1)
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        bb.rejected.connect(self.reject)
        ctrl.addWidget(bb)
        lay.addLayout(ctrl)
