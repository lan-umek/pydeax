"""Tests for pydeax.ai advisors. Uses monkeypatched chat_complete to
avoid real API calls."""
import pytest
import numpy as np
import pandas as pd

from pydeax.ai import advisors
from pydeax import ccr


# Monkeypatch for all tests in this file
@pytest.fixture(autouse=True)
def fake_chat(monkeypatch):
    captured = {}
    def _fake_chat_complete(prompt, settings=None, **kw):
        captured["prompt"] = prompt
        return "FAKE_LLM_RESPONSE: " + prompt[:80]
    monkeypatch.setattr(advisors, "chat_complete", _fake_chat_complete)
    return captured


# ---------- 1.1 suggest_model
def test_suggest_model_basic(fake_chat):
    X = np.random.default_rng(0).uniform(1, 10, (20, 2))
    Y = np.random.default_rng(1).uniform(1, 100, (20, 1))
    result = advisors.suggest_model(X, Y)
    assert "FAKE_LLM_RESPONSE" in result
    # Prompt should mention shape
    assert "20" in fake_chat["prompt"]   # n
    assert "2" in fake_chat["prompt"]    # m


def test_suggest_model_detects_negatives(fake_chat):
    X = np.array([[1.0, 2.0], [3.0, -1.0]])  # has negative
    Y = np.array([[1.0], [2.0]])
    advisors.suggest_model(X, Y)
    assert "Negative values present: True" in fake_chat["prompt"]


def test_suggest_model_detects_panel(fake_chat):
    X = np.random.default_rng(0).uniform(1, 10, (10, 2))
    Y = np.random.default_rng(1).uniform(1, 100, (10, 1))
    advisors.suggest_model(X, Y, is_panel=True)
    assert "Panel data" in fake_chat["prompt"]
    assert "True" in fake_chat["prompt"]


# ---------- 1.2 explain_peer
def test_explain_peer_basic(fake_chat):
    rng = np.random.default_rng(0)
    X = rng.uniform(1, 10, (8, 2))
    Y = rng.uniform(1, 100, (8, 1))
    res = ccr(X, Y, orientation="input",
                dmu_names=[f"DMU{i+1}" for i in range(8)])
    out = advisors.explain_peer(res, dmu_index=0, X=X, Y=Y)
    assert "FAKE_LLM_RESPONSE" in out
    assert "DMU1" in fake_chat["prompt"]
    assert "lambda" in fake_chat["prompt"]


def test_explain_peer_handles_no_io_data(fake_chat):
    rng = np.random.default_rng(0)
    X = rng.uniform(1, 10, (5, 1))
    Y = rng.uniform(1, 50, (5, 1))
    res = ccr(X, Y, orientation="input")
    # Without X, Y the function should still build a prompt
    out = advisors.explain_peer(res, dmu_index=0)
    assert "FAKE_LLM_RESPONSE" in out
    assert "not supplied" in fake_chat["prompt"]


# ---------- 1.3 describe_dataset
def test_describe_dataset_basic(fake_chat):
    df = pd.DataFrame({
        "DMU": ["A", "B", "C"],
        "x_doctors": [10, 20, 15],
        "y_outpatients": [100, 200, 150],
    })
    result = advisors.describe_dataset(df)
    assert "FAKE_LLM_RESPONSE" in result
    # Prompt should contain column names
    assert "x_doctors" in fake_chat["prompt"]
    assert "y_outpatients" in fake_chat["prompt"]


def test_describe_dataset_with_context(fake_chat):
    df = pd.DataFrame({"a": [1, 2, 3]})
    advisors.describe_dataset(df, context="Annual hospital survey 2023")
    assert "Annual hospital survey 2023" in fake_chat["prompt"]


# ---------- 1.5 generate_yaml
def test_generate_yaml_basic(fake_chat, monkeypatch):
    """Override fake to return a believable YAML."""
    def _yaml_fake(prompt, settings=None, **kw):
        return """name: test
data:
  source: builtin
  name: hospitals
roles:
  dmu: DMU
  inputs: [x_doctors]
  outputs: [y_outpatients]
model:
  name: bcc
  orientation: input
"""
    monkeypatch.setattr(advisors, "chat_complete", _yaml_fake)
    yaml_text = advisors.generate_yaml("Run BCC input on hospitals")
    assert "name: test" in yaml_text
    assert "ccr" in yaml_text or "bcc" in yaml_text


def test_generate_yaml_strips_markdown_fences(monkeypatch):
    def _fenced(prompt, settings=None, **kw):
        return "```yaml\nname: x\n```"
    monkeypatch.setattr(advisors, "chat_complete", _fenced)
    out = advisors.generate_yaml("...")
    assert "```" not in out
    assert "name: x" in out


def test_generate_yaml_with_dataframe(fake_chat):
    df = pd.DataFrame({"DMU": ["A"], "x": [1], "y": [2]})
    advisors.generate_yaml("...", df=df)
    assert "DMU" in fake_chat["prompt"]
    assert "x" in fake_chat["prompt"]
