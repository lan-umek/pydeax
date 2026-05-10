"""Tests for the additional report formats."""
import pytest
from pathlib import Path

from pydeax import sbm
from pydeax.datasets import load_hospitals
from pydeax.report import generate_report


@pytest.fixture
def res():
    df = load_hospitals().reset_index()
    X = df[["x_doctors", "x_beds"]].to_numpy(float)
    Y = df[["y_outpatients", "y_inpatients"]].to_numpy(float)
    return sbm(X, Y, orientation="input", rts="vrs",
                dmu_names=df["DMU"].tolist())


@pytest.mark.parametrize("fmt,ext,marker", [
    ("html",      "html", "<html"),
    ("md_github", "md",   "<details"),
    ("tex_paper", "tex",  "booktabs"),
])
def test_format_writes_file_with_marker(tmp_path, res, fmt, ext, marker):
    out = tmp_path / f"r.{ext}"
    generate_report(res, out_path=str(out), fmt=fmt, title="T")
    assert out.exists()
    text = out.read_text(encoding="utf-8")
    assert marker in text


def test_pptx_writes_file(tmp_path, res):
    pptx = pytest.importorskip("pptx")
    out = tmp_path / "r.pptx"
    generate_report(res, out_path=str(out), fmt="pptx", title="T")
    assert out.exists()
    assert out.stat().st_size > 5000  # actual file, not empty


def test_unsupported_format_raises(tmp_path, res):
    with pytest.raises(ValueError, match="Unsupported"):
        generate_report(res, out_path=str(tmp_path / "x.bogus"),
                          fmt="bogus")


def test_html_with_plotly_chart(tmp_path, res):
    """When charts include a Plotly figure, HTML embeds it."""
    plotly = pytest.importorskip("plotly")
    import plotly.graph_objects as go
    fig = go.Figure(go.Bar(x=["A", "B"], y=[1, 2]))
    out = tmp_path / "with_chart.html"
    generate_report(res, out_path=str(out), fmt="html",
                      title="T", charts=[fig])
    text = out.read_text(encoding="utf-8")
    # Plotly inline JS marker
    assert "plotly" in text.lower()


def test_html_with_matplotlib_chart(tmp_path, res):
    """Charts include a matplotlib Figure -> HTML embeds as PNG."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    ax.plot([1, 2, 3])
    out = tmp_path / "with_mpl.html"
    generate_report(res, out_path=str(out), fmt="html",
                      title="T", charts=[fig])
    text = out.read_text(encoding="utf-8")
    assert "data:image/png;base64" in text
    plt.close(fig)


def test_tex_paper_has_required_packages(tmp_path, res):
    out = tmp_path / "p.tex"
    generate_report(res, out_path=str(out), fmt="tex_paper", title="T")
    text = out.read_text(encoding="utf-8")
    # All required packages
    for pkg in ["booktabs", "longtable", "hyperref", "geometry"]:
        assert pkg in text


def test_md_github_collapsible_sections(tmp_path, res):
    out = tmp_path / "g.md"
    generate_report(res, out_path=str(out), fmt="md_github", title="T")
    text = out.read_text(encoding="utf-8")
    assert "<details" in text
    assert "<summary>" in text
