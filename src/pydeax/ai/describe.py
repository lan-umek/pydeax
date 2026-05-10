"""High-level describe_*() helpers - call an LLM to interpret DEA outputs."""
from __future__ import annotations
import io
import base64
from typing import Optional, Dict, Any
import pandas as pd

from .client import AISettings, chat_complete, chat_complete_vision


DEFAULT_PROMPTS = {
    "table": (
        "You are interpreting a Data Envelopment Analysis result.\n"
        "Context: {context}\n\n"
        "Table:\n{table}\n\n"
        "Please provide a concise interpretation in 5-8 sentences:\n"
        "1. State the overall pattern (mean / spread / number efficient).\n"
        "2. Highlight the top and bottom performers.\n"
        "3. Identify outliers or surprising values.\n"
        "4. Suggest two practical implications for managers.\n"
        "5. Keep tone neutral and academic."
    ),
    "figure": (
        "You are interpreting a Data Envelopment Analysis chart.\n"
        "Context: {context}\n\n"
        "Please describe what the chart shows and its key insights in "
        "5-7 sentences. Be specific about trends, outliers, and any "
        "comparisons that are visible. Avoid restating obvious labels."
    ),
    "result": (
        "You are summarising a Data Envelopment Analysis run.\n"
        "Model: {model}\nNumber of DMUs: {n}\n"
        "Mean efficiency: {mean_eff:.4f}, # fully efficient: {n_eff}\n"
        "Top 5: {top}\nBottom 5: {bot}\n"
        "Context: {context}\n\n"
        "Provide a 6-9 sentence executive summary suitable for a non-technical "
        "audience: what the analysis measured, what the headline numbers are, "
        "what the most efficient and least efficient DMUs look like, and what "
        "concrete recommendations follow."
    ),
}


def describe_table(df: pd.DataFrame, *, context: str = "",
                    prompt_template: Optional[str] = None,
                    settings: Optional[AISettings] = None,
                    max_rows: int = 50) -> str:
    """Generate an LLM interpretation of a DataFrame."""
    if prompt_template is None:
        prompt_template = DEFAULT_PROMPTS["table"]
    table_str = df.head(max_rows).to_string(max_cols=20, max_colwidth=30)
    prompt = prompt_template.format(context=context or "(no extra context)",
                                     table=table_str)
    return chat_complete(prompt, settings=settings)


def describe_figure(fig, *, context: str = "",
                     prompt_template: Optional[str] = None,
                     settings: Optional[AISettings] = None) -> str:
    """Generate an LLM interpretation of a matplotlib Figure (vision model)."""
    if prompt_template is None:
        prompt_template = DEFAULT_PROMPTS["figure"]
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    buf.seek(0)
    img_b64 = base64.b64encode(buf.read()).decode("ascii")
    prompt = prompt_template.format(context=context or "(no extra context)")
    return chat_complete_vision(prompt, img_b64, settings=settings)


def describe_result(result, *, context: str = "",
                     prompt_template: Optional[str] = None,
                     settings: Optional[AISettings] = None) -> str:
    """Generate an executive summary of a DEAResult."""
    import numpy as np
    if prompt_template is None:
        prompt_template = DEFAULT_PROMPTS["result"]
    eff = np.asarray(result.efficiency, float)
    eff_clean = eff[~np.isnan(eff)]
    names = result.dmu_names or [f"DMU{i+1}" for i in range(len(eff))]
    order = np.argsort(eff)
    top = ", ".join([f"{names[i]} ({eff[i]:.3f})" for i in order[-5:][::-1]])
    bot = ", ".join([f"{names[i]} ({eff[i]:.3f})" for i in order[:5]])
    prompt = prompt_template.format(
        model=result.model, n=len(eff),
        mean_eff=eff_clean.mean(),
        n_eff=int(((np.abs(eff - 1) < 1e-6)).sum()),
        top=top, bot=bot,
        context=context or "(no extra context)",
    )
    return chat_complete(prompt, settings=settings)


__all__ = ["describe_table", "describe_figure", "describe_result",
           "DEFAULT_PROMPTS"]
