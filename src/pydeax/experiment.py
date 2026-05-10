"""YAML-driven, reproducible DEA experiments.

An *experiment file* fully specifies a DEA run: where the data comes from,
which roles the columns play, which model to run with which parameters,
and where to write the results. Two people can re-run the same experiment
file and get bit-identical efficiency scores - which is the whole point.

Example experiment file::

    name: charnes1981 baseline CCR
    description: |
        Replicate the input-oriented CCR analysis of the Program
        Follow-Through dataset from Charnes, Cooper & Rhodes (1981).

    data:
      source: builtin
      name: charnes1981

    roles:
      dmu: DMU
      inputs:  [EducLevelMother, Highschool, ParentVisits]
      outputs: [Reading, Math, SelfEsteem]

    model:
      name: ccr
      orientation: input

    output:
      path: results/charnes1981.csv
      format: csv

    reproducibility:
      seed: 42

Run with::

    python -m pydeax run experiment.yaml
    # or programmatically
    from pydeax.experiment import Experiment
    Experiment.from_yaml("experiment.yaml").run().save()
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from pathlib import Path
import hashlib
import json
import os
import numpy as np
import pandas as pd

from . import __version__ as _PYDEAX_VERSION


# ===========================================================================
# Model registry: name -> (callable, output_fields_keep)
# ===========================================================================
def _model_registry():
    """Lazy import to avoid circular imports."""
    from . import (ccr, bcc, nirs, ndrs, fdh,
                    additive, sbm, ddf, russell, erm,
                    super_efficiency, cross_efficiency, game_cross_efficiency,
                    rdm, modified_sbm, super_sbm,
                    csw_aggregate, csw_max_min,
                    order_m, order_alpha,
                    centralized_input, centralized_output,
                    fare_primont, hicks_moorsteen,
                    # phase 1 additions
                    malmquist, window_analysis, dynamic_dea, dynamic_sbm,
                    two_stage_relational, three_stage,
                    fuzzy_alpha_cut, simar_wilson_bootstrap,
                    # phase 2 (Advanced dialog)
                    inverse_input_change, inverse_output_change,
                    inverse_target_outputs,
                    goal_programming_dea, goal_programming_dea_panel,
                    imprecise_dea,
                    conditional_order_m, conditional_order_alpha,
                    # cat-3a extensions
                    super_efficiency_ap, csw_compromise,
                    dual_frontier, cone_ratio_ccr, categorical_dea)
    from .stats.dea_tests import (banker_rts_test, simar_wilson_rts_test,
                                     banker_group_test, ks_efficiency_test,
                                     mannwhitney_efficiency_test,
                                     li_density_test)
    return {
        # radial
        "ccr":  ccr,  "bcc":  bcc,  "nirs": nirs, "ndrs": ndrs, "fdh": fdh,
        # non-radial
        "additive": additive, "sbm": sbm, "ddf": ddf,
        "russell": russell, "erm": erm,
        # extensions
        "super_efficiency":  super_efficiency,
        "cross_efficiency":  cross_efficiency,
        # negative-data
        "rdm":          rdm,
        "modified_sbm": modified_sbm,
        # super-eff
        "super_sbm": super_sbm,
        # CSW
        "csw_aggregate": csw_aggregate,
        "csw_max_min":   csw_max_min,
        # game-theoretic
        "game_cross_efficiency": game_cross_efficiency,
        # partial frontiers
        "order_m":     order_m,
        "order_alpha": order_alpha,
        # centralized
        "centralized_input":  centralized_input,
        "centralized_output": centralized_output,
        # productivity (panel)
        "hicks_moorsteen": hicks_moorsteen,
        "fare_primont":    fare_primont,
        # phase 1: panel models
        "malmquist":      malmquist,
        "window_analysis": window_analysis,
        "dynamic_dea":    dynamic_dea,
        "dynamic_sbm":    dynamic_sbm,
        # phase 1: multi-stage
        "two_stage_relational": two_stage_relational,
        "three_stage":          three_stage,
        # phase 1: stochastic / fuzzy
        "fuzzy_alpha_cut":        fuzzy_alpha_cut,
        "simar_wilson_bootstrap": simar_wilson_bootstrap,
        # phase 2: Advanced dialog models
        "inverse_input_change":  inverse_input_change,
        "inverse_output_change": inverse_output_change,
        "inverse_target_outputs": inverse_target_outputs,
        "goal_programming_dea":   goal_programming_dea,
        "goal_programming_dea_panel": goal_programming_dea_panel,
        "imprecise_dea":          imprecise_dea,
        "conditional_order_m":    conditional_order_m,
        "conditional_order_alpha": conditional_order_alpha,
        # phase 2: hypothesis tests
        "banker_rts_test":        banker_rts_test,
        "simar_wilson_rts_test":  simar_wilson_rts_test,
        "banker_group_test":      banker_group_test,
        "ks_efficiency_test":     ks_efficiency_test,
        "mannwhitney_efficiency_test": mannwhitney_efficiency_test,
        "li_density_test":        li_density_test,
        # cat-3a extensions
        "super_efficiency_ap": super_efficiency_ap,
        "csw_compromise":      csw_compromise,
        "dual_frontier":       dual_frontier,
        "cone_ratio_ccr":      cone_ratio_ccr,
        "categorical_dea":     categorical_dea,
    }


# ===========================================================================
# Hashing for reproducibility
# ===========================================================================
def _hash_dataframe(df: pd.DataFrame) -> str:
    """Stable SHA-256 hash of a DataFrame's *values*."""
    arr = df.to_numpy()
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _hash_dict(d: Dict[str, Any]) -> str:
    """Hash of an experiment-like dict for reproducibility check."""
    s = json.dumps(d, sort_keys=True, default=str)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


# ===========================================================================
# Data loaders
# ===========================================================================
def _load_data(spec: Dict[str, Any]) -> pd.DataFrame:
    """Resolve the ``data:`` block in an experiment file to a DataFrame."""
    src = spec.get("source", "csv")
    if src == "builtin":
        from . import datasets as _ds
        name = spec["name"]
        loader = getattr(_ds, f"load_{name}", None)
        if loader is None:
            raise ValueError(f"unknown built-in dataset {name!r}")
        df = loader()
        if hasattr(df, "reset_index") and df.index.name == "DMU":
            df = df.reset_index()
        return df
    if src == "csv":
        return pd.read_csv(spec["path"])
    if src == "xlsx":
        return pd.read_excel(spec["path"], sheet_name=spec.get("sheet", 0))
    if src == "external":
        from .sources import (fetch_eurostat, fetch_oecd, fetch_worldbank,
                                fetch_imf, fetch_who, fetch_ilo, fetch_fao,
                                fetch_surs, fetch_ecb)
        provider = spec.get("provider", "").lower()
        kw = {k: v for k, v in spec.items()
              if k not in ("source", "provider")}
        if provider == "eurostat":
            return fetch_eurostat(**kw)
        if provider == "oecd":
            return fetch_oecd(**kw)
        if provider in ("worldbank", "world_bank"):
            return fetch_worldbank(**kw)
        if provider == "imf": return fetch_imf(**kw)
        if provider == "who": return fetch_who(**kw)
        if provider == "ilo": return fetch_ilo(**kw)
        if provider == "fao": return fetch_fao(**kw)
        if provider == "surs": return fetch_surs(**kw)
        if provider == "ecb":  return fetch_ecb(**kw)
        raise ValueError(f"unknown external provider {provider!r}")
    raise ValueError(f"unknown data source {src!r}")


# ===========================================================================
# Experiment object
# ===========================================================================
@dataclass
class ExperimentResult:
    """Container for the output of an Experiment.run()."""
    name: str
    raw: Any                         # the model's native return value
    efficiency: Optional[pd.Series]  # if applicable
    summary: Dict[str, Any]
    data_hash: str
    config_hash: str
    pydeax_version: str

    def to_dataframe(self) -> pd.DataFrame:
        """Render the headline results as a DataFrame for saving."""
        if self.efficiency is not None:
            return self.efficiency.to_frame("efficiency")
        # Fallback: result was a dict
        if isinstance(self.raw, dict):
            scalar = {k: v for k, v in self.raw.items()
                      if not hasattr(v, "__len__") or isinstance(v, str)}
            return pd.DataFrame([scalar])
        if isinstance(self.raw, pd.DataFrame):
            return self.raw
        return pd.DataFrame()


@dataclass
class Experiment:
    """One YAML-driven, reproducible DEA experiment."""
    name: str
    description: str
    data_spec: Dict[str, Any]
    roles: Dict[str, Any]
    model_spec: Dict[str, Any]
    output_spec: Dict[str, Any] = field(default_factory=dict)
    reproducibility: Dict[str, Any] = field(default_factory=dict)
    _df: Optional[pd.DataFrame] = None
    _result: Optional[ExperimentResult] = None

    # ---------------------------------------------------- I/O
    @classmethod
    def from_yaml(cls, path) -> "Experiment":
        try:
            import yaml
        except ImportError as e:
            raise ImportError(
                "Reading YAML experiments requires the 'pyyaml' package."
            ) from e
        with open(path) as f:
            spec = yaml.safe_load(f)
        # Resolve any relative data path against the YAML's own directory
        spec = cls._absolutize_paths(spec, Path(path).parent)
        return cls.from_dict(spec)

    @classmethod
    def from_json(cls, path) -> "Experiment":
        with open(path) as f:
            spec = json.load(f)
        spec = cls._absolutize_paths(spec, Path(path).parent)
        return cls.from_dict(spec)

    @staticmethod
    def _absolutize_paths(spec: Dict[str, Any], base: Path) -> Dict[str, Any]:
        """Resolve relative data.path entries against the YAML's directory.

        This makes experiments portable: re-running the same YAML from
        a different cwd still finds its sibling CSV.
        """
        data = spec.get("data", {}) or {}
        p = data.get("path")
        if p and not os.path.isabs(p):
            data["path"] = str((base / p).resolve())
            spec = dict(spec)
            spec["data"] = data
        return spec

    @classmethod
    def from_dict(cls, spec: Dict[str, Any]) -> "Experiment":
        for required in ("data", "model", "roles"):
            if required not in spec:
                raise ValueError(f"experiment file missing required block "
                                  f"{required!r}")
        return cls(
            name=spec.get("name", "unnamed experiment"),
            description=spec.get("description", ""),
            data_spec=spec["data"],
            roles=spec["roles"],
            model_spec=spec["model"],
            output_spec=spec.get("output", {}),
            reproducibility=spec.get("reproducibility", {}),
        )

    # ---------------------------------------------------- run
    # -------------------------------------------- panel helpers
    def _build_panel(self, df, dmu_col, time_col, inputs, outputs,
                       intermediates):
        """Pivot a long-format DataFrame into one matrix per period.

        Returns (panel_X, panel_Y, panel_Z, dmus, periods) where the
        first three are lists indexed by period number.
        """
        periods = sorted(df[time_col].unique())
        dmus = sorted(df[dmu_col].unique()) if dmu_col in df.columns \
                else list(range(len(df) // max(1, len(periods))))
        panel_X, panel_Y, panel_Z = [], [], []
        for t in periods:
            sub = df[df[time_col] == t]
            if dmu_col in sub.columns:
                sub = sub.set_index(dmu_col).reindex(dmus)
            panel_X.append(sub[inputs].to_numpy(float))
            panel_Y.append(sub[outputs].to_numpy(float))
            if intermediates:
                panel_Z.append(sub[intermediates].to_numpy(float))
        return panel_X, panel_Y, panel_Z, dmus, periods

    def _run_panel_model(self, m_name, fn, panel_X, panel_Y, panel_Z,
                            dmus, periods, kw_all):
        """Call the appropriate panel model with the right signature."""
        dnames = [str(d) for d in dmus]
        pnames = [str(p) for p in periods]
        rts = kw_all.get("rts", "vrs")
        ori = kw_all.get("orientation", "input")
        if m_name == "malmquist":
            return fn(panel_X, panel_Y, dmu_names=dnames,
                       period_names=[f"{periods[t]}->{periods[t+1]}"
                                      for t in range(len(periods) - 1)])
        if m_name == "window_analysis":
            window = int(kw_all.get("window", min(3, len(periods))))
            model_inner = kw_all.get("model", "ccr")
            df_long = fn(panel_X, panel_Y,
                          window=window, model=model_inner,
                          orientation=ori,
                          dmu_names=dnames, period_names=pnames)
            from ._result import DEAResult
            mean_eff = (df_long.groupby("DMU")["efficiency"].mean()
                                 .reindex(dnames).to_numpy(float))
            res = DEAResult(efficiency=mean_eff,
                             model=f"window_analysis(w={window})",
                             orientation=ori, dmu_names=dnames,
                             input_names=list(self.roles["inputs"]),
                             output_names=list(self.roles["outputs"]))
            res.extra = {"window_long": df_long}
            return res
        if m_name == "dynamic_dea":
            if not panel_Z:
                raise ValueError("dynamic_dea requires roles.intermediates "
                                  "(carry-over column)")
            return fn(panel_X, panel_Y, panel_Z, orientation=ori,
                       dmu_names=dnames)
        if m_name == "dynamic_sbm":
            if not panel_Z:
                raise ValueError("dynamic_sbm requires roles.intermediates "
                                  "(carry-over column)")
            n = len(dmus); T = len(periods)
            # Use the first intermediate as the carry-over
            C = np.zeros((n, T - 1))
            for g in range(T - 1):
                C[:, g] = panel_Z[g][:, 0]
            d = fn(panel_X, panel_Y, C,
                    carry_type=kw_all.get("carry_type", "free"),
                    rts=rts,
                    dmu_names=dnames, period_names=pnames)
            from ._result import DEAResult
            res = DEAResult(efficiency=d["efficiency"],
                             model=f"dynamic_sbm(carry={d['carry_type']})",
                             orientation="non-oriented", dmu_names=dnames,
                             input_names=list(self.roles["inputs"]),
                             output_names=list(self.roles["outputs"]))
            res.extra = {k: v for k, v in d.items() if k != "efficiency"}
            return res
        if m_name == "hicks_moorsteen":
            df_long = fn(panel_X, panel_Y, rts=rts,
                          dmu_names=dnames, period_names=pnames)
            from ._result import DEAResult
            mean_eff = (df_long.groupby("DMU")["HM"].mean()
                                 .reindex(dnames).to_numpy(float))
            res = DEAResult(efficiency=mean_eff,
                             model="hicks_moorsteen (mean across periods)",
                             orientation="non-oriented", dmu_names=dnames,
                             input_names=list(self.roles["inputs"]),
                             output_names=list(self.roles["outputs"]))
            res.extra = {"hm_long": df_long}
            return res
        if m_name == "fare_primont":
            df_long = fn(panel_X, panel_Y, rts=rts,
                          dmu_names=dnames, period_names=pnames)
            from ._result import DEAResult
            mean_eff = (df_long.groupby("DMU")["TFP"].mean()
                                 .reindex(dnames).to_numpy(float))
            res = DEAResult(efficiency=mean_eff,
                             model="fare_primont (mean TFP)",
                             orientation="non-oriented", dmu_names=dnames,
                             input_names=list(self.roles["inputs"]),
                             output_names=list(self.roles["outputs"]))
            res.extra = {"fp_long": df_long}
            return res
        raise ValueError(f"_run_panel_model: unknown model {m_name!r}")

    def run(self) -> ExperimentResult:
        # Optional seed
        seed = self.reproducibility.get("seed")
        if seed is not None:
            np.random.seed(int(seed))

        # Load data
        df = _load_data(self.data_spec)
        self._df = df.copy()

        # Resolve roles
        dmu = self.roles.get("dmu")
        inputs = list(self.roles["inputs"])
        outputs = list(self.roles["outputs"])
        time_col = self.roles.get("time")
        intermediates = list(self.roles.get("intermediates", []) or [])
        conditions = list(self.roles.get("conditions", []) or [])
        group_col = self.roles.get("group")
        extra_cols = (intermediates + conditions
                      + ([time_col] if time_col else [])
                      + ([group_col] if group_col else []))
        for c in inputs + outputs + extra_cols:
            if c and c not in df.columns:
                raise ValueError(f"role column {c!r} not in data")

        X = df[inputs].to_numpy(float)
        Y = df[outputs].to_numpy(float)
        dmu_names = df[dmu].astype(str).tolist() if dmu in df.columns else None

        # Resolve model
        models = _model_registry()
        m_name = self.model_spec["name"]
        if m_name not in models:
            raise ValueError(f"unknown model {m_name!r}; known: "
                              f"{sorted(models)}")
        fn = models[m_name]

        kw_all = {k: v for k, v in self.model_spec.items() if k != "name"}
        # Filter out kwargs the function doesn't accept (e.g. 'orientation'
        # for additive/ddf/cross_efficiency/csw_*/rdm). This lets the GUI
        # save a uniform spec without breaking on models that ignore it.
        try:
            import inspect
            sig = inspect.signature(fn)
            accepted = set(sig.parameters.keys())
        except (TypeError, ValueError):
            accepted = set(fn.__code__.co_varnames[:fn.__code__.co_argcount])
        kw = {k: v for k, v in kw_all.items() if k in accepted}
        if seed is not None and "random_state" in accepted:
            kw.setdefault("random_state", int(seed))
        if dmu_names is not None and "dmu_names" in accepted:
            kw.setdefault("dmu_names", dmu_names)

        # ----- Dispatch by model class -----
        PANEL = {"malmquist", "window_analysis", "dynamic_dea",
                 "dynamic_sbm", "hicks_moorsteen", "fare_primont"}

        if m_name in PANEL:
            if not time_col:
                raise ValueError(f"model {m_name!r} requires roles.time "
                                  "(name of the period column)")
            panel_X, panel_Y, panel_Z, dmus, periods = self._build_panel(
                df, dmu, time_col, inputs, outputs, intermediates)
            raw = self._run_panel_model(m_name, fn, panel_X, panel_Y,
                                          panel_Z, dmus, periods, kw_all)
            # update dmu_names so the long-format index matches the panel
            dmu_names = [str(d) for d in dmus]

        elif m_name == "two_stage_relational":
            if not intermediates:
                raise ValueError("two_stage_relational requires "
                                  "roles.intermediates (intermediate columns)")
            Z = df[intermediates].to_numpy(float)
            # signature: two_stage_relational(X1, Z, Y2, ...)
            kw2 = {k: v for k, v in kw.items() if k != "orientation"}
            raw = fn(X, Z, Y, **kw2)

        elif m_name == "three_stage":
            if not intermediates:
                raise ValueError("three_stage requires roles.intermediates "
                                  "(environmental Z columns)")
            Z = df[intermediates].to_numpy(float)
            raw = fn(X, Y, Z, **kw)

        elif m_name == "fuzzy_alpha_cut":
            unc = float(kw_all.get("uncertainty_pct", 5.0)) / 100.0
            Xf = np.stack([X * (1 - unc), X, X * (1 + unc)], axis=-1)
            Yf = np.stack([Y * (1 - unc), Y, Y * (1 + unc)], axis=-1)
            kw_fuzzy = {k: v for k, v in kw.items() if k != "uncertainty_pct"}
            kw_fuzzy.setdefault("alpha", float(kw_all.get("alpha", 0.5)))
            raw = fn(Xf, Yf, **kw_fuzzy)

        elif m_name == "simar_wilson_bootstrap":
            kw.setdefault("B", int(kw_all.get("B", 200)))
            raw = fn(X, Y, **kw)

        # ---------- inverse DEA ----------
        elif m_name in ("inverse_input_change", "inverse_output_change",
                          "inverse_target_outputs"):
            o = int(kw_all.get("dmu_index", 0))
            if "dmu" in kw_all and dmu_names is not None:
                # Allow dmu name or index
                if isinstance(kw_all["dmu"], str) and kw_all["dmu"] in dmu_names:
                    o = dmu_names.index(kw_all["dmu"])
                else:
                    o = int(kw_all["dmu"])
            kw_inv = {k: v for k, v in kw.items()
                       if k not in ("dmu", "dmu_index", "orientation",
                                      "delta_outputs", "delta_inputs",
                                      "target_outputs")}
            if m_name == "inverse_input_change":
                if "delta_outputs" not in kw_all:
                    raise ValueError("inverse_input_change requires "
                                       "model.delta_outputs (a vector of length s)")
                raw = fn(X, Y, o, kw_all["delta_outputs"], **kw_inv)
            elif m_name == "inverse_output_change":
                if "delta_inputs" not in kw_all:
                    raise ValueError("inverse_output_change requires "
                                       "model.delta_inputs (a vector of length m)")
                raw = fn(X, Y, o, kw_all["delta_inputs"], **kw_inv)
            else:  # inverse_target_outputs
                if "target_outputs" not in kw_all:
                    raise ValueError("inverse_target_outputs requires "
                                       "model.target_outputs (a vector of length s)")
                raw = fn(X, Y, o, kw_all["target_outputs"], **kw_inv)

        # ---------- centralized resource allocation ----------
        elif m_name in ("centralized_input", "centralized_output"):
            kw_cra = {k: v for k, v in kw.items()
                       if k not in ("orientation",)}
            raw = fn(X, Y, **kw_cra)

        # ---------- goal programming ----------
        elif m_name == "goal_programming_dea":
            t_in = kw_all.get("target_inputs")
            t_out = kw_all.get("target_outputs")
            if t_in is None:
                t_in = X.mean(axis=0).tolist()
            if t_out is None:
                t_out = Y.mean(axis=0).tolist()
            kw_gp = {k: v for k, v in kw.items()
                      if k not in ("target_inputs", "target_outputs",
                                     "orientation")}
            raw = fn(X, Y, t_in, t_out, **kw_gp)
        elif m_name == "goal_programming_dea_panel":
            # Per-DMU targets: arrays of shape (n, m) and (n, s) - or
            # single vectors broadcast.
            t_in  = kw_all.get("target_inputs",  X.mean(axis=0).tolist())
            t_out = kw_all.get("target_outputs", Y.mean(axis=0).tolist())
            kw_gp = {k: v for k, v in kw.items()
                      if k not in ("target_inputs", "target_outputs",
                                     "orientation")}
            raw = fn(X, Y, t_in, t_out, **kw_gp)

        # ---------- imprecise DEA ----------
        elif m_name == "imprecise_dea":
            unc = float(kw_all.get("uncertainty_pct", 5)) / 100.0
            XL = X * (1 - unc); XU = X * (1 + unc)
            YL = Y * (1 - unc); YU = Y * (1 + unc)
            kw_id = {k: v for k, v in kw.items()
                      if k not in ("uncertainty_pct",)}
            raw = fn(XL, XU, YL, YU, **kw_id)

        # ---------- conditional efficiency ----------
        elif m_name in ("conditional_order_m", "conditional_order_alpha"):
            if not conditions:
                raise ValueError(
                    f"{m_name} requires roles.conditions (one or more "
                    f"environment-variable column names)")
            Z = df[conditions].to_numpy(float)
            kw_cond = {k: v for k, v in kw.items()
                        if k not in ("orientation",)}
            kw_cond.setdefault("orientation",
                                  kw_all.get("orientation", "input"))
            raw = fn(X, Y, Z, **kw_cond)

        # ---------- DEA hypothesis tests ----------
        elif m_name in ("banker_rts_test", "simar_wilson_rts_test"):
            raw = fn(X, Y, **kw)
        elif m_name in ("banker_group_test", "ks_efficiency_test",
                          "mannwhitney_efficiency_test"):
            if not group_col:
                raise ValueError(
                    f"{m_name} requires roles.group (a column with the "
                    f"group label of each DMU)")
            groups = df[group_col].astype(str).to_numpy()
            kw_g = {k: v for k, v in kw.items()
                     if k not in ("orientation",)}
            raw = fn(X, Y, groups, **kw_g)
        elif m_name == "li_density_test":
            # Compare BCC efficiency between two groups.
            if not group_col:
                raise ValueError(
                    "li_density_test requires roles.group (a column with "
                    "the binary group label of each DMU)")
            from .models.radial import bcc as _bcc
            groups = df[group_col].astype(str).to_numpy()
            eff = _bcc(X, Y, orientation="input").efficiency
            gset = sorted(set(groups.tolist()))
            if len(gset) != 2:
                raise ValueError(
                    f"li_density_test requires exactly 2 groups; got "
                    f"{len(gset)}: {gset}")
            e1 = eff[groups == gset[0]]
            e2 = eff[groups == gset[1]]
            raw = fn(e1, e2, **kw)

        else:
            # Standard X, Y model
            raw = fn(X, Y, **kw)

        # Extract efficiency Series if available
        eff_series = None
        if hasattr(raw, "efficiency"):
            eff_series = pd.Series(raw.efficiency,
                                     index=dmu_names if dmu_names else None,
                                     name="efficiency")
        elif isinstance(raw, dict) and "efficiency" in raw:
            eff_series = pd.Series(raw["efficiency"],
                                     index=dmu_names if dmu_names else None,
                                     name="efficiency")

        summary = {
            "n_dmus": int(X.shape[0]),
            "n_inputs": int(X.shape[1]),
            "n_outputs": int(Y.shape[1]),
            "model": m_name,
        }
        if eff_series is not None:
            summary.update({
                "mean_efficiency": float(eff_series.mean()),
                "min_efficiency":  float(eff_series.min()),
                "max_efficiency":  float(eff_series.max()),
                "n_efficient":     int((eff_series > 0.999).sum()),
            })

        data_hash = _hash_dataframe(df[inputs + outputs])
        config_hash = _hash_dict({
            "data":  self.data_spec,
            "roles": self.roles,
            "model": self.model_spec,
            "seed":  seed,
        })

        result = ExperimentResult(
            name=self.name,
            raw=raw,
            efficiency=eff_series,
            summary=summary,
            data_hash=data_hash,
            config_hash=config_hash,
            pydeax_version=_PYDEAX_VERSION,
        )
        self._result = result
        return result

    # ---------------------------------------------------- save
    def save(self, path: Optional[str] = None) -> str:
        """Save results to disk according to the ``output:`` block.

        When ``path`` is given explicitly its extension wins over the
        ``output.format`` spec; this lets callers override format on the
        fly without rewriting the YAML.
        """
        if self._result is None:
            raise RuntimeError("call .run() before .save()")
        out_path = path or self.output_spec.get("path",
                                                  f"{self.name}_results.csv")
        ext_format = os.path.splitext(out_path)[1].lstrip(".").lower()
        if path is not None and ext_format:
            out_format = ext_format
        else:
            out_format = self.output_spec.get("format",
                                                ext_format or "csv").lower()
        df = self._result.to_dataframe()
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        if out_format == "csv":
            df.to_csv(out_path)
        elif out_format in ("xlsx", "xlsm"):
            df.to_excel(out_path)
        elif out_format == "json":
            df.to_json(out_path, orient="index")
        elif out_format == "html":
            df.to_html(out_path)
        else:
            raise ValueError(f"unknown output format {out_format!r}")
        return out_path

    # ---------------------------------------------------- repro check
    def verify_against(self, expected_csv: str, *,
                         atol: float = 1e-6) -> Dict[str, Any]:
        """Compare the run's efficiencies against an expected CSV.

        ``expected_csv`` should have a column named ``efficiency`` with the
        same row order as the data. Returns ``{passed, max_abs_diff,
        per_dmu_diff}``.
        """
        if self._result is None or self._result.efficiency is None:
            raise RuntimeError("run produced no efficiency vector")
        exp = pd.read_csv(expected_csv)
        if "efficiency" not in exp.columns:
            raise ValueError("expected CSV must contain an 'efficiency' column")
        a = self._result.efficiency.to_numpy(float)
        b = exp["efficiency"].to_numpy(float)
        if len(a) != len(b):
            raise ValueError(f"length mismatch: got {len(a)}, expected {len(b)}")
        diff = np.abs(a - b)
        return {
            "passed":         bool(np.all(diff <= atol)),
            "max_abs_diff":   float(diff.max()),
            "mean_abs_diff":  float(diff.mean()),
            "n":              int(len(a)),
            "tolerance":      atol,
        }


__all__ = ["Experiment", "ExperimentResult"]
