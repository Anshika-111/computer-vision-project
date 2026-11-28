"""Tuned parameters for personalized daltonization: format, loading, interpolation. Author: Anshika.

Personalized daltonization uses the same linear form as the fixed method,

    out = (I + E @ (I - S)) @ px

with two differences:

1. S is simulated at the viewer's own severity, not at 1.0.
2. E is parameterized per CVD type and severity by a strength ``alpha`` and two
   redistribution weights ``w = (w1, w2)``:

       protan / deutan:  E = alpha * [[0, 0, 0], [w1, 1, 0], [w2, 0, 1]]
       tritan:           E = alpha * [[1, 0, w1], [0, 1, w2], [0, 0, 0]]

   alpha = 1, w = (0.7, 0.7) at severity 1.0 is exactly the fixed Fidaner method.

``scripts/tune_personalized.py`` fits (alpha, w1, w2) for every CVD type at severities
0.1-1.0 on the tune split and writes ``params/personalized.json``. Between grid steps the
parameters are linearly interpolated; below the first step they fade linearly to
alpha = 0 (identity) at severity 0.

File format (internal to chromafix.recolor; CLAUDE.md Section 7)::

    {
      "version": 1,
      "split": "tune",
      "image_ids": ["charts_0005", ...],
      "objective": {"pair_cap_de00": 20.0, "naturalness_weight": 0.1, "max_side": 256},
      "params": {
        "protan": [{"severity": 0.1, "alpha": 1.2, "w": [0.6, 0.8], "score": 12.3}, ...],
        "deutan": [...],
        "tritan": [...]
      }
    }
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from chromafix.constants import CVD_TYPES

PARAMS_VERSION = 1
DEFAULT_PARAMS_PATH = Path(__file__).parent / "params" / "personalized.json"

# Starting point and search box for tuning. FIXED_PARAMS reproduces the fixed method.
FIXED_ALPHA = 1.0
FIXED_WEIGHTS = (0.7, 0.7)
ALPHA_BOUNDS = (0.0, 3.0)
WEIGHT_BOUNDS = (-1.0, 1.5)


@dataclass(frozen=True)
class ShiftParams:
    """Error-shift parameters for one CVD type at one severity.

    Attributes:
        alpha: Overall strength of the correction. 0 gives the identity.
        w: Redistribution weights (w1, w2); see the module docstring for where they go.
    """

    alpha: float
    w: tuple[float, float]


def shift_matrix(cvd_type: str, params: ShiftParams) -> np.ndarray:
    """Build the error-shift matrix E from parameters.

    Args:
        cvd_type: "protan", "deutan", or "tritan".
        params: Strength and redistribution weights.

    Returns:
        (3, 3) float64 matrix, row-major, acting on linear RGB error vectors.
    """
    if cvd_type not in CVD_TYPES:
        raise ValueError(f"cvd_type must be one of {CVD_TYPES}, got {cvd_type!r}")
    w1, w2 = params.w
    if cvd_type == "tritan":
        e = [[1.0, 0.0, w1], [0.0, 1.0, w2], [0.0, 0.0, 0.0]]
    else:
        e = [[0.0, 0.0, 0.0], [w1, 1.0, 0.0], [w2, 0.0, 1.0]]
    return params.alpha * np.array(e, dtype=np.float64)


@dataclass(frozen=True)
class ParamTable:
    """Tuned parameters per CVD type, sorted by severity.

    Attributes:
        severities: Per type, increasing severities in (0, 1].
        params: Per type, one ShiftParams per severity.
        image_ids: Images the parameters were tuned on (all from the tune split).
    """

    severities: dict[str, np.ndarray]
    params: dict[str, list[ShiftParams]]
    image_ids: tuple[str, ...] = ()

    def at(self, cvd_type: str, severity: float) -> ShiftParams:
        """Parameters for any severity, linearly interpolated between tuned steps.

        Args:
            cvd_type: "protan", "deutan", or "tritan".
            severity: 0.0-1.0. Below the first tuned step, alpha fades to 0 at severity 0.
                Above the last step, the last step's parameters are used.

        Returns:
            Interpolated ShiftParams.
        """
        if cvd_type not in self.params:
            raise ValueError(f"No tuned parameters for {cvd_type!r}")
        if not 0.0 <= severity <= 1.0:
            raise ValueError(f"severity must be in [0, 1], got {severity}")
        sev = self.severities[cvd_type]
        ps = self.params[cvd_type]
        alphas = np.array([p.alpha for p in ps])
        w1 = np.array([p.w[0] for p in ps])
        w2 = np.array([p.w[1] for p in ps])
        if severity < sev[0]:
            # Fade the strength to 0 at severity 0; keep the first step's weights.
            t = severity / sev[0]
            return ShiftParams(float(t * alphas[0]), (float(w1[0]), float(w2[0])))
        return ShiftParams(
            float(np.interp(severity, sev, alphas)),
            (float(np.interp(severity, sev, w1)), float(np.interp(severity, sev, w2))),
        )


def parse_params(raw: dict) -> ParamTable:
    """Validate decoded personalized.json content.

    Args:
        raw: Decoded JSON (see the module docstring).

    Returns:
        ParamTable with every CVD type.

    Raises:
        ValueError: Wrong version or split, a missing type, or bad values.
    """
    if raw.get("version") != PARAMS_VERSION:
        raise ValueError(f"personalized.json version must be {PARAMS_VERSION}")
    if raw.get("split") != "tune":
        raise ValueError("personalized.json must be tuned on the tune split")
    severities: dict[str, np.ndarray] = {}
    params: dict[str, list[ShiftParams]] = {}
    for cvd_type in CVD_TYPES:
        steps = raw.get("params", {}).get(cvd_type)
        if not steps:
            raise ValueError(f"personalized.json has no parameters for {cvd_type}")
        steps = sorted(steps, key=lambda s: s["severity"])
        sev = np.array([float(s["severity"]) for s in steps])
        if sev[0] <= 0.0 or sev[-1] > 1.0 or np.any(np.diff(sev) <= 0):
            raise ValueError(f"{cvd_type}: severities must be increasing and in (0, 1]")
        ps = []
        for s in steps:
            w = tuple(float(v) for v in s["w"])
            p = ShiftParams(float(s["alpha"]), w)  # type: ignore[arg-type]
            if len(w) != 2 or not np.all(np.isfinite([p.alpha, *w])) or p.alpha < 0:
                raise ValueError(f"{cvd_type} at {s['severity']}: bad parameters {s}")
            ps.append(p)
        severities[cvd_type] = sev
        params[cvd_type] = ps
    return ParamTable(severities, params, tuple(raw.get("image_ids", ())))


def load_params(path: str | Path = DEFAULT_PARAMS_PATH) -> ParamTable:
    """Read and validate a personalized.json file.

    Args:
        path: File to read.

    Returns:
        ParamTable.

    Raises:
        FileNotFoundError: The file does not exist (tuning has not been run).
        ValueError: The file is malformed.
    """
    with Path(path).open(encoding="utf-8") as f:
        return parse_params(json.load(f))


def params_to_json(table: dict[str, list[dict]], image_ids: list[str], objective: dict) -> dict:
    """Assemble the personalized.json object written by the tuning script.

    Args:
        table: Per type, a list of {"severity", "alpha", "w", "score"} dicts.
        image_ids: Tune-split images used.
        objective: Objective settings to record.

    Returns:
        JSON-ready dict; ``parse_params`` accepts it.
    """
    out = {
        "version": PARAMS_VERSION,
        "split": "tune",
        "image_ids": list(image_ids),
        "objective": objective,
        "params": table,
    }
    parse_params(out)  # never write a file we can't read back
    return out
