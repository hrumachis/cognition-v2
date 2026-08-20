"""Host-only linear decoder: P(mode | H) on uncued ambiguous steps.

Scientific instrumentation. Nothing is written back into Cognition.
Does not consume the organism RNG.

Ambiguous = current symbol 0 or 2 and cue off (input alone cannot tell
A from B). Split is leave-one-stretch-out so adjacent rows of the same
mode stretch never appear in both train and test. Ridge is
class-balanced so an uninformative decoder sits near 50%, not 0%.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from environments.cued_mode import MEMORY_LAGS
from organism import Organism

RIDGE_LAMBDA = 1.0
FEATURE_STD_FLOOR = 1.0e-6
INPUT_SOURCE = "input"


def snapshot_mode_state(organism: Organism, env: Any, step: int) -> Optional[Dict[str, Any]]:
    """CPU clones of every module H plus env labels. Read-only."""
    probe = getattr(env, "probe_label", None)
    if getattr(env, "name", "") != "cued_mode" or not callable(probe):
        return None
    label = dict(probe())
    states: Dict[str, torch.Tensor] = {}
    for module in organism.kernel.registry:
        H = getattr(module, "H", None)
        if H is None:
            continue
        states[str(module.name)] = H.detach().cpu().flatten().clone()
    return {"step": int(step), "H": states, **label}


def mode_decode_report(
    rows: Sequence[Dict[str, Any]],
    *,
    ridge_lambda: float = RIDGE_LAMBDA,
    lags: Sequence[int] = MEMORY_LAGS,
) -> Dict[str, Any]:
    """Leave-one-stretch-out ridge decoder per module, plus input control."""
    amb = [r for r in rows if r.get("ambiguous")]
    empty = _empty(ridge_lambda, lags)
    if not amb:
        return empty
    sources = [INPUT_SOURCE] + _module_names(amb)
    modules: Dict[str, Dict[str, Any]] = {}
    for source in sources:
        modules[source] = _decode_source(amb, source, ridge_lambda=ridge_lambda, lags=lags)
    best_name = None
    best_acc = None
    for name, rec in modules.items():
        if name == INPUT_SOURCE:
            continue
        acc = rec.get("balanced_acc")
        if acc is None:
            continue
        if best_acc is None or float(acc) > float(best_acc):
            best_acc = float(acc)
            best_name = name
    n_stretches = len({int(r["stretch_id"]) for r in amb})
    out = {
        "n": float(len(amb)),
        "n_stretches": float(n_stretches),
        "split": "leave_one_stretch_out",
        "ridge_lambda": float(ridge_lambda),
        "class_balanced": True,
        "modules": modules,
        "best_module": best_name,
        "best_acc": best_acc,
    }
    return out


def mode_decode_metrics(report: Optional[Dict[str, Any]]) -> Dict[str, float]:
    """Flat inspect-run keys. Nested table stays on report['mode_decode']."""
    if not report:
        return {}
    out: Dict[str, float] = {
        "mode_decode_n": float(report.get("n") or 0.0),
        "mode_decode_n_stretches": float(report.get("n_stretches") or 0.0),
    }
    mods = dict(report.get("modules") or {})
    for name in (INPUT_SOURCE, "Output"):
        rec = mods.get(name) or {}
        acc = rec.get("balanced_acc")
        if acc is not None:
            out[f"mode_decode_{name}_acc"] = float(acc)
        for lag, bucket in (rec.get("lags") or {}).items():
            bacc = bucket.get("balanced_acc")
            if bacc is not None:
                out[f"mode_decode_{name}_acc_lag{lag}"] = float(bacc)
    if report.get("best_acc") is not None:
        out["mode_decode_best_acc"] = float(report["best_acc"])
    return out


def _empty(ridge_lambda: float, lags: Sequence[int]) -> Dict[str, Any]:
    del lags
    return {
        "n": 0.0,
        "n_stretches": 0.0,
        "split": "leave_one_stretch_out",
        "ridge_lambda": float(ridge_lambda),
        "class_balanced": True,
        "modules": {},
        "best_module": None,
        "best_acc": None,
    }


def _module_names(rows: Sequence[Dict[str, Any]]) -> List[str]:
    names: List[str] = []
    seen = set()
    for row in rows:
        for name in (row.get("H") or {}):
            if name not in seen:
                seen.add(name)
                names.append(str(name))
    return names


def _decode_source(
    rows: Sequence[Dict[str, Any]],
    source: str,
    *,
    ridge_lambda: float,
    lags: Sequence[int],
) -> Dict[str, Any]:
    usable = [r for r in rows if _feature_vec(r, source) is not None]
    y_all: List[float] = []
    y_hat: List[float] = []
    since: List[int] = []
    n_folds = 0
    for train, test in _loso_folds(usable):
        y_tr = _label_vec(train)
        if int((y_tr > 0).sum()) == 0 or int((y_tr < 0).sum()) == 0:
            continue
        X_tr = _feature_mat(train, source)
        X_te = _feature_mat(test, source)
        fit = _fit_ridge(X_tr, y_tr, ridge_lambda)
        if fit is None:
            continue
        pred = _predict_ridge(X_te, fit)
        n_folds += 1
        y_all.extend(float(v) for v in _label_vec(test).tolist())
        y_hat.extend(float(v) for v in pred.tolist())
        since.extend(int(r["since_cue"]) for r in test)
    rec = _summarize(y_all, y_hat, n_folds=n_folds)
    rec["lags"] = {}
    for lag in lags:
        mask = [i for i, s in enumerate(since) if int(s) == int(lag)]
        rec["lags"][str(int(lag))] = _summarize(
            [y_all[i] for i in mask],
            [y_hat[i] for i in mask],
            n_folds=n_folds,
        )
    return rec


def _loso_folds(
    rows: Sequence[Dict[str, Any]],
) -> List[Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]]:
    ids = sorted({int(r["stretch_id"]) for r in rows})
    folds: List[Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]] = []
    if len(ids) < 2:
        return folds
    for held in ids:
        train = [r for r in rows if int(r["stretch_id"]) != held]
        test = [r for r in rows if int(r["stretch_id"]) == held]
        if train and test:
            folds.append((train, test))
    return folds


def _feature_vec(row: Dict[str, Any], source: str) -> Optional[torch.Tensor]:
    if source == INPUT_SOURCE:
        raw = row.get("input")
    else:
        raw = (row.get("H") or {}).get(source)
    if raw is None:
        return None
    return torch.as_tensor(raw).detach().flatten().to(dtype=torch.float64)


def _feature_mat(rows: Sequence[Dict[str, Any]], source: str) -> torch.Tensor:
    vecs = [_feature_vec(r, source) for r in rows]
    present = [v for v in vecs if v is not None]
    if not present:
        return torch.zeros(0, 0, dtype=torch.float64)
    width = max(int(v.numel()) for v in present)
    out = torch.zeros(len(present), width, dtype=torch.float64)
    for i, vec in enumerate(present):
        n = min(width, int(vec.numel()))
        out[i, :n] = vec[:n]
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _label_vec(rows: Sequence[Dict[str, Any]]) -> torch.Tensor:
    return torch.tensor(
        [1.0 if str(r.get("mode")) == "A" else -1.0 for r in rows],
        dtype=torch.float64,
    )


def _fit_ridge(
    X: torch.Tensor, y: torch.Tensor, ridge_lambda: float
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    if X.ndim != 2 or int(X.shape[0]) != int(y.numel()) or int(X.shape[0]) < 2:
        return None
    mean = X.mean(dim=0)
    std = X.std(dim=0, unbiased=False).clamp(min=FEATURE_STD_FLOOR)
    Z = (X - mean) / std
    ones = torch.ones(Z.shape[0], 1, dtype=Z.dtype)
    A = torch.cat([Z, ones], dim=1)
    w = _class_weights(y)
    ata = (A * w.unsqueeze(1)).T @ A
    rhs = A.T @ (w * y)
    d = int(ata.shape[0])
    reg = torch.eye(d, dtype=ata.dtype) * float(ridge_lambda)
    reg[-1, -1] = 0.0
    try:
        coef = torch.linalg.solve(ata + reg, rhs)
    except RuntimeError:
        coef = torch.linalg.lstsq(ata + reg, rhs).solution.flatten()
    if not torch.isfinite(coef).all():
        return None
    return coef, mean, std


def _class_weights(y: torch.Tensor) -> torch.Tensor:
    w = torch.zeros_like(y, dtype=torch.float64)
    n_pos = int((y > 0).sum())
    n_neg = int((y < 0).sum())
    if n_pos:
        w[y > 0] = 0.5 / float(n_pos)
    if n_neg:
        w[y < 0] = 0.5 / float(n_neg)
    return w


def _predict_ridge(
    X: torch.Tensor, fit: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
) -> torch.Tensor:
    coef, mean, std = fit
    Z = (X - mean) / std
    ones = torch.ones(Z.shape[0], 1, dtype=Z.dtype)
    A = torch.cat([Z, ones], dim=1)
    scores = A @ coef
    return torch.where(scores >= 0.0, torch.ones_like(scores), -torch.ones_like(scores))


def _summarize(
    y_true: Sequence[float], y_pred: Sequence[float], *, n_folds: int
) -> Dict[str, Any]:
    n = len(y_true)
    out: Dict[str, Any] = {
        "n": float(n),
        "n_folds": float(n_folds),
        "acc": None,
        "balanced_acc": None,
        "majority_baseline": None,
    }
    if n == 0:
        return out
    yt = torch.tensor(list(y_true), dtype=torch.float64)
    yp = torch.tensor(list(y_pred), dtype=torch.float64)
    out["acc"] = float((yt == yp).to(torch.float64).mean().item())
    recalls: List[float] = []
    for cls in (1.0, -1.0):
        mask = yt == cls
        if bool(mask.any()):
            recalls.append(float((yp[mask] == cls).to(torch.float64).mean().item()))
    out["balanced_acc"] = float(sum(recalls) / len(recalls)) if recalls else None
    p_pos = float((yt > 0).to(torch.float64).mean().item())
    out["majority_baseline"] = float(max(p_pos, 1.0 - p_pos))
    return out
