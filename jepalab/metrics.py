"""Measurements: what can be read out of a representation, and how degenerate it is.

All float64 linear algebra runs on the CPU, because the Apple GPU backend has no float64.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import nn

Tensor = torch.Tensor


def _cpu64(x: Tensor) -> Tensor:
    x = x.detach().cpu().double()  # move first, then widen: float64 cannot exist on MPS
    return x.unsqueeze(1) if x.dim() == 1 else x


def centred(x: Tensor) -> Tensor:
    """x [E, T, ...] minus each episode's mean over time: what changes within an episode."""
    return x - x.mean(dim=1, keepdim=True)


def pooled_r2(pred: Tensor, target: Tensor) -> float:
    """1 - SSE / SST over all target columns together. NaN when the target does not vary."""
    pred, target = _cpu64(pred), _cpu64(target)
    total = float((target - target.mean(0)).square().sum())
    if total < 1e-12:
        return float("nan")
    return 1.0 - float((pred - target).square().sum()) / total


def _ridge(gram: Tensor, moment: Tensor, lam: float, rows: int) -> Tensor:
    """Ridge weights from the normal equations: gram = X'X, moment = X'Y of `rows` samples."""
    a = gram.clone()
    a.diagonal().add_(lam * rows)
    return torch.linalg.solve(a, moment)


class RidgeProbe:
    """Closed-form linear read-outs of several named targets from one feature matrix.

    The ridge strength is picked per target on the last fifth of the training rows. Rows are
    ordered episode by episode, so that held-out part consists of whole episodes whenever the
    number of episodes is a multiple of five, as it is with the default settings. The grid is
    wide because the probes differ a lot: 64 features and thousands of rows need next to no
    shrinkage, a few hundred rows with as many features (the background probe, the raw levels
    of the hierarchy) need a lot.
    """

    def __init__(self, lams: tuple[float, ...] = (1e-4, 1e-2, 1e-1, 1.0, 10.0, 100.0)):
        self.lams = lams

    def _scale(self, x: Tensor) -> Tensor:
        return (_cpu64(x) - self.mu) / self.sd

    def fit(self, x: Tensor, targets: dict[str, Tensor]) -> RidgeProbe:
        x = _cpu64(x)
        self.mu = x.mean(0)
        sd = x.std(0)
        # Dimensions that barely vary are treated as dead rather than blown up to unit scale.
        self.sd = sd.clamp_min(1e-4 * float(sd.max()) + 1e-12)
        xs = (x - self.mu) / self.sd
        names = list(targets)
        ys = [_cpu64(targets[name]) for name in names]
        self.y_mu = {name: y.mean(0) for name, y in zip(names, ys)}
        y_all = torch.cat([y - y.mean(0) for y in ys], dim=1)
        cols, start = {}, 0
        for name, y in zip(names, ys):
            cols[name] = slice(start, start + y.shape[1])
            start += y.shape[1]

        n_val = max(1, xs.shape[0] // 5)
        x_fit, y_fit, x_val, y_val = xs[:-n_val], y_all[:-n_val], xs[-n_val:], y_all[-n_val:]
        gram, moment = x_fit.T @ x_fit, x_fit.T @ y_fit
        val_err: dict[str, list[float]] = {name: [] for name in names}
        for lam in self.lams:
            resid = (x_val @ _ridge(gram, moment, lam, x_fit.shape[0]) - y_val).square().sum(0)
            for name in names:
                val_err[name].append(float(resid[cols[name]].sum()))
        best = {name: min(range(len(self.lams)), key=val_err[name].__getitem__) for name in names}
        # The final weights use all rows, with the strength chosen above.
        gram, moment = gram + x_val.T @ x_val, moment + x_val.T @ y_val
        full = {i: _ridge(gram, moment, self.lams[i], xs.shape[0]) for i in sorted(set(best.values()))}
        self.lam = {name: self.lams[best[name]] for name in names}
        self.w = {name: full[best[name]][:, cols[name]] for name in names}
        return self

    def predict(self, x: Tensor, name: str) -> Tensor:
        return self._scale(x) @ self.w[name] + self.y_mu[name]

    def reader(self, name: str, device: torch.device) -> Callable[[Tensor], Tensor]:
        """The read-out of one target as a float32 function on `device`, for loops that cannot
        afford a trip to the CPU for every batch (planning)."""
        mu, sd = self.mu.float().to(device), self.sd.float().to(device)
        w, y_mu = self.w[name].float().to(device), self.y_mu[name].float().to(device)
        return lambda x: ((x - mu) / sd) @ w + y_mu

    def r2(self, x: Tensor, targets: dict[str, Tensor]) -> dict[str, float]:
        xs = self._scale(x)
        return {name: pooled_r2(xs @ self.w[name] + self.y_mu[name], y) for name, y in targets.items()}


def mlp_probe_r2(x_tr: Tensor, y_tr: Tensor, x_te: Tensor, y_te: Tensor, device: torch.device,
                 steps: int = 1500, hidden: int = 256, batch: int = 1024) -> float:
    """R^2 of a small MLP read-out: shows information that is present but not linearly."""
    x_tr, y_tr, x_te, y_te = (
        (v.detach().unsqueeze(1) if v.dim() == 1 else v.detach()).float().to(device) for v in (x_tr, y_tr, x_te, y_te)
    )
    mu, sd = x_tr.mean(0), x_tr.std(0)
    sd = sd.clamp_min(1e-4 * float(sd.max()) + 1e-12)
    y_mu, y_sd = y_tr.mean(0), y_tr.std(0).clamp_min(1e-8)
    xs, ys = (x_tr - mu) / sd, (y_tr - y_mu) / y_sd
    with torch.enable_grad():
        net = nn.Sequential(
            nn.Linear(xs.shape[1], hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, ys.shape[1]),
        ).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        for _ in range(steps):
            idx = torch.randint(0, xs.shape[0], (min(batch, xs.shape[0]),), device=device)
            loss = F.mse_loss(net(xs[idx]), ys[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    with torch.no_grad():
        pred = net((x_te - mu) / sd) * y_sd + y_mu
    return pooled_r2(pred, y_te)


@torch.no_grad()
def rank_stats(z: Tensor) -> dict[str, float]:
    """How many dimensions a set of embeddings z [N, D] really uses.

    total_std  root mean variance per dimension; ~0 means complete collapse
    rankme     exp of the entropy of the normalised singular values (Garrido et al. 2023),
               here on centred embeddings so that a constant offset does not count as a dimension
    part_ratio participation ratio of the covariance spectrum
    Both rank numbers ignore scale: for embeddings that have all but collapsed they describe
    what little variation is left, so read them next to total_std. They are reported as 0 when
    nothing varies at all, and as NaN if the eigensolver fails.
    """
    z = _cpu64(z)
    z = z - z.mean(0, keepdim=True)
    total_std = float(z.square().mean().sqrt())
    if not total_std > 1e-9:
        return {"total_std": total_std, "rankme": 0.0, "part_ratio": 0.0}
    # Squared singular values, as the eigenvalues of the smaller Gram matrix: the symmetric
    # eigensolver copes with degenerate matrices on which an SVD can fail to converge.
    z = z / total_std
    gram = z.T @ z if z.shape[1] <= z.shape[0] else z @ z.T
    try:
        ev = torch.linalg.eigvalsh(gram).clamp_min(0.0)
    except RuntimeError:  # torch.linalg.LinAlgError
        return {"total_std": total_std, "rankme": float("nan"), "part_ratio": float("nan")}
    s = ev.sqrt()
    p = s / s.sum() + 1e-12
    return {
        "total_std": total_std,
        "rankme": float(torch.exp(-(p * p.log()).sum())),
        "part_ratio": float(ev.sum().square() / ev.square().sum()),
    }


@torch.no_grad()
def static_fraction(z: Tensor) -> float:
    """Share of the variance of z [E, T, D] that lies between episodes, i.e. that is carried by
    features which stay constant within an episode. Near 1: the representation mostly holds
    static content."""
    z = z.detach().cpu().double()
    total = float(z.flatten(0, 1).var(0).sum())
    if total < 1e-12:
        return float("nan")
    return float(z.mean(1).var(0).sum()) / total


@torch.no_grad()
def sensitivity(z: Tensor, z_swapped: Tensor) -> float:
    """Share of the variance of the embeddings z [..., D] that is owed to one ingredient of the
    input. z_swapped holds the embeddings of the same inputs after that ingredient alone was
    replaced by an independent draw (DotWorld.swapped).

    This is Jansen's estimator of the total-effect sensitivity index, summed over dimensions:
    mean squared distance between the two embeddings / (2 x total variance). 0: the embeddings
    ignore the ingredient; 1: they hold nothing else. For a code that is a sum of one part per
    ingredient the indices add up to 1; interactions between ingredients push the sum above 1.
    Unlike a probe, it needs no read-out to be fitted. NaN when the embeddings do not vary.
    """
    z = z.detach().cpu().double().flatten(0, -2)
    z_swapped = z_swapped.detach().cpu().double().flatten(0, -2)
    total = float(z.var(0).sum())
    if total < 1e-12:
        return float("nan")
    return float((z - z_swapped).square().sum(-1).mean()) / (2.0 * total)


def settled_step(track: list[dict], tolerance: float = 0.1) -> int | None:
    """When the content of the code was decided: the first tracked step of the run proper from
    which the share of every ingredient (`sens`) stays within `tolerance` of its final value.
    None if a share is undefined at the end (a code that does not vary)."""
    rows = [row for row in track if row["step"] >= 0]
    if not rows or not all(math.isfinite(value) for value in rows[-1]["sens"].values()):
        return None
    final, settled = rows[-1]["sens"], rows[-1]["step"]
    for row in reversed(rows):
        # Written so that a share that is not a number counts as not settled.
        if not all(abs(row["sens"][name] - value) <= tolerance for name, value in final.items()):
            break
        settled = row["step"]
    return settled


@torch.no_grad()
def linear_cka(x: Tensor, y: Tensor) -> float:
    """Linear centred kernel alignment between two representations of the same N samples."""
    x, y = _cpu64(x), _cpu64(y)
    x, y = x - x.mean(0), y - y.mean(0)
    norm = float((x.T @ x).square().sum().sqrt() * (y.T @ y).square().sum().sqrt())
    if norm < 1e-12:
        return float("nan")
    return float((x.T @ y).square().sum()) / norm
