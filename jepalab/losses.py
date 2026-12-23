"""Loss terms: anti-collapse regularisers and the auxiliary objectives."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

Tensor = torch.Tensor


class SIGReg(nn.Module):
    """Sketched isotropic Gaussian regulariser (LeJEPA, Balestriero & LeCun 2025).

    The samples are projected onto random unit directions. Along each direction the empirical
    characteristic function is compared with that of N(0, 1) by the Epps-Pulley statistic, i.e.
    a Gaussian-weighted integral of the squared difference, here by the trapezoid rule on
    [0, t_max] (the integrand is even, hence the doubled weights). Written from the paper's
    definition; the constants follow the authors' minimal example.
    """

    def __init__(self, num_slices: int = 256, knots: int = 17, t_max: float = 3.0):
        super().__init__()
        t = torch.linspace(0.0, t_max, knots, dtype=torch.float32)
        dt = t_max / (knots - 1)
        weights = torch.full((knots,), 2.0 * dt, dtype=torch.float32)
        weights[0] = dt
        weights[-1] = dt
        window = torch.exp(-0.5 * t.square())  # both the weight function and the CF of N(0, 1)
        self.num_slices = num_slices
        self.register_buffer("t", t, persistent=False)
        self.register_buffer("target_cf", window, persistent=False)
        self.register_buffer("weights", weights * window, persistent=False)

    def forward(self, x: Tensor, count: int | None = None) -> Tensor:
        """x: [..., N, D]. The test runs over the N axis; leading axes are averaged.

        The integrated squared difference is multiplied by `count`. The default, N, makes it the
        Epps-Pulley test statistic. Under that scaling one and the same departure from the
        Gaussian costs more the larger the sample set, so a caller that compares sample sets of
        different sizes passes one common count instead.
        """
        n, d = x.shape[-2], x.shape[-1]
        directions = torch.randn(d, self.num_slices, device=x.device, dtype=x.dtype)
        directions = directions / directions.norm(dim=0, keepdim=True)
        angles = (x @ directions).unsqueeze(-1) * self.t  # [..., N, slices, knots]
        err = (angles.cos().mean(dim=-3) - self.target_cf).square() + angles.sin().mean(dim=-3).square()
        return (err @ self.weights).mean() * (n if count is None else count)


def vicreg_terms(x: Tensor, gamma: float = 1.0, eps: float = 1e-4) -> tuple[Tensor, Tensor]:
    """x: [..., N, D] -> (variance hinge, off-diagonal covariance penalty) of VICReg, computed
    over the N axis and averaged over the leading axes."""
    n, d = x.shape[-2], x.shape[-1]
    x = x - x.mean(dim=-2, keepdim=True)
    std = (x.var(dim=-2) + eps).sqrt()
    var_loss = F.relu(gamma - std).mean()
    cov = x.transpose(-1, -2) @ x / (n - 1)
    off_diag = cov - torch.diag_embed(torch.diagonal(cov, dim1=-2, dim2=-1))
    cov_loss = off_diag.square().sum(dim=(-1, -2)).mean() / d
    return var_loss, cov_loss


def visreg_loss(x: Tensor, num_slices: int = 256, eps: float = 1e-4) -> Tensor:
    """x: [..., N, D] -> the VISReg term (Wu, Balestriero & Levine 2026, algorithm 1), computed over
    the N axis and averaged over the leading axes: scale + shape + centre, each at weight 1.

      scale   mean over dimensions of (1 - std)^2
      shape   sliced Wasserstein distance to a Gaussian: random projections of the code, sorted,
              against the quantiles of N(0, 1). It sees the code divided by its own standard
              deviations, through which no gradient flows, so it cannot trade scale for shape
      centre  mean over dimensions of the squared mean
    Where SIGReg tests scale and shape at once, this keeps every dimension's scale apart from
    the rest: like VICReg's variance term it is a pressure per dimension.
    """
    n, d = x.shape[-2], x.shape[-1]
    mu = x.mean(dim=-2, keepdim=True)
    x = x - mu
    std = (x.square().mean(dim=-2, keepdim=True) + eps**2).sqrt()  # smooth where a dimension is dead
    directions = torch.randn(d, num_slices, device=x.device, dtype=x.dtype)
    directions = directions / directions.norm(dim=0, keepdim=True)
    projected = ((x / std.detach()) @ directions).sort(dim=-2).values  # [..., N, slices]
    ranks = torch.arange(1, n + 1, device=x.device, dtype=x.dtype) / (n + 1)
    quantiles = math.sqrt(2.0) * torch.erfinv(2.0 * ranks - 1.0)  # the inverse CDF of N(0, 1)
    scale, shape = (1.0 - std).square().mean(), (projected - quantiles.unsqueeze(-1)).square().mean()
    return scale + shape + mu.square().mean()


def ridge_residual(x: Tensor, y: Tensor, noise: float) -> Tensor:
    """What the best linear read-out leaves unexplained: the mean squared error, per column of
    y [N, K], of reading y off x [N, D] when noise of standard deviation `noise` is added to every
    dimension of x. The read-out is solved for this very batch (a ridge regression of strength
    noise^2), so nothing is learnt.

    The usual anchor reads the code through a small network that has to learn how. If the code
    shows it nothing in the first steps, it learns to ignore the code, and the encoder gets no
    gradient that would change this. Here the read-out is always the best one for the code as it
    is, so any trace of y in x is worth making larger.

    How large is set by `noise`, in the units of the code. Without it an arbitrarily small trace
    would explain y completely and the anchor would be content. Rows are centred, so the value
    for an x that says nothing is the variance of y.
    """
    x, y = x - x.mean(dim=0), y - y.mean(dim=0)
    n = x.shape[0]
    gram, moment = x.T @ x / n, x.T @ y / n
    # Cholesky rather than a general solver: the matrix is symmetric and at least noise^2.
    factor = torch.linalg.cholesky(gram + noise**2 * torch.eye(x.shape[1], device=x.device, dtype=x.dtype))
    explained = torch.linalg.solve_triangular(factor, moment, upper=False).square().sum(dim=0)
    return (y.square().mean(dim=0) - explained).mean()


def split_parts(dim: int) -> dict[str, slice]:
    """The two codes of the `split` mode: which dimensions get which term of the regulariser."""
    if dim < 2:
        raise ValueError("a split code needs at least two dimensions")
    half = dim // 2
    return {"batch": slice(0, half), "centered": slice(half, dim)}


class Regularizer(nn.Module):
    """Anti-collapse term on a batch of embedding sequences z [B, T, D].

    mode decides which set of samples has to look non-degenerate:
      batch     the B episodes at each time step, separately (LeWM's default)
      flat      all B*T embeddings pooled
      time      the T steps inside each episode, separately
      centered  all B*T embeddings pooled, after subtracting each episode's temporal mean, so
                that features which never change within an episode earn no variance
      mixed     the `batch` term and the `centered` term together, weighted (1 - mix) and mix:
                what differs between episodes and what changes within them both earn variance
      split     two codes side by side: the first half of the dimensions gets the `batch` term,
                the second half the `centered` term, each at full weight. Unlike `mixed`, the
                two terms do not act on the same numbers (see `split_parts`)

    With SIGReg, every mode is scaled by the number of episodes B, which is the sample count of
    the `batch` mode, and not by its own sample count (T in `time`, B*T in the pooled modes).
    One weight then means the same pressure against the same departure from the Gaussian in
    every mode, and the modes differ only in which set of samples has to look Gaussian.

    With VISReg, `var_w` multiplies the whole term (its three parts keep equal weights).
    """

    def __init__(self, kind: str = "sigreg", mode: str = "batch", var_w: float = 16.0, cov_w: float = 8.0,
                 mix: float = 0.5):
        super().__init__()
        if kind not in ("none", "sigreg", "vicreg", "visreg"):
            raise ValueError(f"unknown regulariser {kind!r}")
        if mode not in ("batch", "flat", "time", "centered", "mixed", "split"):
            raise ValueError(f"unknown regulariser mode {mode!r}")
        if not 0.0 <= mix <= 1.0:
            raise ValueError("the mix of the mixed regulariser must lie between 0 and 1")
        self.kind, self.mode, self.var_w, self.cov_w, self.mix = kind, mode, var_w, cov_w, mix
        self.sigreg = SIGReg() if kind == "sigreg" else None

    def forward(self, z: Tensor) -> Tensor:
        if self.kind == "none":
            return z.new_zeros(())
        if self.mode == "split":
            return sum(self._term(z[..., part], mode) for mode, part in split_parts(z.shape[-1]).items())
        if self.mode != "mixed":
            return self._term(z, self.mode)
        return (1.0 - self.mix) * self._term(z, "batch") + self.mix * self._term(z, "centered")

    def _term(self, z: Tensor, mode: str) -> Tensor:
        x = self._samples(z, mode)
        if self.kind == "sigreg":
            return self.sigreg(x, z.shape[0])
        if self.kind == "visreg":
            return self.var_w * visreg_loss(x)
        var_loss, cov_loss = vicreg_terms(x)
        return self.var_w * var_loss + self.cov_w * cov_loss

    @staticmethod
    def _samples(z: Tensor, mode: str) -> Tensor:
        b, t, d = z.shape
        if mode == "batch":
            return z.transpose(0, 1)
        if mode == "time":
            return z
        if mode == "flat":
            return z.reshape(1, b * t, d)
        centred = z - z.mean(dim=1, keepdim=True)
        # Centring over T samples removes 1/T of the variance; undo that so the target scale is 1.
        return centred.reshape(1, b * t, d) * math.sqrt(t / (t - 1))


def gaussian_nll(mean: Tensor, logvar: Tensor, target: Tensor, beta: float = 0.0) -> Tensor:
    """Per-dimension Gaussian negative log-likelihood. beta > 0 is the beta-NLL of Seitzer et
    al. 2022, which hands back part of the weight the variance takes away from the mean."""
    nll = 0.5 * ((target - mean).square() * torch.exp(-logvar) + logvar)
    if beta > 0:
        nll = nll * torch.exp(beta * logvar).detach()
    return nll.mean()


def temporal_discrimination(head: nn.Module, z: Tensor, gap: int) -> Tensor:
    """Auxiliary task of Kappiyath et al. 2026: tell whether two frames of one sequence are
    adjacent or at least `gap` steps apart. The labels come from frame indices alone.
    z: [B, T, D] with gap <= T // 2."""
    b, t, _ = z.shape
    rows = torch.arange(b, device=z.device)
    anchor = torch.randint(0, t - 1, (b,), device=z.device)
    far = torch.randint(0, t, (b,), device=z.device)
    # Where the random partner landed too close, use the frame half a sequence away instead.
    far = torch.where((far - anchor).abs() < gap, (anchor + t // 2) % t, far)
    z_anchor = z[rows, anchor]
    pairs = torch.cat(
        [torch.cat([z_anchor, z[rows, anchor + 1]], dim=-1), torch.cat([z_anchor, z[rows, far]], dim=-1)]
    )
    labels = torch.cat([torch.ones(b, device=z.device), torch.zeros(b, device=z.device)])
    return F.binary_cross_entropy_with_logits(head(pairs).squeeze(-1), labels)
