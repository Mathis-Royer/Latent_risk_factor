"""Portfolios that covariance forecasts lead to. All the models of a date are solved together, each on its own.

hedged     long-short, as many dollars bought as sold short: follow a view, hedge everything else
compact    the same with 200 stocks at most
indexed    long only, near a market index: follow a view, stay close to the index
prudent    long only, least forecast risk
balanced   long only, the project's own aim: low risk spread over as many independent sources as possible

Shapes: S (models, n, n), gains and weights (models, n, views), limits (n, 1).
"""

import torch

from src.risknet.model import linalg_device


def _project(v: torch.Tensor, low: torch.Tensor, high: torch.Tensor, total: float, a: torch.Tensor,
             shift: torch.Tensor, rounds: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Closest x with low <= x <= high and sum of a * x = total, for every view.

    x is v - shift * a, cut at the limits; the shift is found by Newton steps, kept between two bounds. Their number is
    fixed: reading a result to decide when to stop costs more than the steps on a graphics chip.
    """
    under, over = ((v - high) / a).amin(1, True), ((v - low) / a).amax(1, True)
    shift = shift.clamp(under, over)
    for _ in range(rounds):
        x = torch.minimum(torch.maximum(v - shift * a, low), high)
        extra = (a * x).sum(1, keepdim=True) - total
        under, over = torch.where(extra > 0, shift, under), torch.where(extra > 0, over, shift)
        free = (a * a * ((x > low) & (x < high))).sum(1, keepdim=True)
        step = shift + extra / free.clamp(min=1e-12)
        shift = torch.where((free > 0) & (step >= under) & (step <= over), step, (under + over) / 2)
    return torch.minimum(torch.maximum(v - shift * a, low), high), shift


def best(S: torch.Tensor, gain: torch.Tensor, aversion: torch.Tensor, low: torch.Tensor, high: torch.Tensor,
         total: float, start: torch.Tensor | None = None, steps: int = 300) -> torch.Tensor:
    """
    Weights maximising gain'w - aversion / 2 w'Sw within limits (accelerated projected gradient).

    :param S (torch.Tensor): Forecast covariances (models, n, n)
    :param gain (torch.Tensor): Expected gains (models, n, views)
    :param aversion (torch.Tensor): (models, 1, views)
    :param low, high (torch.Tensor): Limits of each stock, broadcast to the shape of gain
    :param total (float): Sum of the weights
    :param start (torch.Tensor | None): First guess
    :param steps (int): Most iterations; stops earlier when the weights no longer move

    :return w (torch.Tensor): (models, n, views)
    """
    # Unknowns: weights times volatility. The problem is then far better shaped, and solved in fewer steps.
    a = torch.diagonal(S, dim1=1, dim2=2).rsqrt()[:, :, None]
    v = torch.ones_like(a)
    for _ in range(20):
        v = a * (S @ (a * v))
        v = v / v.norm(dim=1, keepdim=True)
    size = ((a * v).transpose(1, 2) @ S @ (a * v)) * 1.05
    low, high = low / a, high / a
    zero, t = torch.zeros_like(gain), torch.ones(len(S), 1, gain.shape[2], device=S.device)
    x, _ = _project(zero if start is None else start / a, low, high, total, a, zero[:, :1], 30)
    y, goal, shift = x, gain / aversion, zero[:, :1]
    for i in range(steps):
        new, shift = _project(y + a * (goal - S @ (a * y)) / size, low, high, total, a, shift, 30 if i == 0 else 4)
        move = new - x
        if i % 20 == 19 and float((a * move).abs().sum(1).max()) < 1e-5:
            break
        # Start the momentum again whenever it points uphill.
        uphill = ((y - new) * move).sum(1, keepdim=True) > 0
        t_new = torch.where(uphill, 1.0, (1 + (1 + 4 * t * t).sqrt()) / 2)
        y = new + torch.where(uphill, 0.0, (t - 1) / t_new) * move
        x, t = new, t_new
    return a * _project(x, low, high, total, a, zero[:, :1], 30)[0]


def hedged(S: torch.Tensor, gain: torch.Tensor, cap: torch.Tensor, gross: float = 2.0) -> torch.Tensor:
    """Sum zero, `gross` dollars of positions per dollar of capital, at most cap per stock."""
    home, one = linalg_device(S), torch.ones_like(gain[:, :, :1])
    spare = 1e-3 * torch.diagonal(S, dim1=1, dim2=2).mean(1)[:, None, None] * torch.eye(S.shape[1], device=S.device)
    low = torch.linalg.cholesky((S + spare).to(home))
    x = torch.cholesky_solve(torch.cat([gain, one], 2).to(home), low).to(S.device)
    w = x[:, :, :-1] - x[:, :, -1:] * x[:, :, :-1].sum(1, keepdim=True) / x[:, :, -1:].sum(1, keepdim=True)
    w = w * gross / w.abs().sum(1, keepdim=True)
    aversion = (gain * w).sum(1, keepdim=True) / (w * (S @ w)).sum(1, keepdim=True)
    for _ in range(4):  # limits on the stocks reduce the book: take more risk until its size is right
        w = best(S, gain, aversion, -cap, cap, 0.0, w, 20)
        aversion = aversion * (w.abs().sum(1, keepdim=True) / gross).clamp(0.3, 3) ** 1.5
    w = best(S, gain, aversion, -cap, cap, 0.0, w, 60)
    return w * gross / w.abs().sum(1, keepdim=True)


def compact(S: torch.Tensor, gain: torch.Tensor, cap: torch.Tensor, w: torch.Tensor, most: int = 200) -> torch.Tensor:
    """The hedged book w of one view (models, n, 1), built again with the `most` stocks where it takes most risk."""
    risk = w[:, :, 0].abs() * torch.diagonal(S, dim1=1, dim2=2).sqrt()
    keep = risk.topk(min(most, S.shape[1]), 1).indices
    row = torch.arange(len(S), device=S.device)[:, None]
    g = gain[row, keep]
    small = hedged(S[row[:, :, None], keep[:, :, None], keep[:, None]], g - g.mean(1, keepdim=True), cap[keep])
    return torch.zeros_like(w).scatter(1, keep[:, :, None], small)


def long_only(S: torch.Tensor, gain: torch.Tensor, aversion: torch.Tensor, high: torch.Tensor,
              start: torch.Tensor | None = None, pool: int = 700) -> torch.Tensor:
    """
    best() for weights between 0 and high that sum to one, one view (models, n, 1).

    Few stocks end up held: the problem is solved on the most promising ones, twice so that none is forgotten.
    """
    row, zero = torch.arange(len(S), device=S.device)[:, None], torch.zeros_like(high)
    w = best(S, gain, aversion, zero, high, 1.0, start, 30)
    for _ in range(2):
        keep = (gain - aversion * (S @ w))[:, :, 0].topk(min(pool, S.shape[1]), 1).indices
        part, limit = w[row, keep], high[keep]
        small = best(S[row[:, :, None], keep[:, :, None], keep[:, None]], gain[row, keep], aversion,
                     torch.zeros_like(limit), limit, 1.0, part)
        w = torch.zeros_like(w).scatter(1, keep[:, :, None], small)
    return w


def indexed(S: torch.Tensor, gain: torch.Tensor, cap: torch.Tensor, index: torch.Tensor,
            gap: float) -> torch.Tensor:
    """Long only, one view, forecast volatility of the difference with the index (n,) = gap (daily)."""
    b = index[:, None].expand_as(gain)
    high, pull = torch.maximum(cap, index[:, None]), S @ b
    aversion = gain.norm(dim=1, keepdim=True) / (S @ gain).norm(dim=1, keepdim=True) * 1e3
    w = b
    for _ in range(8):
        w = long_only(S, gain + aversion * pull, aversion, high, w)
        seen = ((w - b) * (S @ (w - b))).sum(1, keepdim=True).clamp(min=1e-14).sqrt()
        aversion = aversion * (seen / gap).clamp(0.2, 5)
    return w


def prudent(S: torch.Tensor, cap: torch.Tensor) -> torch.Tensor:
    """Long only, least forecast variance (models, n, 1)."""
    return long_only(S, torch.zeros(len(S), S.shape[1], 1, device=S.device),
                     torch.ones(len(S), 1, 1, device=S.device), cap)


def balanced(S: torch.Tensor, cap: torch.Tensor, steps: int = 60) -> torch.Tensor:
    """Descent on log variance minus log of the number of independent bets (entropy of the risk over the directions)."""
    out = torch.zeros(len(S), S.shape[1], 1, device=S.device)
    for m, one in enumerate(S):
        lam, vec = torch.linalg.eigh(one.to(linalg_device(S)))
        lam, vec = lam.clamp(min=1e-12).to(S.device), vec.to(S.device)
        logits = -torch.diagonal(one).log() / 2
        for i in range(steps):
            w = capped(logits, cap)
            c = lam * (vec.T @ w) ** 2
            q = (c / c.sum()).clamp(min=1e-10)
            g = 2 * (vec @ (lam * (vec.T @ w) * (1 + q.log() - (q * q.log()).sum()))) / c.sum()
            logits = logits - 0.5 * (1 - 0.8 * i / steps) * (g - (w * g).sum()).clamp(-4, 4)
        out[m, :, 0] = capped(logits, cap)
    return out


def capped(logits: torch.Tensor, cap: torch.Tensor) -> torch.Tensor:
    """Softmax (n,) with a maximum weight for each stock (n, 1); what exceeds it goes to the others in proportion."""
    limit = cap[:, 0]
    w, full = torch.softmax(logits, 0), torch.zeros_like(logits, dtype=torch.bool)
    for _ in range(100):
        over = full | (w > limit * (1 + 1e-6))
        if bool((over == full).all()):
            break
        full = over
        rest = torch.softmax(logits.masked_fill(full, -torch.inf), 0) * (1 - (limit * full).sum())
        w = torch.where(full, limit, rest)
    return w
