"""Forecast of the correlations of all the stocks of a date, from the way they moved together in the past.

C = b b' + s s' * R. The first term is the market. R mixes past correlations, market removed, seen through several
memories and return scales, their main directions only, a kernel of resemblance between stocks and, for the network,
correlations averaged over neighbours it has learned to recognise. Every term is positive semi-definite and the
diagonal is one, so C is always a valid correlation matrix. One option changes one thing:

attention      False: the linear model (constant weights). True: stocks look at each other first
memory         "fixed": windows chosen by hand. "learned": the weight of every past day comes out of a small network
latent = K     everything goes through K risks; with `links`, what they leave out is kept next to them
sample         the exposures to the K risks are drawn at random with a cost of information: a VAE
state          True: the situation of the market may also change the weights and the level of common risk. False: that
               level follows past levels through two numbers, and only differences between stocks are learned
library        also reads the strong movements of the whole past, quarter by quarter and year by year, never faded
quarters       also reads time: each stock chooses, by attention over its last twenty quarters, which ones count
cleaner        another published idea (Bongiorno, Manolakis and Mantegna, 2025): keep the directions of the past, let a
               recurrent network rewrite how much risk each one carries; nothing else is used
student        the hidden variables are the daily returns of the K risks instead, with fat tails, as in NeuralFactors
               (Gopal, 2024): trained by student_bound, a VAE whose encoder is the exact Gaussian answer
"""

import math
from dataclasses import dataclass

import torch
from torch import nn

from src.risknet.data import FEATURES, LONG, N_DAY, N_STATE, Batch

QUARTER, N_WORD = 63, 9  # days in a word of the past of a stock, figures that describe it
N_EXTRA = 2  # links that are not correlations of returns: common agitation, lead-lag
RANKS = {"long": (10, 30), "year": (10,)}


@dataclass(frozen=True)
class Config:
    """One architecture."""

    attention: bool = True
    memory: str = "fixed"
    scales: tuple[str, ...] = ("daily", "night", "intraday")
    state: bool = False
    latent: int = 0
    links: bool = False
    sample: bool = False
    student: bool = False
    cleaner: bool = False
    library: bool = False  # two more kernels: strong movements of every past quarter, of every past year
    quarters: bool = False
    kl_weight: float = 1.0  # cost of information of a VAE; 1 = the textbook
    width: int = 32
    n_heads: int = 4
    n_layers: int = 2
    n_style: int = 8
    n_memories: int = 2
    dropout: float = 0.1


@dataclass
class Forecast:
    """What a model says of one batch of dates."""

    C: torch.Tensor  # (B, n, n) correlations
    kl: torch.Tensor  # (B, K) information carried by each latent risk, summed over stocks; empty without latent
    exposures: torch.Tensor  # (B, n, 1 + K) links with the market and the latent risks; empty without latent
    tails: torch.Tensor  # (B, n) degrees of freedom of each stock; empty unless student


def linalg_device(x: torch.Tensor) -> torch.device:
    """The Mac's graphics chip lacks some decompositions."""
    return torch.device("cpu") if x.device.type == "mps" else x.device


def kernel(z: torch.Tensor, w: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Correlation of the columns of z once the market (their mean) is removed.

    :param z (torch.Tensor): Returns (B, days, n)
    :param w (torch.Tensor | None): Weight of each day (B, days), any scale; None = equal

    :return K (torch.Tensor): (B, n, n), unit diagonal
    :return beta (torch.Tensor): Correlation with the market (B, n)
    """
    if w is not None:
        z = z * w.sqrt()[:, :, None]

    def unit(a: torch.Tensor) -> torch.Tensor:
        # The floor is inside the root: outside, a stock without any move over the window has no slope.
        return a / (a.pow(2).sum(1, keepdim=True) + 1e-12).sqrt()
    f, z = unit(z.mean(2, keepdim=True)), unit(z)
    beta = f.transpose(1, 2) @ z
    z = unit(z - f @ beta)
    return z.transpose(1, 2) @ z, beta[:, 0]


def rescale(e: torch.Tensor, days: int) -> torch.Tensor:
    """Returns over blocks of `days` days, the last block ending on the last row."""
    B, T, n = e.shape
    return e[:, T % days:].reshape(B, -1, days, n).sum(2) / days ** 0.5


def returns(b: Batch, scale: str) -> torch.Tensor:
    """Past returns over one time scale (B, periods, n)."""
    if scale in ("night", "intraday"):
        return b.night if scale == "night" else b.e - b.night
    return rescale(b.e, {"daily": 1, "weekly": 5, "monthly": 21}[scale])


def main_directions(K: torch.Tensor, rank: int, rounds: int = 12) -> tuple[torch.Tensor, torch.Tensor]:
    """Largest eigenvalues, strongest first (B, rank), and eigenvectors (B, n, rank), by subspace iteration."""
    n, home = K.shape[1], linalg_device(K)
    size = min(rank + 10 + rank // 2, n)  # spare directions: they make the last ones converge
    g = torch.Generator().manual_seed(0)
    Q = torch.randn(1, n, size, generator=g).to(K.device).expand(len(K), -1, -1)
    eye = torch.eye(size, device=K.device)
    for i in range(rounds + 1):
        # The shift changes no direction; it keeps Y of full rank when history is short. Last round: Q alone, again.
        Y = K @ Q + 0.1 * Q if i < rounds else Q
        # Columns of length one: when a few risks dominate, the weak ones would drown in the rounding of float32.
        Y = Y / Y.pow(2).sum(1, keepdim=True).sqrt()
        # A larger margin than rounding while the columns still look alike: Q spans the same space, and the last
        # round makes it orthogonal.
        low = torch.linalg.cholesky(Y.transpose(1, 2) @ Y + (3e-4 if i < rounds else 1e-6) * eye)
        Q = torch.linalg.solve_triangular(low, Y.transpose(1, 2), upper=False).transpose(1, 2)
    small = Q.transpose(1, 2) @ K @ Q
    lam, u = torch.linalg.eigh(((small + small.transpose(1, 2)) / 2).to(home))
    top = slice(size - rank, size)
    return lam[:, top].flip(1).to(K.device), (Q @ u[:, :, top].to(K.device)).flip(2)


def fixed_kernels(b: Batch, scales: tuple[str, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Past correlations through windows chosen by hand.

    :return kernels (torch.Tensor): (B, kernels, n, n); the first one uses the whole memory
    :return betas (torch.Tensor): Links with the market (B, windows, n)
    """
    kernels, betas = [], []
    for scale in scales:
        z = returns(b, scale)
        K, beta = kernel(z)
        lam, v = main_directions(K, max(RANKS["long"]))
        kernels += [K, *((v[:, :, :r] * lam[:, None, :r]) @ v[:, :, :r].transpose(1, 2) for r in RANKS["long"])]
        betas.append(beta)
        year = z[:, -len(z[0]) // 5:]
        K, beta = kernel(year)
        lam, v = main_directions(K, max(RANKS["year"]))
        kernels += [K, *((v[:, :, :r] * lam[:, None, :r]) @ v[:, :, :r].transpose(1, 2) for r in RANKS["year"])]
        betas.append(beta)
    f = b.e.mean(2)
    bad = (f < torch.quantile(f.float(), 0.1, dim=1, keepdim=True)).float()
    for z, w in ((b.e[:, -63:], None), (b.e[:, -504:-252], None), (b.e, bad)):
        K, beta = kernel(z, w)
        kernels.append(K)
        betas.append(beta)
    return torch.stack(kernels, 1), torch.stack(betas, 1)


def extra_links(b: Batch) -> torch.Tensor:
    """Common agitation and lead-lag links over a year (B, N_EXTRA, n, n)."""
    e = b.e[:, -252:]
    f = e.mean(2, keepdim=True)
    q = e - f @ (f.transpose(1, 2) @ e) / (f.pow(2).sum(1, keepdim=True) + 1e-6)
    q = q / (q.pow(2).sum(1, keepdim=True).sqrt() + 1e-6)
    lead = q[:, 1:].transpose(1, 2) @ q[:, :-1]
    return torch.stack([kernel(q.abs() - q.abs().mean(1, keepdim=True))[0], (lead + lead.transpose(1, 2)) / 2], 1)


def n_fixed(scales: tuple[str, ...]) -> int:
    """Number of kernels made by fixed_kernels."""
    return len(scales) * (2 + len(RANKS["long"]) + len(RANKS["year"])) + 3


def library_kernels(b: Batch) -> torch.Tensor:
    """Links of memory (B, 2, n, n): shared old movements, brought near zero for a stock that has shown little."""
    if b.old is None:
        raise ValueError("call Market.remember() first")
    K = b.old.transpose(2, 3) @ b.old
    own = torch.diagonal(K, dim1=2, dim2=3)
    size = (own + own.mean(2, keepdim=True) * 0.25 + 1e-3).rsqrt()
    K = K * size[:, :, :, None] * size[:, :, None]
    return K + torch.diag_embed(1 - torch.diagonal(K, dim1=2, dim2=3))


class Memory(nn.Module):
    """Decides how much every past day counts, and how much of the noise to cut, instead of fixed windows and ranks.

    The weight of a day depends on its age; with `state`, also on what the market did that day and does now.
    """

    def __init__(self, n_memories: int, n_scales: int, state: bool) -> None:
        super().__init__()
        self.n_scales, self.state = n_scales, state
        self.load_day = nn.Sequential(nn.Linear(3 + (2 * N_DAY if state else 0), 16), nn.Tanh(),
                                      nn.Linear(16, n_memories * n_scales))
        # Eigenvalues under about exp(cut) times the noise level fade away: a soft choice of the number of risks.
        self.load_cut = nn.Parameter(torch.tensor([0.0, 1.5]).repeat(n_memories * n_scales, 1))

    def forward(self, b: Batch, scales: tuple[str, ...]) -> tuple[torch.Tensor, torch.Tensor]:
        """Kernels (B, kernels, n, n) and links with the market (B, memories, n)."""
        B, T, n = b.e.shape
        lag = torch.arange(T, 0, -1, device=b.e.device) / T
        about = torch.stack([lag, (lag * T / 21).log1p() / 2 - 1, (lag < 0.05).float()], 1).expand(B, -1, -1)
        if self.state:
            about = torch.cat([about, b.day, b.day - b.day[:, -21:].mean(1, keepdim=True)], 2)
        w = self.load_day(about).reshape(B, T, self.n_scales, -1)
        w = torch.softmax(w.clamp(-8, 8), 1)
        kernels, betas = [], []
        for s, scale in enumerate(scales):
            days = {"weekly": 5, "monthly": 21}.get(scale, 1)
            z = returns(b, scale)
            for m in range(w.shape[3]):
                v = rescale(w[:, :, s, m:m + 1], days)[:, :, 0]
                K, beta = kernel(z, v)
                noise = n * (v / v.sum(1, keepdim=True)).pow(2).sum(1)
                kernels += [K, *(soft_cut(K, cut.exp() * noise) for cut in self.load_cut[s * w.shape[3] + m])]
                betas.append(beta)
        return torch.stack(kernels, 1), torch.stack(betas, 1)


def soft_cut(K: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """Each eigenvalue x of K becomes x^2 / (x + a): large ones stay, those under a vanish. a: (B,)."""
    eye, home = torch.eye(K.shape[1], device=K.device), linalg_device(K)
    a = a[:, None, None]
    low = torch.linalg.cholesky((K + a * eye).to(home))
    return K - a * eye + a ** 2 * torch.cholesky_inverse(low).to(K.device)


class Attention(nn.Module):
    """Stocks exchange messages; who listens to whom depends on their past links."""

    def __init__(self, w: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.heads = heads
        self.norm, self.norm2 = nn.LayerNorm(w), nn.LayerNorm(w)
        self.qkv, self.out = nn.Linear(w, 3 * w), nn.Linear(w, w)
        self.mlp = nn.Sequential(nn.Linear(w, 2 * w), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * w, w))

    def forward(self, h: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        """h (B, n, w), bias (B, heads, n, n) -> (B, n, w)."""
        B, n, w = h.shape
        q, k, v = self.qkv(self.norm(h)).reshape(B, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        a = torch.softmax(q @ k.transpose(2, 3) / q.shape[-1] ** 0.5 + bias, -1)
        h = h + self.out((a @ v).transpose(1, 2).reshape(B, n, w))
        return h + self.mlp(self.norm2(h))


def words(z: torch.Tensor, f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Past of each stock, quarter by quarter.

    :param z (torch.Tensor): Returns (B, quarters, days, n)
    :param f (torch.Tensor): Their mean over the stocks (B, quarters, days, 1)

    :return about (torch.Tensor): (B, n, quarters, N_WORD), figures near one in size
    :return rest (torch.Tensor): Returns less their link with the market in that quarter, same shape as z
    """
    n, size = z.shape[3], z.pow(2).mean(2)
    slope = (f * z).sum(2, keepdim=True) / (f.pow(2).sum(2, keepdim=True) + 1e-6)
    rest = z - f * slope
    unit = rest / (rest.pow(2).sum(2, keepdim=True) + 1e-3).sqrt()
    K = unit.transpose(2, 3) @ unit
    K = K - torch.diag_embed(torch.diagonal(K, dim1=2, dim2=3))
    power, whole = K.pow(2).sum(3), K.mean(1, keepdim=True)

    def alike(other: torch.Tensor) -> torch.Tensor:
        return (K * other).sum(3) / (power * other.pow(2).sum(3) + 1e-6).sqrt()
    pooled = [f.pow(2).mean((2, 3)).add(1e-4).log() / 2 + 1, power.mean(2) / n * QUARTER - 1.5]
    about = [size.add(0.05).log(), slope[:, :, 0], z.sum(2) / QUARTER ** 0.5, power / n * QUARTER - 1.5,
             3 * alike(K[:, -1:]), 3 * alike(whole), (z == 0).float().mean(2) * 2,
             *(x[:, :, None].expand(-1, -1, n) for x in pooled)]
    return torch.stack(about, 3).clamp(-4, 4).transpose(1, 2), rest


class Reader(nn.Module):
    """A transformer over the last twenty quarters of each stock: which ones count to measure its links?"""

    def __init__(self, w: int, heads: int, dropout: float, quarters: int = LONG // QUARTER) -> None:
        super().__init__()
        self.heads = heads
        self.embed = nn.Linear(N_WORD, w)
        self.place = nn.Parameter(torch.randn(quarters, w) * 0.02)
        self.layers = nn.ModuleList([Attention(w, heads, dropout) for _ in range(2)])
        self.ask, self.key = nn.Linear(w, heads * 8, bias=False), nn.Linear(w, heads * 8, bias=False)

    def forward(self, b: Batch) -> tuple[torch.Tensor, torch.Tensor]:
        """Links (B, heads, n, n), unit diagonal, and the weight of each quarter (B, heads, n, quarters)."""
        B, _, n = b.e.shape
        with torch.no_grad():
            z = b.e.reshape(B, -1, QUARTER, n)
            about, rest = words(z, z.mean(3, keepdim=True))
        Q = about.shape[2]
        h = (self.embed(about) + self.place).reshape(B * n, Q, -1)
        free = h.new_zeros(1, 1, 1, 1)
        for layer in self.layers:
            h = layer(h, free)
        q, k = self.ask(h[:, -1:]).reshape(B, n, 1, self.heads, 8), self.key(h).reshape(B, n, Q, self.heads, 8)
        a = torch.softmax((q * k).sum(4) / 8 ** 0.5, 2).permute(0, 3, 1, 2)
        # Each stock weighs its own quarters: the product of two such histories is still a table of correlations.
        out = []
        for one in a.unbind(1):
            x = (rest * (one.transpose(1, 2)[:, :, None] + 1e-6).sqrt()).reshape(B, Q * QUARTER, n)
            x = x / (x.pow(2).sum(1, keepdim=True) + 1e-6).sqrt()
            out.append(x.transpose(1, 2) @ x)
        return torch.stack(out, 1), a


def zero_linear(n_in: int, n_out: int, bias: float = 0.0) -> nn.Linear:
    """Linear layer that starts by answering `bias` to everything."""
    layer = nn.Linear(n_in, n_out)
    nn.init.zeros_(layer.weight)
    nn.init.constant_(layer.bias, bias)
    return layer


def to_level(beta: torch.Tensor, R: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
    """Links with the market (B, n), all stretched in the same way until the mean correlation is `level` (B,)."""
    n, own = beta.shape[1], torch.diagonal(R, dim1=1, dim2=2)
    low, high = torch.zeros(len(beta), 1, device=beta.device), torch.full((len(beta), 1), 4.0, device=beta.device)
    out = beta
    for _ in range(20):
        middle = (low + high) / 2
        out = torch.tanh(torch.atanh(beta) * middle).clamp(-0.98, 0.98)
        s = (1 - out ** 2).sqrt()
        rest = s * (R @ s[:, :, None])[:, :, 0] - s ** 2 * own
        mean = (out.sum(1) ** 2 - out.pow(2).sum(1) + rest.sum(1)) / (n * (n - 1))
        less = (mean < level)[:, None]
        low, high = torch.where(less, middle, low), torch.where(less, high, middle)
    return out


class RiskNet(nn.Module):
    """The linear model, plus what the options add. Parameters named mix, skip, load: read-outs; others: the body."""

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg
        n_x = len(FEATURES) + (N_STATE if cfg.state else 0)
        n_beta = 2 * len(cfg.scales) + 3
        self.n_kernels = n_fixed(cfg.scales)
        if cfg.memory == "learned":
            self.memory = Memory(cfg.n_memories, len(cfg.scales), cfg.state)
            self.n_kernels, n_beta = 3 * cfg.n_memories * len(cfg.scales), cfg.n_memories * len(cfg.scales)
        self.n_kernels += 2 * cfg.library
        self.mix = nn.Parameter(torch.zeros(self.n_kernels + 2))  # kernels, resemblance, "no link"
        self.mix_beta = nn.Parameter(torch.zeros(n_beta))
        self.mix_level = nn.Parameter(torch.tensor(1.0))  # how much of the past level of common risk will last
        self.skip_style = nn.Linear(len(FEATURES), cfg.n_style, bias=False)
        self.skip_beta, self.skip_strength = zero_linear(n_x, 1), zero_linear(n_x, 1, 2.0)
        if cfg.latent:
            self.load_spectrum = nn.Sequential(nn.Linear(2 + N_STATE, 16), nn.Tanh(), zero_linear(16, 3))
            self.load_spectrum[2].bias.data = torch.tensor([3.0, -1.2, 0.0])
            self.load_local = nn.Parameter(torch.tensor(1.0))
        if cfg.student:
            self.load_tail = zero_linear(n_x, 1, 2.0)
            self.load_tail_risk = nn.Parameter(torch.full((1 + cfg.latent,), 2.0))
        if not cfg.attention:
            return
        w, h = cfg.width, cfg.n_heads
        self.embed = nn.Sequential(nn.Linear(len(FEATURES), w), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(w, w))
        self.pair = nn.Sequential(nn.Linear(self.n_kernels + N_EXTRA, w), nn.GELU(),
                                  nn.Linear(w, h * (cfg.n_layers + 1)))
        self.layers = nn.ModuleList([Attention(w, h, cfg.dropout) for _ in range(cfg.n_layers)])
        self.sharp = nn.Linear(w, 2 * h * 8, bias=False)
        self.load_amp, self.load_style = zero_linear(w, h), zero_linear(w, cfg.n_style)
        self.load_beta, self.load_strength = zero_linear(w, 1), zero_linear(w, 1)
        if cfg.state:
            self.load_state = nn.Sequential(nn.Linear(N_STATE, 16), nn.Tanh(), zero_linear(16, self.n_kernels + 2 + h))
        self.load_mix = nn.Parameter(torch.full((h,), -4.0))  # the network starts as the linear model
        if cfg.quarters:
            self.reader = Reader(w, h, cfg.dropout)
            self.load_read = nn.Parameter(torch.full((h,), -4.0))

    def forward(self, b: Batch, sample: bool = False, seen: tuple[torch.Tensor, torch.Tensor] | None = None,
                level: torch.Tensor | None = None) -> Forecast:
        """
        Correlations expected over the coming quarter.

        :param b (Batch): Dates to forecast
        :param sample (bool): Draw the latent exposures (training of a VAE)
        :param seen (tuple | None): fixed_kernels(b, scales), when several models share it
        :param level (torch.Tensor | None): Mean correlation imposed on the forecast of each date (B,)
        """
        cfg = self.cfg
        if cfg.memory == "learned":
            kernels, betas = self.memory(b, cfg.scales)
        else:
            with torch.no_grad():
                kernels, betas = seen or fixed_kernels(b, cfg.scales)
        if cfg.library:
            kernels = torch.cat([kernels, library_kernels(b)], 1)
        n = b.x.shape[1]
        state = b.state if cfg.state else torch.zeros_like(b.state)
        about = torch.cat([b.x, state[:, None].expand(-1, n, -1)], 2) if cfg.state else b.x
        style, logits = self.skip_style(b.x), self.mix.expand(len(b.x), -1)
        dbeta, strength = self.skip_beta(about)[:, :, 0], self.skip_strength(about)[:, :, 0]
        parts = kernels
        if cfg.attention:
            links = torch.cat([kernels, extra_links(b)], 1).permute(0, 2, 3, 1) * 5
            h, bias = self.embed(b.x), self.pair(links).permute(0, 3, 1, 2)
            for i, layer in enumerate(self.layers):
                h = layer(h, bias[:, i * cfg.n_heads:(i + 1) * cfg.n_heads])
            q, k = self.sharp(h).reshape(len(h), n, 2, cfg.n_heads, 8).permute(2, 0, 3, 1, 4)
            near = torch.softmax(q @ k.transpose(2, 3) / 8 ** 0.5 + bias[:, -cfg.n_heads:], -1)
            base = kernels[:, :1]
            if cfg.library:  # the last neighbourhood reads the memory: a stock inherits the past of those like it
                base = torch.cat([base.expand(-1, cfg.n_heads - 1, -1, -1), kernels[:, -2:-1]], 1)
            smooth = near @ base @ near.transpose(2, 3)
            size = torch.diagonal(smooth, dim1=2, dim2=3).clamp(min=1e-6).rsqrt()
            size = torch.sigmoid(self.load_amp(h)).transpose(1, 2) * size
            parts = torch.cat([kernels, smooth * size[:, :, :, None] * size[:, :, None, :]], 1)
            style = style + self.load_style(h)
            more = torch.cat([self.load_beta(h), self.load_strength(h)], 2)
            logits = torch.cat([logits, self.load_mix.expand(len(b.x), -1)], 1)
            if cfg.state:
                logits = logits + self.load_state(state)
            else:
                more = more - more.mean(1, keepdim=True)  # differences between stocks only
            if cfg.quarters:
                parts = torch.cat([parts, self.reader(b)[0]], 1)
                logits = torch.cat([logits, self.load_read.expand(len(b.x), -1)], 1)
            dbeta, strength = dbeta + more[:, :, 0], strength + more[:, :, 1]
        style = nn.functional.normalize(style, dim=2)
        weights = torch.softmax(logits, 1)
        m = self.n_kernels
        R = torch.einsum("bh,bhij->bij", torch.cat([weights[:, :m], weights[:, m + 2:]], 1), parts)
        c = torch.sigmoid(strength)
        R = (R + weights[:, m, None, None] * style @ style.transpose(1, 2)) * c[:, :, None] * c[:, None]
        beta = torch.einsum("h,bhi->bi", torch.softmax(self.mix_beta, 0), torch.atanh(betas.clamp(-0.95, 0.95)))
        beta = torch.tanh(beta * self.mix_level + dbeta).clamp(-0.98, 0.98)
        if level is not None:
            beta = to_level(beta, R, level)
        s = (1 - beta ** 2).sqrt()
        R = R * s[:, :, None] * s[:, None]
        kl = exposures = R[:, :0, 0]
        if cfg.latent:
            R, exposures, kl = self.through_latent(R, state, sample and cfg.sample)
            exposures = torch.cat([beta[:, :, None], exposures], 2)
        C = beta[:, :, None] * beta[:, None] + R
        tails = 4 + nn.functional.softplus(self.load_tail(about)[:, :, 0]) if cfg.student else R[:, :0, 0]
        # The diagonal is completed to one: the missing part is the risk specific to each stock.
        return Forecast(C - torch.diag_embed(torch.diagonal(C, dim1=1, dim2=2)) + torch.eye(n, device=C.device), kl,
                        exposures, tails)

    def through_latent(self, R: torch.Tensor, state: torch.Tensor,
                       sample: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compress R into K exposures per stock, prior N(0, 1), strongest risk first.

        :return out (torch.Tensor): Matrix rebuilt from the exposures, plus the remaining links with `links`
        :return risks (torch.Tensor): Exposures times the volatility of each risk (B, n, K)
        :return kl (torch.Tensor): Information per risk, summed over stocks (B, K)
        """
        n, room = R.shape[1], torch.diagonal(R, dim1=1, dim2=2)
        k = min(self.cfg.latent, n - 10)
        with torch.no_grad():
            v = main_directions(R, k)[1]
        lam = (v * (R @ v)).sum(1).clamp(min=1e-6)
        # One more product with R lets the gradient reach the directions themselves.
        u = (R @ v) / lam[:, None] * n ** 0.5
        rank = torch.arange(k, device=R.device).expand(len(R), -1) / k
        h = self.load_spectrum(torch.cat([(lam / n).log()[:, :, None] / 3 + 1, rank[:, :, None],
                                          state[:, None].expand(-1, k, -1)], 2))
        mean, log_sd = u * torch.sigmoid(h[:, None, :, 0]), h[:, None, :, 1].clamp(-4, 1)
        z = mean + torch.randn_like(mean) * log_sd.exp() if sample else mean
        kl = 0.5 * (mean ** 2 + (2 * log_sd).exp() - 1 - 2 * log_sd).sum(1)
        risks = z * (lam / n * h[:, :, 2].exp()).sqrt()[:, None]
        out = risks @ risks.transpose(1, 2)
        if self.cfg.links:
            rest = R - (v * lam[:, None]) @ v.transpose(1, 2)
            out = out + torch.sigmoid(self.load_local) * rest
        # A stock cannot owe more to common risks than the room its link with the market leaves.
        shrink = (0.97 * room / torch.diagonal(out, dim1=1, dim2=2).clamp(min=1e-9)).clamp(max=1).sqrt()
        return out * shrink[:, :, None] * shrink[:, None], risks * shrink[:, :, None], kl


class Cleaner(nn.Module):
    """Learned correction of the eigenvalues of the past correlations, read in order by a two-way recurrent network."""

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.read = nn.GRU(2, 2 * cfg.width, batch_first=True, bidirectional=True)
        self.load_out = zero_linear(4 * cfg.width, 1)

    def forward(self, b: Batch, sample: bool = False, seen: object = None) -> Forecast:
        """Same interface as RiskNet."""
        with torch.no_grad():
            z = b.e - b.e.mean(1, keepdim=True)
            z = z / (z.pow(2).sum(1, keepdim=True).sqrt() + 1e-6)
            K = z.transpose(1, 2) @ z
            lam, v = (x.to(K.device) for x in torch.linalg.eigh(K.to(linalg_device(K))))
            x = torch.stack([(lam.clamp(min=0) + 1e-3).log(), torch.full_like(lam, lam.shape[1] / b.e.shape[1])], 2)
        # Starts from the plain remedy: every eigenvalue half way to one.
        new = torch.exp(self.load_out(self.read(x)[0])[:, :, 0]) * (0.5 * lam.clamp(min=0) + 0.5)
        C = (v * new[:, None]) @ v.transpose(1, 2)
        size = torch.diagonal(C, dim1=1, dim2=2).rsqrt()
        empty = C[:, :0, 0]
        return Forecast(C * size[:, :, None] * size[:, None], empty, empty, empty)


def build(cfg: Config) -> RiskNet | Cleaner:
    """The model an architecture describes."""
    return Cleaner(cfg) if cfg.cleaner else RiskNet(cfg)


def gaussian_loss(C: torch.Tensor, y: torch.Tensor, even: bool = False) -> torch.Tensor:
    """
    Error: how surprising the returns y are under correlations C, per stock and day, constant dropped, per date.

    The gradient is written by hand, (C^-1 - C^-1 S C^-1) / 2n: exact, and no decomposition has to be differentiated.

    :param C (torch.Tensor): (B, n, n)
    :param y (torch.Tensor): Returns (B, days, n)
    :param even (bool): Every day counts the same, however agitated the market was: the answer to fat tails shared by
        all the stocks (Tyler, 1987)

    :return loss (torch.Tensor): (B,)
    """
    home, n, learning = linalg_device(C), C.shape[1], C.requires_grad
    with torch.no_grad():
        kind = torch.float32 if learning else torch.float64
        x = y.to(home).to(kind) / y.shape[1] ** 0.5
        low = torch.linalg.cholesky(C.to(home).to(kind) + 1e-6 * torch.eye(n, device=home))
        size = torch.linalg.solve_triangular(low, x.transpose(1, 2), upper=False).pow(2).sum(1) / n  # (B, days)
        fit = size.sum(1)
        if even:
            fit = (size * y.shape[1]).log().mean(1)
            x = x / (size * y.shape[1]).sqrt()[:, :, None]
        value = torch.diagonal(low, dim1=1, dim2=2).log().sum(1) / n + 0.5 * fit
        value = value.float().to(C.device)
        if not learning:
            return value
        inv = torch.cholesky_inverse(low)
        v = x @ inv
        grad = (0.5 * (inv - v.transpose(1, 2) @ v) / n).to(C.device)
    path = (C * grad).sum((1, 2))
    return value + path - path.detach()


def student_bound(f: Forecast, tail_risk: torch.Tensor, y: torch.Tensor, draws: int = 20) -> torch.Tensor:
    """
    Minus the importance-weighted bound on the likelihood of the returns, per stock and day, for each date.

    Each day: hidden risks z ~ Student, returns = exposures z + specific part ~ Student, unit variance in total. The
    draws of z come from the exact answer of the Gaussian model of same variances, so no encoder has to be learned.

    :param f (Forecast): Exposures (B, n, 1 + K) and tails (B, n)
    :param tail_risk (torch.Tensor): Raw tail parameter of each hidden risk (1 + K,)
    :param y (torch.Tensor): Returns (B, days, n)
    :param draws (int): Draws of the hidden risks per day

    :return loss (torch.Tensor): (B,)
    """
    L, k = f.exposures, f.exposures.shape[2]
    home = linalg_device(L)
    own = (1 - L.pow(2).sum(2)).clamp(min=0.02)
    scaled = L / own[:, :, None]
    precision = torch.eye(k, device=L.device) + L.transpose(1, 2) @ scaled
    low = torch.linalg.cholesky(precision.to(home)).to(L.device)
    mean = torch.cholesky_solve((y @ scaled).transpose(1, 2).to(home), low.to(home)).to(L.device).transpose(1, 2)
    noise = torch.randn(draws, *mean.shape, device=L.device)
    spread = torch.linalg.solve_triangular(low.transpose(1, 2), noise.transpose(2, 3), upper=True).transpose(2, 3)
    z = mean + spread
    log_q = -0.5 * noise.pow(2).sum(3) + torch.diagonal(low, dim1=1, dim2=2).log().sum(1)[:, None]
    log_prior = log_student(z, torch.ones_like(tail_risk), 4 + nn.functional.softplus(tail_risk)).sum(3)
    gap = y - z @ L.transpose(1, 2)
    log_returns = log_student(gap, own[:, None], f.tails[:, None]).sum(3)
    bound = torch.logsumexp(log_returns + log_prior - log_q, 0) - math.log(draws)
    return -bound.mean(1) / y.shape[2]


def log_student(x: torch.Tensor, var: torch.Tensor, freedom: torch.Tensor) -> torch.Tensor:
    """Log density of a centred Student variable of given variance, the Gaussian constant left out."""
    scale = var * (freedom - 2) / freedom
    half = freedom / 2
    return (torch.lgamma(half + 0.5) - torch.lgamma(half) - 0.5 * half.log() - 0.5 * scale.log()
            - (half + 0.5) * torch.log1p(x ** 2 / (scale * freedom)))
