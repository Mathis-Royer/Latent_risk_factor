"""Decide during training whether to go on, change a setting, or stop."""

import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class MonitorConfig:
    """Thresholds. Gains are in NLL per stock-day; lower NLL is better."""

    patience: int = 4  # evaluations without progress before the learning rate is halved
    max_lr_cuts: int = 2  # further plateaus stop the run
    min_delta: float = 1e-5
    learn_check: float = 0.25  # share of the budget after which the model must have learned
    min_gain: float = 2e-4  # gain over its own starting point required at learn_check
    futility_check: float = 0.5  # share of the budget after which it must be close to the reference
    futility_margin: float = 5e-4  # allowed gap to the reference (linear twin) at that point
    min_active: int = 2  # fewer informative latents than this is a collapse
    active_kl: float = 0.01
    max_beta_cuts: int = 3
    vol_band: tuple[float, float] = (0.5, 2.0)  # realized / predicted variance


@dataclass
class Monitor:
    """Stateful rules; call `update` after every evaluation."""

    cfg: MonitorConfig = field(default_factory=MonitorConfig)
    reference: list[tuple[float, float]] | None = None  # (progress, best NLL) curve of the linear twin
    first: float | None = None
    best: float = math.inf
    bad: int = 0
    lr_cuts: int = 0
    beta_cuts: int = 0
    vol_alerts: int = 0

    def update(self, val_nll: float, train_nll: float, progress: float,
               kl_dim: list[float] | None = None, vol_ratio: float = 1.0) -> tuple[str, str]:
        """
        Judge one evaluation.

        :param val_nll (float): Validation NLL
        :param train_nll (float): NLL on a fixed set of training dates
        :param progress (float): Share of the step budget already spent
        :param kl_dim (list[float] | None): KL per latent and stock; None for the linear twin
        :param vol_ratio (float): Realized over predicted variance on validation

        :return action (str): "best", "continue", "lr_down", "beta_down" or "stop"
        :return reason (str): Plain explanation, empty when nothing is wrong
        """
        c = self.cfg
        if not (math.isfinite(val_nll) and math.isfinite(train_nll)):
            return "stop", "loss is not finite"
        if self.first is None:
            self.first = val_nll
        improved = val_nll < self.best - c.min_delta
        if improved:
            self.best, self.bad = val_nll, 0
        else:
            self.bad += 1

        if progress >= c.learn_check and self.first - self.best < c.min_gain:
            return "stop", f"nothing learned after {progress:.0%} of the budget (gain {self.first - self.best:.1e})"
        if self.reference and progress >= c.futility_check:
            # Compared at equal effort: the twin's final score would be unfair to a run at half budget.
            twin = min([v for p, v in self.reference if p <= progress + 1e-9], default=math.inf)
            if self.best > twin + c.futility_margin:
                return "stop", f"still {self.best - twin:.1e} behind the linear twin at {progress:.0%}"
        self.vol_alerts = 0 if c.vol_band[0] <= vol_ratio <= c.vol_band[1] else self.vol_alerts + 1
        if self.vol_alerts >= 3:
            return "stop", f"volatility badly calibrated (realized / predicted variance {vol_ratio:.2f})"
        if improved:
            return "best", ""
        if kl_dim is not None and progress > 0.05 and sum(k > c.active_kl for k in kl_dim) < c.min_active:
            if self.beta_cuts >= c.max_beta_cuts:
                return "stop", "latent space collapsed despite a lower KL weight"
            self.beta_cuts += 1
            return "beta_down", "latent space is collapsing"
        if self.bad >= c.patience:
            if self.lr_cuts >= c.max_lr_cuts:
                return "stop", f"no progress for {self.bad} evaluations; best model kept"
            self.lr_cuts, self.bad = self.lr_cuts + 1, 0
            return "lr_down", "validation has stalled"
        return "continue", ""
