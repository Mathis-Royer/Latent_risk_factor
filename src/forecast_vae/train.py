"""Training loop: resumable, monitored, and steerable from outside through control.json."""

import json
import os
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from src.forecast_vae.cross import CrossConfig, CrossVAE, cross_batch, cross_loss, dense_nll, pca_correlation
from src.forecast_vae.data import Panel
from src.forecast_vae.model import ForecastVAE, ForecastVAEConfig, factor_model, gaussian_nll, loss_terms
from src.forecast_vae.monitor import Monitor, MonitorConfig


@dataclass(frozen=True)
class TrainConfig:
    """Optimization and split settings."""

    train_start: str = "2005-01-01"
    val_start: str = "2014-01-01"
    test_start: str = "2016-01-01"  # never read here: validation targets end before it
    steps: int = 4000
    dates_per_step: int = 2
    stocks_per_date: int = 256
    lr: float = 3e-4  # at 1e-3 one seed out of three never found the planted pattern
    head_lr: float = 2e-3
    weight_decay: float = 1e-3
    beta_kl: float = 0.1  # 1.0 collapses the latent space on the planted-pattern check
    kl_warmup: float = 0.2
    eval_every: int = 100
    eval_dates: int = 24
    max_hours: float = 6.0
    seed: int = 0


def _write_json(path: str, obj: object) -> None:
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


def _save(path: str, obj: object) -> None:
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def split_rows(panel: Panel, cfg: ForecastVAEConfig | CrossConfig, tc: TrainConfig) -> tuple[np.ndarray, np.ndarray]:
    """Training and validation date rows; no target crosses into the next period."""
    start = max(panel.row(tc.train_start), cfg.window)
    val, test = panel.row(tc.val_start), min(panel.row(tc.test_start), panel.T)
    train = np.arange(start, val - cfg.horizon)
    grid = np.linspace(val, test - cfg.horizon, tc.eval_dates).astype(int)
    assert len(train) > 0 and grid[0] < grid[-1], "empty training or validation period"
    return train, np.unique(grid)


def pca_reference(panel: Panel, rows: np.ndarray, cfg: ForecastVAEConfig, n_pca: int = 10) -> float:
    """Validation NLL of market + principal components, the classical model to beat."""
    out = []
    for k in rows:
        b = panel.batch(int(k), cfg.window, cfg.horizon, cfg.est_window, n_pca)
        L, F, D = factor_model(torch.cat([b.beta, b.pca], 1).double(), b.past.double())
        out.append(gaussian_nll(L, F, D, torch.zeros(len(D), dtype=torch.float64), b.future.double()).item())
    return float(np.mean(out))


def _terms(model: ForecastVAE | CrossVAE, b: Any, device: str, sample: bool) -> dict[str, torch.Tensor]:
    if isinstance(model, CrossVAE):
        return cross_loss(model, b, sample)
    return loss_terms(model, b.to(device), sample)


def evaluate(model: ForecastVAE | CrossVAE, batches: list[Any], device: str) -> dict[str, Any]:
    """Mean loss terms over fixed dates, with z at its mean."""
    model.eval()
    with torch.no_grad():
        t = [_terms(model, b, device, False) for b in batches]
    return {"nll": float(np.mean([x["nll"].item() for x in t])),
            "vol_ratio": float(np.mean([x["vol_ratio"].item() for x in t])),
            "kl_dim": torch.stack([x["kl_dim"] for x in t]).mean(0).tolist()}


def train(panel: Panel, cfg: ForecastVAEConfig | CrossConfig, tc: TrainConfig, out_dir: str, device: str,
          mc: MonitorConfig = MonitorConfig(),
          reference: list[tuple[float, float]] | None = None, start_from: str | None = None) -> dict[str, Any]:
    """
    Train one model. Files in out_dir: history.jsonl, status.json, best.pt, last.pt.

    Writing {"stop": true}, {"lr_scale": 0.5} or {"beta_kl": 0.3} to control.json changes the run live.

    :param panel (Panel): Data
    :param cfg (ForecastVAEConfig): Model settings
    :param tc (TrainConfig): Training settings
    :param out_dir (str): Output directory; an existing last.pt is resumed
    :param device (str): cuda, mps or cpu
    :param mc (MonitorConfig): Stopping rules
    :param reference (list | None): (progress, best validation NLL) curve of the linear twin
    :param start_from (str | None): Checkpoint whose weights are copied where names match (the linear twin)

    :return status (dict): Final status, same content as status.json
    """
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(tc.seed)
    rng = np.random.default_rng(tc.seed)
    model = (CrossVAE(cfg) if isinstance(cfg, CrossConfig) else ForecastVAE(cfg)).to(device)
    if start_from:
        model.load_state_dict(torch.load(start_from, map_location=device, weights_only=True)["model"], strict=False)
    heads = [p for n, p in model.named_parameters() if n.startswith(("mix", "skip", "vol_skip", "load", "vol_load"))
             and p.requires_grad]
    head_ids = {id(p) for p in heads}
    body = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    groups = [{"params": heads, "lr": tc.head_lr}] + ([{"params": body, "lr": tc.lr}] if body else [])
    opt = torch.optim.AdamW(groups, weight_decay=tc.weight_decay)
    monitor = Monitor(mc, reference)
    train_rows, val_rows = split_rows(panel, cfg, tc)

    def batch(k: int, stocks: np.ndarray | None = None) -> Any:
        if isinstance(cfg, CrossConfig):
            return cross_batch(panel, k, cfg, device, stocks)
        return panel.batch(k, cfg.window, cfg.horizon, cfg.est_window, cfg.n_pca, stocks)

    val_b = [batch(int(k)) for k in val_rows]
    fit_b = [batch(int(k)) for k in np.linspace(train_rows[0], train_rows[-1], 12).astype(int)]
    if isinstance(cfg, CrossConfig):
        pca = float(np.mean([dense_nll(pca_correlation(panel, int(k), cfg), b.future.cpu()).item()
                             for k, b in zip(val_rows, val_b)]))
    else:
        pca = pca_reference(panel, val_rows, cfg)
    step, beta, spent = 0, tc.beta_kl, 0.0
    last, best_path = os.path.join(out_dir, "last.pt"), os.path.join(out_dir, "best.pt")
    if os.path.exists(last):
        s = torch.load(last, map_location=device, weights_only=True)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        step, beta, spent = s["step"], s["beta"], s["seconds"]
        for key, value in s["monitor"].items():
            setattr(monitor, key, value)
        rng = np.random.default_rng([tc.seed, step])
    begin, first_step = time.time(), step
    meta = {"model": asdict(cfg), "train": asdict(tc), "device": device, "pca_nll": pca,
            "twin_nll": reference[-1][1] if reference else None}
    status: dict[str, Any] = {}
    keys = ("first", "best", "bad", "lr_cuts", "beta_cuts", "vol_alerts")

    while True:
        if step % tc.eval_every == 0 or step >= tc.steps:
            v, f = evaluate(model, val_b, device), evaluate(model, fit_b, device)
            progress = step / tc.steps
            action, reason = monitor.update(v["nll"], f["nll"], progress, v["kl_dim"] if sum(v["kl_dim"]) > 0 else None,
                                            v["vol_ratio"])
            seconds = spent + time.time() - begin
            if action == "best":
                _save(best_path, {"model": model.state_dict(), "cfg": asdict(cfg), "step": step, "val_nll": v["nll"]})
            elif action == "lr_down":
                for g in opt.param_groups:
                    g["lr"] *= 0.5
            elif action == "beta_down":
                beta *= 0.5
            if action != "stop" and step >= tc.steps:
                action, reason = "stop", "step budget reached"
            if action != "stop" and seconds > tc.max_hours * 3600:
                action, reason = "stop", "time budget reached"
            control = os.path.join(out_dir, "control.json")
            if os.path.exists(control):
                with open(control) as fh:
                    c = json.load(fh)
                os.remove(control)
                beta = float(c.get("beta_kl", beta))
                for g in opt.param_groups:
                    g["lr"] *= float(c.get("lr_scale", 1.0))
                if c.get("stop"):
                    action, reason = "stop", "stopped by hand"
            status = {**meta, "step": step, "progress": progress, "action": action, "reason": reason,
                      "val_nll": v["nll"], "best_nll": monitor.best, "train_nll": f["nll"],
                      "gain_vs_pca": pca - monitor.best,
                      "gain_vs_twin": reference[-1][1] - monitor.best if reference else None,
                      "vol_ratio": v["vol_ratio"], "kl_dim": v["kl_dim"], "beta_kl": beta,
                      "lr": opt.param_groups[-1]["lr"], "seconds": seconds,
                      "seconds_per_step": (time.time() - begin) / max(1, step - first_step),
                      "finished": action == "stop"}
            row = {k: status[k] for k in ("step", "val_nll", "train_nll", "vol_ratio", "beta_kl", "lr", "seconds",
                                          "action", "reason", "kl_dim")}
            with open(os.path.join(out_dir, "history.jsonl"), "a") as fh:
                fh.write(json.dumps(row) + "\n")
            _write_json(os.path.join(out_dir, "status.json"), status)
            _save(last, {"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "beta": beta,
                         "seconds": seconds, "monitor": {k: getattr(monitor, k) for k in keys}})
            print(f"step {step:5d} val {v['nll']:.5f} train {f['nll']:.5f} vs PCA {pca - v['nll']:+.5f} "
                  f"vol {v['vol_ratio']:.2f} {action} {reason}", flush=True)
            if action == "stop":
                return status
        model.train()
        warm = min(1.0, step / max(1.0, tc.kl_warmup * tc.steps))
        opt.zero_grad()
        for k in rng.choice(train_rows, tc.dates_per_step, replace=False):
            u = panel.members(int(k))
            u = np.sort(rng.choice(u, min(tc.stocks_per_date, len(u)), replace=False))
            t = _terms(model, batch(int(k), u), device, True)
            ((t["nll"] + beta * warm * t["kl"]) / tc.dates_per_step).backward()
        torch.nn.utils.clip_grad_norm_([*heads, *body], 1.0)
        opt.step()
        step += 1
