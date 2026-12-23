"""Addestra un modello e salva configurazione e metriche in results/runs.

Esempio:
    python -m src.train --model gru --hidden 64 --lr 1e-3

Il test set viene valutato solo con --eval_test, a scelte concluse.
"""
import argparse
import copy
import json
import time
from dataclasses import asdict, dataclass, fields

import numpy as np
import torch
import torch.nn.functional as F

from src.data import FEATURES, ROOT, load_splits
from src.models import MODELS
from src.utils import best_threshold, evaluate, set_seed


@dataclass
class Config:
    name: str = "run"
    model: str = "gru"
    # dati
    window: int = 12
    imputation: str = "ffill"
    scaling: str = "standard"
    use_mask: int = 1
    imbalance: str = "none"      # none | weight | focal | oversample
    # architettura
    hidden: int = 64
    layers: int = 1
    heads: int = 4
    dropout: float = 0.2
    # ottimizzazione
    optimizer: str = "adamw"     # adamw | sgd
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 256
    epochs: int = 60
    patience: int = 8
    # robustezza
    noise: float = 0.0           # deviazione standard del rumore sui valori
    var_dropout: float = 0.0     # probabilita' di nascondere un'intera variabile
    # riproducibilita'
    seed: int = 0
    split_seed: int = 0
    eval_test: int = 0


def augment(x, cfg: Config):
    """Rumore gaussiano e variabili nascoste, come se l'esame non fosse stato fatto."""
    k = len(FEATURES)
    x = x.clone()
    if cfg.noise > 0:
        x[..., :k] += cfg.noise * torch.randn_like(x[..., :k])
    if cfg.var_dropout > 0:
        hide = torch.rand(len(x), 1, k, device=x.device) < cfg.var_dropout
        x[..., :k] = x[..., :k].masked_fill(hide, 0.0)
        if cfg.use_mask:
            x[..., k:2 * k] = x[..., k:2 * k].masked_fill(hide, 0.0)
            x[..., 2 * k:] = x[..., 2 * k:].masked_fill(hide, 1.0)
    return x


def loss_fn(logits, y, cfg: Config, pos_weight):
    if cfg.imbalance == "weight":
        return F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    if cfg.imbalance == "focal":
        return ((1 - torch.exp(-bce)) ** 2 * bce).mean()
    return bce.mean()


@torch.no_grad()
def predict(model, x, static, batch=4096):
    model.eval()
    out = [torch.sigmoid(model(a, b)) for a, b in zip(x.split(batch), static.split(batch))]
    return torch.cat(out).cpu().numpy()


def run(cfg: Config, splits=None, verbose=True) -> dict:
    if cfg.imbalance not in ("none", "weight", "focal", "oversample"):
        raise ValueError(f"imbalance non valido: {cfg.imbalance}")
    set_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    splits = splits or load_splits(
        cfg.window, cfg.split_seed, cfg.imputation, cfg.scaling, bool(cfg.use_mask)
    )
    data = {
        name: (torch.tensor(s.x, device=device), torch.tensor(s.static, device=device))
        for name, s in splits.items()
    }
    x, static = data["train"]
    y = torch.tensor(splits["train"].y, dtype=torch.float32, device=device)
    pos_weight = (len(y) - y.sum()) / y.sum()
    sample_weight = torch.where(y == 1, pos_weight, torch.ones_like(y))

    model = MODELS[cfg.model](
        x.shape[-1], static.shape[-1], x.shape[1],
        hidden=cfg.hidden, layers=cfg.layers, dropout=cfg.dropout, heads=cfg.heads,
    ).to(device)
    if cfg.optimizer == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    elif cfg.optimizer == "sgd":
        opt = torch.optim.SGD(
            model.parameters(), lr=cfg.lr, momentum=0.9, weight_decay=cfg.weight_decay
        )
    else:
        raise ValueError(f"ottimizzatore non valido: {cfg.optimizer}")

    y_val = splits["val"].y
    best, best_state, history, start = -np.inf, None, [], time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        if cfg.imbalance == "oversample":
            order = torch.multinomial(sample_weight, len(y), replacement=True)
        else:
            order = torch.randperm(len(y), device=device)
        total = torch.zeros((), device=device)
        for idx in order.split(cfg.batch_size):
            loss = loss_fn(model(augment(x[idx], cfg), static[idx]), y[idx], cfg, pos_weight)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.detach() * len(idx)

        p_val = predict(model, *data["val"])
        metrics = evaluate(y_val, p_val, 0.5)
        history.append({
            "epoch": epoch, "train_loss": total.item() / len(y),
            "val_auroc": metrics["auroc"], "val_auprc": metrics["auprc"],
        })
        if metrics["auprc"] > best:
            best, best_epoch = metrics["auprc"], epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= cfg.patience:
            break

    model.load_state_dict(best_state)
    p_val = predict(model, *data["val"])
    threshold = best_threshold(y_val, p_val)
    result = {
        "config": asdict(cfg),
        "params": sum(p.numel() for p in model.parameters()),
        "best_epoch": best_epoch,
        "seconds": round(time.time() - start, 1),
        "threshold": threshold,
        "val": evaluate(y_val, p_val, threshold),
        "history": history,
    }
    if cfg.eval_test:
        result["test"] = evaluate(splits["test"].y, predict(model, *data["test"]), threshold)

    out_dir = ROOT / "results" / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{cfg.name}.json").write_text(json.dumps(result, indent=2))
    if verbose:
        v = result["val"]
        print(
            f"{cfg.name}: val AUROC {v['auroc']:.3f} | AUPRC {v['auprc']:.3f} | F1 {v['f1']:.3f} "
            f"| epoca {best_epoch} | {result['params']} parametri | {result['seconds']}s"
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    for f in fields(Config):
        parser.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    run(Config(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
