"""Esperimenti sistematici: una riga di CSV per ogni addestramento.

Uso:
    python -m src.experiments --stage data --model gru
    python -m src.experiments --stage data --summary

I risultati si aggiungono a results/<stage>_<modello>.csv: se l'esecuzione si
interrompe, rilanciando il comando si riparte da dove era arrivata.
Tutte le metriche sono calcolate sul validation.
"""
import argparse

import pandas as pd

from src.data import ROOT, load_splits
from src.train import Config, run

BASE = {"gru": {"layers": 1}, "transformer": {"layers": 2}}

# Una sola modifica alla volta rispetto alla configurazione di base
DATA_VARIANTS = {
    "base": {},
    "imputazione=media": {"imputation": "mean"},
    "senza maschera": {"use_mask": 0},
    "scala=robusta": {"scaling": "robust"},
    "scala=minmax": {"scaling": "minmax"},
    "classi=pesi": {"imbalance": "weight"},
    "classi=focal": {"imbalance": "focal"},
    "classi=oversampling": {"imbalance": "oversample"},
}
STAGES = {"data": DATA_VARIANTS}
METRICS = ["auroc", "auprc", "f1", "precision", "recall"]


def run_stage(stage: str, model: str, repeats: int) -> None:
    path = ROOT / "results" / f"{stage}_{model}.csv"
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    done = {(r["variant"], r["repeat"]) for r in rows}

    for repeat in range(repeats):
        cache = {}  # evita di ripetere un preprocessing identico
        for variant, change in STAGES[stage].items():
            if (variant, repeat) in done:
                continue
            slug = "".join(c if c.isalnum() else "-" for c in variant)
            cfg = Config(**{
                "name": f"{stage}_{model}_{slug}_{repeat}", "model": model,
                "seed": repeat, "split_seed": repeat, **BASE[model], **change,
            })
            key = (cfg.window, cfg.imputation, cfg.scaling, cfg.use_mask)
            if key not in cache:
                cache[key] = load_splits(
                    cfg.window, cfg.split_seed, cfg.imputation, cfg.scaling, bool(cfg.use_mask)
                )
            result = run(cfg, cache[key], verbose=False)
            rows.append({
                "model": model, "variant": variant, "repeat": repeat,
                **{m: round(result["val"][m], 4) for m in METRICS},
                "best_epoch": result["best_epoch"], "seconds": result["seconds"],
            })
            pd.DataFrame(rows).to_csv(path, index=False)
            print(f"{model} {repeat} {variant}: AUPRC {result['val']['auprc']:.3f}", flush=True)


def summarize(stage: str) -> pd.DataFrame:
    """Media, deviazione e differenza dalla base a parita' di split e seed."""
    files = sorted((ROOT / "results").glob(f"{stage}_*.csv"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    table = []
    for model, group in df.groupby("model"):
        base = group[group["variant"] == "base"].set_index("repeat")["auprc"]
        for variant, g in group.groupby("variant", sort=False):
            diff = (g.set_index("repeat")["auprc"] - base).dropna()
            table.append({
                "model": model, "variant": variant, "n": len(g),
                "auroc": g["auroc"].mean(), "auprc": g["auprc"].mean(),
                "auprc_sd": g["auprc"].std(), "f1": g["f1"].mean(),
                "diff": diff.mean(), "diff_sd": diff.std(), "wins": int((diff > 0).sum()),
            })
    return pd.DataFrame(table).round(4)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=STAGES, default="data")
    parser.add_argument("--model", choices=BASE, default="gru")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.summary:
        print(summarize(args.stage).to_string(index=False))
    else:
        run_stage(args.stage, args.model, args.repeats)


if __name__ == "__main__":
    main()
