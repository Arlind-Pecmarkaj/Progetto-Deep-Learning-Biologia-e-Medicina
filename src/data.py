"""Dal formato lungo del dataset S2 a tensori pronti per i modelli.

La durata della registrazione e' correlata con il target: usarla, anche solo
attraverso la lunghezza della sequenza, sarebbe una fuga di informazione.
Per questo ogni paziente e' descritto dalla stessa finestra iniziale e la
coorte contiene solo chi e' ancora osservato al termine della finestra.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
CACHE_DIR = ROOT / "data" / "processed"

FIRST_HOUR = 2  # nel dataset nessuna misura precede la seconda ora

# Intervalli plausibili: i valori esterni sono trattati come mancanti
VALID_RANGE = {
    "Heart_Rate": (20, 300),
    "Oxygen_Saturation": (20, 100),
    "Temperature": (25, 45),
    "Systolic_Blood_Pressure": (20, 300),
    "Mean_Arterial_Pressure": (10, 250),
    "Diastolic_Blood_Pressure": (10, 200),
    "Respiratory_Rate": (1, 80),
    "End_Tidal_CO2": (5, 100),
    "Base_Excess": (-40, 40),
    "Bicarbonate": (1, 60),
    "Fraction_of_Inspired_Oxygen": (0.2, 1.0),
    "Blood_pH": (6.5, 8.0),
    "Partial_Pressure_of_CO2_Arterial": (5, 150),
    "Arterial_Oxygen_Saturation": (20, 100),
    "Aspartate_Aminotransferase": (1, 20000),
    "Blood_Urea_Nitrogen": (1, 300),
    "Alkaline_Phosphatase": (1, 5000),
    "Calcium": (1, 20),
    "Chloride": (50, 160),
    "Creatinine": (0.1, 50),
    "Direct_Bilirubin": (0.01, 50),
    "Glucose": (10, 1500),
    "Lactate": (0.1, 40),
    "Magnesium": (0.2, 10),
    "Phosphate": (0.1, 20),
    "Potassium": (1, 12),
    "Total_Bilirubin": (0.1, 60),
    "Troponin_I": (0.0, 500),
    "Hematocrit": (5, 75),
    "Hemoglobin": (2, 25),
    "Partial_Thromboplastin_Time": (10, 250),
    "White_Blood_Cell_Count": (0.1, 500),
    "Fibrinogen": (10, 2000),
    "Platelet_Count": (1, 2500),
}
FEATURES = list(VALID_RANGE)

# Distribuzioni con lunga coda a destra: si applica log(1 + x)
LOG_FEATURES = [
    "Aspartate_Aminotransferase", "Blood_Urea_Nitrogen", "Alkaline_Phosphatase",
    "Creatinine", "Direct_Bilirubin", "Glucose", "Lactate", "Total_Bilirubin",
    "Troponin_I", "Partial_Thromboplastin_Time", "White_Blood_Cell_Count",
    "Fibrinogen", "Platelet_Count",
]


def build_grid(window: int) -> dict:
    """Griglia [pazienti, ore, variabili] con NaN dove manca la misura."""
    cache = CACHE_DIR / f"grid_{window}h.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as f:
            return dict(f)

    long = pd.read_parquet(
        RAW_DIR / "data.parquet",
        columns=["patient_id", "lab_test", "measured_value", "hour_since_admission"],
    )
    target = pd.read_parquet(RAW_DIR / "target.parquet").set_index("patient_id")

    # Coorte: pazienti ancora osservati quando la finestra si chiude
    last_hour = long.groupby("patient_id")["hour_since_admission"].max()
    cohort = np.sort(last_hour.index[last_hour >= window].to_numpy(dtype=str))
    target = target.loc[cohort]

    long = long[long["hour_since_admission"] < window]
    p = pd.Index(cohort).get_indexer(long["patient_id"])
    f = pd.Index(FEATURES).get_indexer(long["lab_test"])
    t = long["hour_since_admission"].to_numpy() - FIRST_HOUR
    v = long["measured_value"].to_numpy(dtype=np.float64)
    if (f < 0).any() or (t < 0).any():
        raise ValueError("Variabile o ora non prevista nel dataset")

    # FiO2: a volte espressa in percentuale invece che come frazione
    percent = (f == FEATURES.index("Fraction_of_Inspired_Oxygen")) & (v >= 20) & (v <= 100)
    v = np.where(percent, v / 100, v)

    low, high = np.array([VALID_RANGE[name] for name in FEATURES], dtype=float).T
    ok = (p >= 0) & (v >= low[f]) & (v <= high[f])

    x = np.full((len(cohort), window - FIRST_HOUR, len(FEATURES)), np.nan, dtype=np.float32)
    x[p[ok], t[ok], f[ok]] = v[ok]

    grid = {
        "x": x,
        "static": np.column_stack(
            [target["age"].to_numpy(), (target["gender"] == "M").to_numpy()]
        ).astype(np.float32),
        "y": target["infection"].to_numpy(dtype=np.int64),
        "patient_id": cohort,
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **grid)
    return grid


def forward_fill(x: np.ndarray) -> np.ndarray:
    """Propaga in avanti l'ultima misura nota (asse 1 = tempo)."""
    x = x.copy()
    for t in range(1, x.shape[1]):
        gap = np.isnan(x[:, t])
        x[:, t][gap] = x[:, t - 1][gap]
    return x


def hours_since_last(observed: np.ndarray) -> np.ndarray:
    """Tempo dall'ultima misura, in [0, 1]; vale 1 se non c'e' mai stata."""
    steps = observed.shape[1]
    delta = np.full(observed.shape, steps, dtype=np.float32)
    delta[:, 0][observed[:, 0]] = 0
    for t in range(1, steps):
        delta[:, t] = np.where(observed[:, t], 0, np.minimum(delta[:, t - 1] + 1, steps))
    return delta / steps


@dataclass
class Split:
    x: np.ndarray       # [N, T, C]
    static: np.ndarray  # [N, 2]
    y: np.ndarray       # [N]


def split_indices(y: np.ndarray, split_seed: int = 0) -> tuple:
    """Training, validation e test (70/15/15), stratificati.

    Il test e' sempre lo stesso: `split_seed` rimescola solo training e
    validation, cosi' le scelte non vedono mai i pazienti del test.
    """
    idx = np.arange(len(y))
    train, rest = train_test_split(idx, test_size=0.30, stratify=y, random_state=0)
    val, test = train_test_split(rest, test_size=0.50, stratify=y[rest], random_state=0)
    if split_seed != 0:
        pool = np.sort(np.concatenate([train, val]))
        train, val = train_test_split(
            pool, test_size=len(val), stratify=y[pool], random_state=split_seed
        )
    return train, val, test


def load_splits(
    window: int = 12,
    split_seed: int = 0,
    imputation: str = "ffill",   # "ffill" | "mean"
    scaling: str = "standard",   # "standard" | "robust" | "minmax"
    use_mask: bool = True,
) -> dict:
    """Split 70/15/15 stratificato; statistiche stimate sul solo training.

    Canali: valori, e se `use_mask` anche maschera di osservazione e tempo
    dall'ultima misura.
    """
    grid = build_grid(window)
    x, static, y = grid["x"].copy(), grid["static"].copy(), grid["y"]

    train, val, test = split_indices(y, split_seed)

    log_idx = [FEATURES.index(name) for name in LOG_FEATURES]
    x[..., log_idx] = np.log1p(x[..., log_idx])

    obs = x[train].reshape(-1, x.shape[-1])
    if scaling == "standard":
        center, scale = np.nanmean(obs, axis=0), np.nanstd(obs, axis=0)
    elif scaling == "robust":
        q1, center, q3 = np.nanpercentile(obs, [25, 50, 75], axis=0)
        scale = q3 - q1
    elif scaling == "minmax":
        center = np.nanmin(obs, axis=0)
        scale = np.nanmax(obs, axis=0) - center
    else:
        raise ValueError(f"scaling non valido: {scaling}")
    x = (x - center) / np.where(scale > 0, scale, 1)
    fill = np.nanmean(x[train].reshape(-1, x.shape[-1]), axis=0)

    observed = ~np.isnan(x)
    if imputation == "ffill":
        x = forward_fill(x)
    elif imputation != "mean":
        raise ValueError(f"imputazione non valida: {imputation}")
    x = np.where(np.isnan(x), fill, x)
    x = np.clip(x, -10, 10).astype(np.float32)

    if use_mask:
        x = np.concatenate([x, observed.astype(np.float32), hours_since_last(observed)], axis=-1)

    static[:, 0] = (static[:, 0] - static[train, 0].mean()) / static[train, 0].std()
    return {
        name: Split(x[i], static[i], y[i])
        for name, i in {"train": train, "val": val, "test": test}.items()
    }
