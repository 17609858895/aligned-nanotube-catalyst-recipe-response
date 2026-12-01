"""Shared data loading / feature definitions for the HACNT CVD project.

Source: Database.xlsx (Zenodo 13922366, CARCO, Li et al., Matter 2025).
Nothing here fits a model; it only derives design-structure keys.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Database.xlsx"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

RAW = ["temperature", "H2", "real_EtOH", "Ar", "red time", "growth time"]
DERIVED = ["pH2", "pEtOH", "pAr", "H/C", "int_red", "int_H", "int_C", "gro/red"]
ELEMENTS = ["Fe", "Co", "Ni", "Cu", "Ti", "Pt", "Ru"]
CATALYSTS = ["Fe", "TiPt", "FePt", "NiPt", "FeCo", "FeNi", "CoRu", "NiRu", "CuRu", "CoCu"]
# smallest positive score in the table; zeros are "below what SEM counting registers"
LOD = None


def load():
    df = pd.read_excel(DATA, sheet_name="Sheet1", dtype={"ID": str})
    # Dates are MMDD; 1114-1229 precede 0102-0115 (campaign crosses new year)
    df["day_key"] = np.where(df["Date"] >= 1000, df["Date"], df["Date"] + 10000)
    order = {d: i for i, d in enumerate(sorted(df["day_key"].unique()))}
    df["day_idx"] = df["day_key"].map(order)
    df["run_idx"] = np.arange(len(df))
    df["recipe"] = df[RAW].round(4).astype(str).agg("|".join, axis=1)
    df["recipe_id"] = df["recipe"].astype("category").cat.codes
    df["rc"] = df["recipe"] + "#" + df["Catalyst"]
    df["grow"] = (df["score"] > 0).astype(int)
    pos = df.loc[df["score"] > 0, "score"]
    df["lg"] = np.where(df["score"] > 0, np.log10(df["score"].clip(lower=pos.min())), np.nan)
    for el in ELEMENTS:
        df["el_" + el] = df["Catalyst"].str.contains(el).astype(int)
    df["bimetal"] = (df[["el_" + e for e in ELEMENTS]].sum(axis=1) > 1).astype(int)
    return df


def design(df, catalyst="onehot", derived=True, extra=()):
    cols = list(RAW) + (list(DERIVED) if derived else []) + list(extra)
    X = df[cols].copy()
    if catalyst == "onehot":
        X = pd.concat([X, pd.get_dummies(df["Catalyst"], prefix="cat").astype(float)], axis=1)
    elif catalyst == "element":
        X = pd.concat([X, df[["el_" + e for e in ELEMENTS]].astype(float)], axis=1)
    elif catalyst == "none":
        pass
    X.columns = [c.replace("/", "_").replace(" ", "_") for c in X.columns]
    return X
