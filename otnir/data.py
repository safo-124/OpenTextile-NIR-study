"""Loading the OpenTextile-NIR mean spectra and fibre labels.

Data: Sormunen, Mahlamaki, Makela and Makela (2026), OpenTextile-NIR, Zenodo
doi:10.5281/zenodo.18269172, CC BY 4.0. Put the CSV files in ./data (see data/README.md).
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
NATURAL = ["Cotton [%]", "Wool [%]", "Lyocell [%]"]  # grouping used in the data article's PLS example


@dataclass
class Dataset:
    X: np.ndarray            # reflectance, samples x bands
    wavelengths: np.ndarray  # nm
    fibres: pd.DataFrame     # fibre percentages, missing = 0
    meta: pd.DataFrame       # flag, colour, texture
    labels: np.ndarray       # sample names

    def target(self, name: str) -> np.ndarray:
        if name == "natural":
            return self.fibres[NATURAL].sum(axis=1).to_numpy()
        return self.fibres[f"{name.capitalize()} [%]"].to_numpy()

    def subset(self, mask: np.ndarray) -> "Dataset":
        return Dataset(self.X[mask], self.wavelengths, self.fibres[mask], self.meta[mask], self.labels[mask])


def load(data_dir: Path = DATA_DIR) -> Dataset:
    spectra = pd.read_csv(data_dir / "swir_mean_spectra.csv", index_col=0, sep=";")
    truth = pd.read_csv(data_dir / "ground_truth_final.csv", index_col=0, sep=";").loc[spectra.index]
    fibre_cols = [c for c in truth.columns if c.endswith("[%]")]
    meta = truth[["Unknown or outlier?", "Color", "Texture"]].rename(columns={"Unknown or outlier?": "flag"})
    return Dataset(
        X=spectra.to_numpy(dtype=float),
        wavelengths=spectra.columns.astype(float).to_numpy(),
        fibres=truth[fibre_cols].fillna(0.0),
        meta=meta,
        labels=spectra.index.to_numpy(),
    )


def clean_mask(ds: Dataset) -> np.ndarray:
    """Samples the data authors did not flag as outlier or unknown composition."""
    return ds.meta["flag"].isna().to_numpy()
