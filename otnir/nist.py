"""Loading the benchtop spectra of NIST's NIR-SORT dataset and matching them to the VTT camera's bands.

Data: Goodge et al. (2024), NIR-SORT version 2, NIST, doi:10.18434/mds2-3325. See data/README.md.
"""
import csv
import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DATA_DIR

NIST_DIR = DATA_DIR / "nist_nir_sort"
CACHE = DATA_DIR / "cache" / "nist_benchtop.npz"
FWHM = 12.0  # nm, spectral resolution of the VTT camera according to the data article
FILE = re.compile(r"([A-D]\d\d_(?:[a-ix]\d{3}){3}_\d\d_\d\d_)N_(\d\d)R\.csv", re.I)
UNLEARNED = ("Synthetic Polyamides", "Natural Polyamides", "Acrylic")


def match_bands(nm, R, centres, fwhm=FWHM):
    """Average reflectance R (rows x len(nm)) over a Gaussian band around each centre.

    The points of nm may be unevenly spaced: each one counts for the width it stands for. Bands that reach
    beyond the measured range (three standard deviations) come back as NaN.
    """
    order = np.argsort(nm)
    nm, R = np.asarray(nm, float)[order], np.atleast_2d(R)[:, order]
    s = fwhm / (2 * np.sqrt(2 * np.log(2)))
    W = np.exp(-0.5 * ((np.asarray(centres)[:, None] - nm) / s) ** 2) * np.gradient(nm)
    out = R @ (W / W.sum(axis=1, keepdims=True)).T
    out[:, (centres - 3 * s < nm[0]) | (centres + 3 * s > nm[-1])] = np.nan
    return out


def samples(folder: Path = NIST_DIR) -> pd.DataFrame:
    """One row per specimen, with fibre percentages and the test group of the plan."""
    t = pd.read_csv(folder / "SampleInformation.csv", dtype=str, encoding="utf-8-sig", keep_default_na=False)
    t.columns = [c.strip() for c in t.columns]
    t = t.apply(lambda c: c.str.strip()).set_index("Sample ID")
    fibres = {}
    for sid, r in t.iterrows():
        fibres[sid] = {}
        for i in (1, 2, 3):
            if r[f"Component {i}"] != "N/A":
                fibres[sid][r[f"Component {i}"]] = float(r[f"Component {i} %"])
    out = pd.DataFrame(fibres).T.fillna(0.0)
    assert np.allclose(out.sum(axis=1), 100), "fibre percentages do not add up to 100"
    group = np.where(out.reindex(columns=list(UNLEARNED), fill_value=0).sum(axis=1) > 0, "unlearned fibres",
                     np.where(out["Cotton"] + out["Polyester"] == 100, "cloth", "elastane or viscose"))
    out["group"] = np.where(t["Form Factor"] == "Fibers", "loose fibres", group)
    out["source"], out["form"] = t.index.str[0], t["Form Factor"]
    out["fabric"] = [f"{i[:16]} {f}" for i, f in zip(t.index, t["Form Factor"])]  # batches of one mix share a name
    out["colour"], out["dye"] = t["Visual Inspected Color"], t["Dye Type"]
    return out


def read_benchtop(folder: Path = NIST_DIR):
    """All benchtop reflectance files: (sample id, repeat, wavelengths in nm, reflectance as a fraction)."""
    ids, reps, rows, axis = [], [], [], None
    for z in sorted((folder / "Spectroscopy/NearInfrared/Benchtop_N/Reflectance").rglob("*.zip")):
        with zipfile.ZipFile(z) as f:
            for name in sorted(f.namelist()):
                hit = FILE.fullmatch(Path(name).name)
                if not hit:
                    continue
                a = np.array(list(csv.reader(io.TextIOWrapper(f.open(name), "utf-8"))), dtype=float)
                if axis is None:
                    axis = a[:, 0]
                assert np.allclose(a[:, 0], axis), f"different wavenumber axis in {name}"
                ids.append(hit[1]), reps.append(int(hit[2])), rows.append(a[:, 1] / 100)
    return np.array(ids), np.array(reps), 1e7 / axis, np.array(rows)


def load_repeats(centres, folder: Path = NIST_DIR, cache: Path = CACHE):
    """Sample id, repeat number and reflectance at the given band centres, one row per measurement."""
    if cache.exists():
        c = np.load(cache, allow_pickle=False)
        if np.array_equal(c["centres"], centres):
            return c["ids"], c["reps"], c["X"]
    ids, reps, nm, R = read_benchtop(folder)
    X = match_bands(nm, R, centres)
    cache.parent.mkdir(exist_ok=True)
    np.savez_compressed(cache, ids=ids, reps=reps, X=X, centres=centres)
    return ids, reps, X


def available(folder: Path = NIST_DIR) -> bool:
    return CACHE.exists() and (folder / "SampleInformation.csv").exists() or \
        any((folder / "Spectroscopy/NearInfrared/Benchtop_N/Reflectance").rglob("*.zip"))


def read_handheld(which, folder: Path = NIST_DIR):
    """Reflectance counts of handheld S or F (1550 to 1950 nm): sample ids, repeats, spectra. The files are not calibrated
    to a white reference, so only comparisons within one instrument make sense."""
    ids, reps, rows = [], [], []
    for z in sorted((folder / f"Spectroscopy/NearInfrared/Handheld_{which}/Reflectance").rglob("*.zip")):
        with zipfile.ZipFile(z) as f:
            for name in sorted(f.namelist()):
                hit = re.fullmatch(FILE.pattern.replace("N_", f"{which}_", 1), Path(name).name, re.I)
                if hit:
                    ids.append(hit[1]), reps.append(int(hit[2]))
                    rows.append(np.loadtxt(f.open(name), delimiter=",")[:, 1])
    return np.array(ids), np.array(reps), np.array(rows)


def humidity(folder: Path = NIST_DIR) -> pd.DataFrame:
    """Relative humidity (%) and date of the benchtop measurements, by the first three characters of the sample id."""
    t = pd.read_csv(folder / "Spectroscopy/NearInfrared/Benchtop_N/TestConditions_N.csv", encoding="utf-8-sig", skiprows=[1])
    g = t.groupby(t["Specimen ID"].str[:3])
    return pd.DataFrame({"rh": g["Relative Humidity Mean"].mean(), "day": g["Date"].agg(lambda d: d.mode()[0])})
