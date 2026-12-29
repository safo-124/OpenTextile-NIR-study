"""Reading the SWIR hyperspectral cubes, one sample at a time.

The cubes are ENVI files (reflectance, float32, band-interleaved-by-line). They are read either from an unpacked
folder (data/SWIR-HSI/) or straight from data/SWIR-HSI.zip, so the 12.8 GB of raw cubes never has to be unpacked.
"""
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DATA_DIR

# The tables list sample_45-2-1 but the archive holds sample_45-1-2. The photo fits the label (blue), yet the published
# mean spectrum is not reproduced by that cube or by any other, so the sample is left out of cube-based work.
UNVERIFIED = ("sample_45-2-1",)

_DTYPES = {"4": "f4", "5": "f8", "12": "u2", "2": "i2"}


def parse_header(text: str) -> dict:
    fields = {k.strip().lower(): v.strip() for k, v in re.findall(r"^([^=\n{}]+)=\s*(\{[^}]*\}|[^\n]*)", text, re.M)}
    wl = np.array([float(v) for v in fields["wavelength"].strip("{} \n").split(",") if v.strip()])
    return {"lines": int(fields["lines"]), "samples": int(fields["samples"]), "bands": int(fields["bands"]),
            "interleave": fields["interleave"].lower(), "offset": int(fields.get("header offset", 0)),
            "dtype": ("<" if fields.get("byte order", "0") == "0" else ">") + _DTYPES[fields["data type"]],
            "wavelengths": wl}


class CubeStore:
    def __init__(self, data_dir: Path = DATA_DIR):
        self.folder, self.zip_path = Path(data_dir) / "SWIR-HSI", Path(data_dir) / "SWIR-HSI.zip"
        self.coords = pd.read_csv(DATA_DIR / "swir_mean_spectra_coordinates.csv", index_col=0, sep=";")

    def available(self) -> bool:
        return self.folder.is_dir() or self.zip_path.exists()

    def _read(self, name: str) -> bytes:
        if self.folder.is_dir():
            return (self.folder / name).read_bytes()
        with zipfile.ZipFile(self.zip_path) as z:
            return z.read(f"SWIR-HSI/{name}")

    def cube(self, label: str):
        """Return (reflectance as lines x samples x bands, wavelengths in nm)."""
        h = parse_header(self._read(f"{label}.hdr").decode())
        if h["interleave"] != "bil":
            raise ValueError(f"{label}: expected BIL interleave, got {h['interleave']}")
        a = np.frombuffer(self._read(f"{label}.dat"), dtype=h["dtype"], offset=h["offset"])
        return a.reshape(h["lines"], h["bands"], h["samples"]).transpose(0, 2, 1), h["wavelengths"]

    def roi(self, label: str):
        """The textile region the data authors averaged for their mean spectra."""
        cube, wl = self.cube(label)
        y0, y1, x0, x1 = self.coords.loc[label, ["y_start", "y_end", "x_start", "x_end"]].astype(int)
        return cube[y0:y1, x0:x1].copy(), wl  # copy, so the full cube can be freed
