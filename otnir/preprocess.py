"""Spectral preprocessing, in the order used by the OpenTextile-NIR data article:
absorbance -> Savitzky-Golay filter -> wavelength range -> SNV.

Every step works on one spectrum at a time, so preprocessing cannot leak information
between training and test samples.
"""
from dataclasses import dataclass

import numpy as np
from scipy.signal import savgol_filter


def snv(A: np.ndarray) -> np.ndarray:
    """Standard normal variate: centre and scale each spectrum on its own."""
    return (A - A.mean(axis=1, keepdims=True)) / A.std(axis=1, keepdims=True)


@dataclass(frozen=True)
class Prep:
    absorbance: bool = True        # log10(1/R)
    window: int = 9                # Savitzky-Golay window in bands; 0 = no filter
    deriv: int = 0                 # Savitzky-Golay derivative order (0 = smoothing only)
    band: tuple = (1411.0, 2536.0) # wavelength range kept, nm
    snv: bool = True

    def apply(self, X: np.ndarray, wl: np.ndarray) -> np.ndarray:
        A = np.log10(1.0 / X) if self.absorbance else X.astype(float).copy()
        if self.window:
            A = savgol_filter(A, self.window, 2, deriv=self.deriv, axis=1)
        A = A[:, self.mask(wl)]
        return snv(A) if self.snv else A

    def mask(self, wl: np.ndarray) -> np.ndarray:
        return (wl >= self.band[0]) & (wl <= self.band[1])

    def name(self) -> str:
        sg = f"SG{self.window}" + (f"-d{self.deriv}" if self.deriv else "") if self.window else "noSG"
        return f"{'A' if self.absorbance else 'R'}/{sg}/{self.band[0]:.0f}-{self.band[1]:.0f}nm/{'SNV' if self.snv else 'noSNV'}"


ARTICLE = Prep()  # the data article's chain
RAW = Prep(absorbance=False, window=0, band=(0.0, 1e9), snv=False)
