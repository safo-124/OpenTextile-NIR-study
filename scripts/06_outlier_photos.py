"""Step 6: photo sheet of the 11 outliers and three clean references.

Needs the photographs from RGB.zip (Zenodo record) in data/RGB/ or ./RGB/.
The crop is the region of interest given in the dataset's example script (same for every photo).
"""
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from _common import ROOT, RESULTS

from otnir.data import NATURAL, load

ROI = (675, 564, 1278, 1180)  # x0, y0, x1, y1 from example_file_reading.py
ORDER = ["sample_34-1", "sample_25-1", "sample_9-1", "sample_28-1", "sample_66-1", "sample_13-1",
         "sample_61-1", "sample_12-1", "sample_14-1", "sample_49-1", "sample_60-1",
         "sample_42-1", "sample_48-1", "sample_21-1"]  # last three: clean references

rgb_dir = next((d for d in (ROOT / "data" / "RGB", ROOT / "RGB") if d.exists()), None)
if rgb_dir is None:
    print("RGB photos not found, skipping the photo sheet (unzip RGB.zip into data/RGB/ to make it)")
    raise SystemExit(0)

ds = load()
fib = ds.fibres.set_index(ds.labels)
s4 = json.loads((RESULTS / "04_outliers_and_errors.json").read_text())
pred = dict(zip(s4["a_clean_model_on_outliers"]["labels"], s4["a_clean_model_on_outliers"]["pred"]))
flag = {o["label"]: o["flagged"] for o in s4["c_spectral_flags"]["per_outlier"]}


def font(bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for base in ("/usr/share/fonts/truetype/dejavu/", "C:/Windows/Fonts/", ""):
        try:
            return ImageFont.truetype(base + (name if base != "C:/Windows/Fonts/" else ("arialbd.ttf" if bold else "arial.ttf")), 13)
        except OSError:
            continue
    return ImageFont.load_default()


tile, pad, txt, cols = 300, 8, 58, 5
rows = int(np.ceil(len(ORDER) / cols))
sheet = Image.new("RGB", (cols * (tile + pad) + pad, rows * (tile + txt + pad) + pad), "white")
d, f, fb = ImageDraw.Draw(sheet), font(), font(True)
for i, lab in enumerate(ORDER):
    roi = Image.open(rgb_dir / f"{lab}.jpg").convert("RGB").crop(ROI).resize((tile, tile))
    x, y = pad + (i % cols) * (tile + pad), pad + (i // cols) * (tile + txt + pad)
    sheet.paste(roi, (x, y))
    row = fib.loc[lab]
    nat = row[NATURAL].sum()
    comp = ", ".join(f"{c.replace(' [%]', '')} {v:.0f}" for c, v in row.items() if v > 0)
    short = lab.replace("sample_", "")
    if lab in pred:
        head = f"{short}  outlier, spectrum {'unusual' if flag[lab] else 'ordinary'}"
        sub = f"label {nat:.0f}% natural, predicted {pred[lab]:.0f}%"
    else:
        head, sub = f"{short}  clean reference", f"label {nat:.0f}% natural"
    d.text((x, y + tile + 4), head, fill="#191919", font=fb)
    d.text((x, y + tile + 21), sub, fill="#666666", font=f)
    d.text((x, y + tile + 38), comp[:44], fill="#666666", font=f)
sheet.save(RESULTS / "fig6_outlier_photos.jpg", quality=88)
print("photo sheet written")
