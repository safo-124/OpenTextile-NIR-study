# Fibre content from NIR hyperspectral data: a reproduction and an honest re-evaluation

Emmanuel Safo, December 2026

**Can a near-infrared camera tell how much natural fibre a textile contains, and how far can the answer be trusted?**

![Fibre maps of 56 textiles](results/fig10_fibre_maps.png)

*Each square is one textile, coloured by the natural fibre content predicted at every point. The numbers are the label and the mean prediction.*

## The project in short

Textiles have to be sorted by fibre before they can be recycled, and labels can be missing or wrong. Different fibres absorb near-infrared
light at different wavelengths, so a camera that records many wavelengths can estimate what a fabric is made of without touching it.

This project uses **OpenTextile-NIR**, VTT's open dataset of shortwave-infrared (SWIR) hyperspectral images of 71 post-industrial textile
samples (Sormunen et al., *Data in Brief*, 2026). It first reproduces the published result, then tests how well that result holds up when the
conditions change: stricter testing, more camera noise, fewer wavelengths, unusual fabrics and another laboratory's instrument.

The main findings:

* **The published result can be reproduced.** The error is 5.2 percentage points here and 5.18 in the article. It stays at about 5.5 under stricter testing.
* **The camera is not the bottleneck.** Eight times the noise costs less than 0.2 points once 256 pixels are averaged, and 15 wide wavelength bands work as well as 203.
* **Unusual fabrics are the harder problem.** The 11 samples that the article set aside are off by 32 points on average, and a check of the spectra catches only 6 of them.
* **The model transfers only partly.** On textiles measured by NIST in the United States the error grows from 4.8 to about 12 points. Adding a few
  local reference fabrics to the training data typically brings it down to between 5 and 7 on cloth.

**Contents:** [Design of the study](#design-of-the-study) · [Results at a glance](#results-at-a-glance) · [Results in detail](#1-reproducing-the-article) ·
[Another laboratory](#12-another-laboratory-another-instrument) · [Next steps](#next-steps) · [What is in the repository](#what-is-in-the-repository) ·
[Run it](#run-it) · [Data and credit](#data-and-credit)

## Design of the study

### From image to fibre content

```mermaid
flowchart LR
    A["Image cube<br/>288 bands,<br/>953 to 2548 nm"] --> B["Mean spectrum<br/>of the textile"]
    B --> C["Absorbance"]
    C --> D["Savitzky-Golay<br/>smoothing"]
    D --> E["Keep 1411<br/>to 2536 nm"]
    E --> F["SNV: remove<br/>brightness<br/>differences"]
    F --> G["PLS regression"]
    G --> H["Natural fibre<br/>content (%)"]
    F --> I["T² and Q check:<br/>does it look like<br/>the training data?"]
    I --> J["Answer, or send to<br/>manual sorting"]
```

This is the article's own chain, plus the check at the end. The model is kept simple on purpose. With only 57 clean textiles, a larger one could easily
learn the samples instead of the fibres. *Natural fibre* means cotton, wool and lyocell together, as in the article. Errors are given as RMSE unless noted: the typical
size of a miss in percentage points, with large misses counting extra.

### One question at a time

| Question | What is changed or compared | Section |
| --- | --- | --- |
| Can the article's result be reproduced? | Nothing: same data, same chain | [1](#1-reproducing-the-article) |
| How large is the error when no choice has seen the test sample? | Model settings chosen inside each training fold | [2](#2-nested-cross-validation) |
| Which preprocessing choices matter? | Full factorial: 2 × 3 × 2 × 2 = 24 combinations, with samples as blocks | [3](#3-preprocessing-as-a-designed-experiment) |
| What happens with unusual samples? | 57 clean samples against the 11 set aside, with and without a reject option | [4](#4-the-11-outliers) to [6](#6-a-reject-option-for-a-sorting-line) |
| How much camera noise is acceptable? | Pixels averaged (4 levels) × noise (4 levels) × noise type (2) × stripe removal (2) | [7](#7-checking-the-images-against-the-published-table) to [9](#9-how-much-camera-noise-can-the-prediction-take) |
| How few wavelength bands are enough? | From 2 to 288 bands, equal or chosen, in three wavelength ranges | [10](#10-how-few-wavelength-bands-are-enough) |
| Where in the fabric, and how certain? | A prediction, a 90 % interval and a warning for every 4 × 4 pixel block | [11](#11-fibre-maps-with-uncertainty) |
| Does it work in another laboratory? | The same model on 155 NIST specimens, with pass marks set beforehand | [12](#12-another-laboratory-another-instrument) |

### Rules that keep the tests fair

* **A textile is never tested by a model that has seen it.** All pixels and patches of one textile are held out together.
* **Settings come from the article or are chosen on the training textiles only.** Two things soften this. The article picked its settings on these same samples, which
  flatters the error by about 0.25 points (section 2). The maps in section 11 use the 15-band layout that did well on the same textiles in section 10.
* **Preprocessing works on one spectrum at a time,** so nothing leaks between training and test samples. A test checks this.
* **Exploration is labelled as such.** For the NIST test, the groups, measures and pass marks were [written down](results/18_nist_test_plan.md) before any prediction. The search for causes came afterwards.
* **Limits are stated with the results.** Sections 9 to 12 each end with what the experiment cannot show.

## Results at a glance

| Question | Result |
| --- | --- |
| Reproduction of the article (PLS, 4 components, leave-one-out, 57 clean samples) | RMSE **5.20 %**, R² 0.9655 (published: 5.18 %, 0.9657) |
| Same chain, number of components chosen inside each training fold (nested CV) | RMSE **5.45 %**, R² 0.962 |
| Best of 24 preprocessing chains, also chosen inside each fold | RMSE 5.52 %: searching more options did not help |
| Preprocessing factor that matters most | **SNV** (mean absolute error 4.96 % with, 5.91 % without; p < 0.001) |
| Cotton alone / polyester alone (nested CV) | RMSE 10.4 % / 7.2 % |
| The 11 flagged outliers, predicted by the clean-data model | mean absolute error 32 % (11 to 84 %) |
| Outliers that look unusual in the spectra themselves (T² or Q above the 95 % limit) | **6 of 11** (5 of 57 clean samples) |
| All 68 known-composition samples, outlier rule applied to training folds only | RMSE 14.4 %, R² 0.735 |
| Reject option: answer only when the spectrum looks like the training data (95 % limit) | 84 % of samples answered, RMSE 10.3 % on them (15.9 % with no reject option) |
| Published mean spectra reproduced from the image cubes | 70 of 71; `sample_45-2-1` does not match any cube |
| Eight times the camera noise (56 clean samples) | RMSE 5.6 to 7.6 % from single pixels, 4.96 to 5.13 % from 256 averaged pixels |
| 15 wide bands instead of 203 (1411 to 2536 nm, 56 clean samples) | RMSE **5.00 %** against 5.45 %: no loss |
| 15 bands, eight times the noise, 256 averaged pixels | RMSE 5.21 % |
| Fibre maps: 90 % interval, about ± 8 points | covers the label of 50 of 56 clean textiles (89 %) |
| Drift of the prediction across the camera's line | 2.6 points, and none along the scan |
| VTT-trained model on 61 cotton/polyester fabrics measured by NIST | RMSE **12.2 points** (4.8 on VTT's own); 7.5 without two sulphur-black cottons |
| The same model on 61 loose-fibre specimens mixed by NIST | RMSE **12.1 points**, reading 10.6 too high on average |

## 1. Reproducing the article

The article's chain is: reflectance to absorbance, Savitzky-Golay filter (order 2, window 9), 1411 to 2536 nm,
SNV, then PLS regression, validated by leave-one-out on the samples not flagged as outliers or of unknown composition.
The target is natural fibre content, the sum of cotton, wool and lyocell.

Running that chain on the 57 clean samples gives RMSE 5.20 % and R² 0.9655 with 4 components, against 5.18 % and 0.9657
in the article. The largest absolute error is 13.0 % (published 12.4 %). The small gap is most likely in filter edge
handling or the exact band limits. `scripts/01_reproduce_baseline.py`; also checked in `tests/test_core.py`.

![Mean spectra](results/fig1_spectra.png)

## 2. Nested cross-validation

The article chose 4 components by looking at the same leave-one-out errors it reports. In nested cross-validation the
outer loop still leaves one sample out, but the number of components (and, in one setting, the preprocessing) is chosen
by 5-fold cross-validation on the training samples only.

| Target | Article chain, PLS | Article chain, ridge | 24 chains, PLS, chain chosen inside |
| --- | --- | --- | --- |
| Natural fibre (%) | **5.45** | 6.85 | 5.52 |
| Cotton (%) | 10.38 | 10.24 | 9.92 |
| Polyester (%) | 7.17 | 7.11 | 8.39 |

RMSE in percentage points, 57 clean samples. Choosing inside the folds costs about 0.25 points on natural fibre
content, so the article's number holds up well. With only 57 samples, letting the search pick among 24 chains adds more
variance than it removes. Cotton on its own is much harder than natural fibre as a group, which is consistent with
lyocell (regenerated cellulose) looking like cotton in the spectra. `scripts/02_nested_cv.py`

![Predicted against label](results/fig2_predicted_vs_label.png)

## 3. Preprocessing as a designed experiment

A full factorial of 2 × 3 × 2 × 2 = 24 runs: absorbance (no / yes), Savitzky-Golay derivative (none / first / second),
wavelength range (full 953 to 2548 nm / the article's 1411 to 2536 nm) and SNV (no / yes). The response is each
sample's absolute error under nested cross-validation. Samples are blocks, and the model holds the main effects and all
two-factor interactions (type II ANOVA). `scripts/03_preprocessing_experiment.py`

| Term | F | p |
| --- | --- | --- |
| SNV | 29.1 | < 0.001 |
| Absorbance × SNV | 17.5 | < 0.001 |
| Derivative × SNV | 5.5 | 0.004 |
| Absorbance, derivative, wavelength range, other interactions | ≤ 2.2 | ≥ 0.14 |

SNV is the one choice that clearly matters on its own. It helps most on reflectance spectra (mean RMSE over the runs
8.54 % without, 5.92 % with) and makes no difference on average for absorbance spectra (6.52 % against 6.54 %), but the
best absorbance run still uses it. It helps least alongside a first derivative. The article's chain is the best of the
24 runs. The 24 runs reuse the same samples, so the p-values describe
this dataset rather than a population.

![Preprocessing experiment](results/fig3_preprocessing_experiment.png)

## 4. The 11 outliers

The article flags a sample as an outlier when its PLS error exceeds three standard deviations of all errors, repeated
three times. That is a clear way to describe the relationship in clean data. A sorting line cannot remove samples after
the fact, though, so this section looks at the outliers directly. `scripts/04_outliers_and_errors.py`

* **The clean-data model gets them badly wrong:** mean absolute error 32 %, from 11 % to 84 %.
* **Six of the 11 look unusual in the spectra alone.** Their Hotelling T² or Q residual under the clean-data PLS model
  is above the 95th percentile of clean samples. These include both samples that contain wool (no clean sample does, so
  wool is outside what the model has seen) and a black, very glossy polyester (labelled 0 % natural, predicted 84 %).
  A spectral check like this could route such items to manual sorting instead of trusting a number.
* **Five look like ordinary spectra** (samples 12, 14, 49, 60 and 61) yet disagree with their labels by about 15 to 47 points.
  The article notes that the compositions come from manufacturers and were not chemically verified, so these five are
  the first candidates for a laboratory check of the labels.
* **An operational estimate:** holding out each of the 68 known-composition samples in turn, running the outlier rule
  on the training samples only and then predicting the held-out sample gives RMSE 14.4 % over all 68. The rule removes
  about 12 training samples per fold and catches 87 % of the flagged outliers on average.
* **Dark colour alone is not the problem:** among clean samples, mean reflectance and absolute error are unrelated
  (Spearman ρ = 0.03). The outliers are somewhat darker on average (median reflectance 0.49 against 0.57, p = 0.047).

![Outlier check](results/fig5_outlier_check.png)

The regression coefficients of the 4-component model are largest around 1480, 1940 and 2440 nm (positive) and around
1730 and 2280 nm (negative). Matching these to published NIR band assignments for cellulose and polyester is a natural
next step.

![Coefficients](results/fig4_coefficients.png)

## 5. Photographs of the outliers

The dataset includes a photograph of every sample. The sheet below shows the analysed region of the 11 outliers and of
three clean samples for comparison (`scripts/06_outlier_photos.py`).

![Outlier photographs](results/fig6_outlier_photos.jpg)

## 6. A reject option for a sorting line

A sorting line cannot remove awkward samples after the fact, but it can decline to give a number. Here the model is
trained on the curated clean samples and then sees all 68 known-composition samples, each clean one left out of its own
model. A sample is answered only when its Hotelling T² and Q residual both fall below a percentile of the training
samples' own values (`scripts/07_reject_option.py`).

| Limit (percentile) | Samples answered | RMSE on answered | Outliers answered | RMSE on answered clean samples |
| --- | --- | --- | --- | --- |
| 80 % | 45 of 68 (66 %) | 11.2 % | 5 of 11 | 5.1 % |
| 90 % | 54 of 68 (79 %) | 10.5 % | 5 of 11 | 5.3 % |
| 95 % | 57 of 68 (84 %) | 10.3 % | 5 of 11 | 5.3 % |
| No reject option | 68 of 68 | 15.9 % | 11 of 11 | 5.2 % |

At the 95 % limit the check removes all six spectrally unusual outliers and five clean samples (16, 18, 19, 47 and 62;
three of them contain fibres that are rare in the training data: modacrylic, polyacrylic or viscose), and cuts the error on what is answered from 15.9 % to
10.3 %. The five outliers that still get through are exactly the five with ordinary spectra (12, 14, 49, 60 and 61).
No spectral check can catch them, which is why verifying their labels is the most useful next measurement.

## 7. Checking the images against the published table

The region of every image cube was averaged again and compared with the published mean spectrum
(`scripts/08_noise.py`). For 70 of the 71 samples the two agree to within 0.000001 reflectance.

The exception is **`sample_45-2-1`**. The tables use that name, while the archive holds `sample_45-1-2` instead. The
photograph under that name shows a blue fabric, as the label says, but the published spectrum differs from the cube's by up to 0.19
reflectance and is not reproduced by any other cube at the same coordinates. The label is 35 % natural fibre. A model trained on the other
56 clean samples predicts 22 % from the published spectrum and 39 % from the archived cube, which suggests that the
published spectrum is the one at fault. That is one sample and not proof.

It is one of the 57 clean samples and has the largest error of them all in section 1. Leaving it out changes the reproduction
from RMSE 5.20 % to 4.97 % and R² from 0.9655 to 0.9690. Sections 1 to 6 keep it, to stay comparable with the article.
The image work below leaves it out.

## 8. How noisy are the images?

Noise is estimated by predicting each band from the other bands across all pixels of a textile and keeping what cannot be
predicted. The two nearest bands on each side are left out, because neighbouring bands share noise. Known noise added
to three real cubes was recovered to within 3 to 8 % (median over bands). The method reads high, by up to about 40 % in
simulations, in bands that are much cleaner than the rest. Values are medians over 70 samples.

| Quantity | Result |
| --- | --- |
| Noise of one pixel | 0.22 % reflectance, signal-to-noise ratio about 250 |
| Signal-to-noise ratio above 2500 nm | about 22 |
| Pixel-to-pixel spread of the fabric, relative to noise | 7 times larger |
| Noise left after averaging 1,024 pixels | 8.0 %, against 3.1 % if pixels were independent |
| Correlation of the noise's column pattern between different textiles | 0.90 |

The last two rows belong together. Averaging removes less noise than expected partly because each sensor column carries a
small error that repeats in every image, so it comes from the camera or its calibration and not from the fabric.

![Noise in the images](results/fig7_noise.png)

## 9. How much camera noise can the prediction take?

Noise was added to the images to imitate a faster or cheaper camera, and the article's chain (4 components) was trained and tested
again under each condition (`scripts/09_patches.py`, `scripts/10_noise_experiment.py`). Each of 56 clean textiles gives 24 random
square patches. All patches of a textile are held out together. The factors are:

* **pixels averaged:** 1, 16, 256 or 4,096;
* **noise level:** as recorded, or 2, 4 or 8 times that;
* **noise structure:** *simple random* (unrelated between pixels, columns and bands) or *recorded* (the noise residual of
  another textile, taken at the same sensor columns), with the same variance per pixel and band;
* **stripe removal:** off or on. The column pattern is learned from the other samples only and scaled with the square root of
  the reflectance. It removes 90 % of a new sample's column variance (median) and makes no sample worse.

| Pixels averaged | RMSE, noise as recorded | RMSE, recorded noise × 8 | with stripes removed |
| --- | --- | --- | --- |
| 1 | 5.59 | 7.59 | 7.59 |
| 16 | 5.16 | 5.53 | 5.44 |
| 256 | 4.96 | 5.13 | 5.03 |
| 4,096 | 4.97 | 5.04 | 4.97 |

![Noise experiment](results/fig8_noise_experiment.png)

* **Camera noise is not what limits this prediction.** With 256 pixels or more, eight times the noise costs less than 0.2
  points. An error of about 5 points remains however many pixels are averaged. It differs between textiles and not within them, so better
  labels and more samples should help more than a better camera.
* **Simple random noise is a misleading shortcut once pixels are averaged.** For single pixels both structures add the same
  spread to the predictions within a textile (3.0 points at × 8). With 256 pixels the recorded noise adds 3.4 times as much as
  the random noise, and with 4,096 pixels about 10 times, because part of it does not average out.
* **Stripe removal helps little at the recorded noise level** (RMSE changes by about 0.01). At × 8 with 256 pixels it lowers RMSE
  by 0.10 (95 % interval 0.03 to 0.17). It does nothing useful for single pixels.

Limits: this is a simulation on recorded images, not a new measurement. The recorded residual may still hold some fine fabric
structure, so the gap between the two noise types is an upper estimate of the camera's part. The added noise scales every
component alike, which a real change of exposure may not do. Intervals are a bootstrap over textiles, with three choices of
noise donor per condition.

## 10. How few wavelength bands are enough?

A camera with fewer bands is simpler and faster. Neighbouring bands were averaged in reflectance, as a wider filter would do,
and the whole model was fitted again (`scripts/12_bands.py`). The test is leave-one-textile-out on 56 clean textiles, and the
number of PLS components and any choice of bands are made on the training textiles only. A layout counts as good enough if
its RMSE is less than 1 point above that of all 203 bands, at the upper end of the 95 % interval.

| Layout | RMSE | Difference from all bands (95 % interval) |
| --- | --- | --- |
| 1411 to 2536 nm, all 203 bands | 5.45 | |
| 25 equal bands of 45 nm | 5.08 | −0.38 (−0.85 to 0.02) |
| **15 equal bands of 75 nm** | **5.00** | −0.45 (−0.99 to 0.09) |
| 10 equal bands of 112 nm | 5.80 | 0.34 (−0.45 to 1.24) |
| 8 equal bands of 141 nm | 5.01 | −0.44 (−1.04 to 0.13) |
| 5 equal bands of 225 nm | 5.68 | 0.22 (−1.04 to 1.51) |
| 4 equal bands of 282 nm | 10.21 | 4.75 (2.63 to 7.18) |

![Band reduction](results/fig9_bands.png)

* **Fifteen wide bands are enough.** The result does not hinge on that exact number: any count from 11 to 20 gives 4.80 to 5.08 %, and
  moving the edges of the 15 bands by up to 30 nm either way gives 4.86 to 5.04 % (`scripts/15_band_robustness.py`).
  Between 10 and 5 bands the error varies by up to a point with the count, and with 4 bands the prediction breaks down.
* **Wide bands also resist noise** (`scripts/13_bands_and_noise.py`). With eight times the camera noise, 15 bands give 6.47 % from
  single pixels against 7.49 % for all bands (difference −1.02, interval −1.48 to −0.57). From 256 averaged pixels they give 5.21 %.
* **The range matters more than the number of bands.** Standard InGaAs cameras stop near 1700 nm and cost less. With equal bands that
  range gives 7.8 to 9.6 % with 8 to 25 bands if only brightness is removed, and 10.5 to 12.9 % with SNV. Choosing 8 to
  12 bands of 22 nm by forward selection brings it to 5.9 to 6.6 %, but that is fragile: with eight times the noise it rises
  to 8.2 to 8.5 % even from 256 pixels.
* **Which bands?** Forward selection over the full range puts a band near 1500 nm and one near 1830 nm among its first six in 93 %
  of folds. In the InGaAs range the pair 1487 and 1687 nm is always among them and gives 7.6 % on its own.

Limits: the 56 textiles are few, and the layouts are compared on the same textiles, so small differences between them mean little. The noise is that of the
camera used here. A real InGaAs camera has its own noise, probably lower, and a wider filter also collects more light, which this
simulation does not credit.

## 11. Fibre maps with uncertainty

Each textile is mapped with the 15 bands of section 10, one prediction per 4 × 4 pixel block (`scripts/16_maps.py`). A clean textile
is mapped by a model trained on the other 55, outliers and unknown textiles by a model trained on all 56. Each prediction
has a 90 % interval, scaled on held-out training textiles, and a flag for spectra unlike the training data (Hotelling
T² or Q above the 95th percentile of held-out textiles).

![Fibre maps](results/fig10_fibre_maps.png)

* **The intervals are honest for ordinary textiles.** The label lies inside the 90 % interval for 50 of 56 clean textiles (89 %). The
  interval is about ± 8 points for almost all of them. It says how far off the model usually is, but it does not pick out which clean
  textile will be wrong (rank correlation between model spread and error 0.06).
* **Unusual textiles are only partly caught.** Six of the 11 outliers are flagged over more than half of their area, and so are four of the
  56 clean textiles. The other five (12, 14, 49, 60 and 61) look ordinary and get a narrow interval that misses the label. These are the
  same five as in sections 4 and 6, where a wrong label is a possible explanation.

![Examples](results/fig11_map_examples.png)

* **The camera leaves a drift in the maps** (`scripts/17_map_figures.py`). Averaged over the clean textiles, the prediction changes by 2.6
  points across the camera's line and stays flat along the scan. The right end reads higher than the middle in 95 % of
  them. Fabrics have no reason to share this, so it must come from the lighting, the optics or the calibration. The maps are
  corrected with the drift learned from the other textiles, which lowers the variance inside a map in 89 % of the clean textiles, by 24 %
  (median). Averages over a whole textile are not affected.

![Drift across the camera](results/fig12_position_drift.png)

Limits: the labels give one number per textile, so only the averages can be checked. Local differences within a map may be weave,
ribs or shading and not fibre content. The photographs are not aligned with the maps.

## 12. Another laboratory, another instrument

All results so far come from one camera. NIST's **NIR-SORT** dataset holds textiles measured with a benchtop spectrometer in the United States.
The model trained on 56 VTT textiles was applied to them without any change to its settings, apart from ending the range at 2460 nm because NIST's instrument
stops at 2500 nm. NIST's finer spectra were averaged to the width of the camera's bands. The groups, the measures and the pass marks were
[written down first](results/18_nist_test_plan.md) (`scripts/18_nist_transfer.py`).

| Test group | Specimens | RMSE (95 % interval) | Mean error | Flagged as unusual |
| --- | --- | --- | --- | --- |
| VTT textiles, each held out, same range | 56 | 4.8 | | |
| Cotton/polyester cloth | 61 | **12.2** (6.8 to 17.4) | +7.2 | 54 |
| Loose fibres, cotton/polyester mixes | 61 | **12.1** (10.1 to 14.0) | +10.6 | 6 |
| Cloth with elastane, viscose or modal | 13 | 73 (49 to 93) | +56 | 12 |
| Nylon, wool, acrylic | 20 | 27 (18 to 34) | −0.6 | 20 |

By the marks set beforehand (up to 10.9 good, above 20 failed) the model **transfers partly**. The order of the fabrics is right, with a slope of
1.05 on cloth and 0.90 on loose fibres, but the level is too high.

![Predictions on NIST's textiles](results/fig13_nist_predictions.png)

**A few local reference samples repair much of it.** Error on the cloth fabrics not used as references, median of 200 random draws, with the range
that holds 80 % of the draws:

| NIST fabrics used | No repair | Straight-line correction | Added to VTT's training data | NIST fabrics alone |
| --- | --- | --- | --- | --- |
| 4 | 12.5 | 10.8 (9.6 to 16.8) | **6.9** (5.4 to 8.9) | 5.3 (3.7 to 9.1) |
| 16 | 13.2 | 10.4 (8.5 to 11.2) | **5.2** (4.1 to 7.4) | 3.7 (2.7 to 13.5) |

NIST's fabrics alone usually do better, so VTT's data mainly protects against an unlucky choice of references. This cloth is an easy test, though: 49 of the 61 fabrics are pure cotton
or pure polyester. The number of components for the last column (1, 2 or 4, growing with the number of fabrics) was not in the plan.

### Why it misses

This part was explored after the results were known (`scripts/19_nist_reasons.py`), so it suggests causes and does not prove them.

![Reasons](results/fig14_nist_reasons.png)

* **One dye breaks the model.** Two cottons dyed sulphur black are read as 151 and 157 %. They reflect 5 to 7 % at 960 nm, where the other
  black cottons reflect 54 to 65 %, and the dye still darkens the range the model uses. Both are flagged at more than 40 times the limit. Without them the cloth error is 7.5.
* **Some fabrics have two answers.** The repeats of D04, D06 and D11 fall into two separate groups on all three of NIST's instruments. D06 (30 % cotton)
  reads about 14 % or 70 %. The likely reason is a knit with different fibres on its two faces. Near-infrared light sees the surface, so a
  sorting line would have to look at both sides.
* **Humidity may shift cotton.** On 13 measuring days the reading of pure cotton rises with the humidity of the air (rank correlation 0.82), by about 2 points per
  10 % humidity, and the water band in the spectra rises with it (0.89). Different fabrics were measured on different days, so a designed test is needed.
  It does not explain why cloth blends read 12 points too high.
* **The form matters.** The same polyester reads 0 % as cloth and 10 % as loose fibres.
* **More components look harmless at home.** From 2 to 7 components, VTT's held-out error stays between 4.7 and 5.3. On NIST's cloth it climbs
  from 7.6 to 23. Cross-validation within one dataset cannot show this.
* **The warning signal does not measure error.** It flags 54 of 61 cloth specimens, most of them read fairly well, partly because VTT's data holds only two pure cottons.
  It passes 55 of 61 loose-fibre specimens that are 12.7 points off. All unlearned fibres score above 4.2 times the limit and all ordinary cloth below 3.7, so a
  higher limit would separate them here, but it needs testing on new data.
* **Viscose reads as cotton** (116 to 117 %). Both are cellulose. VTT's target does not count viscose, and only one training textile holds any (5 %).

Trained on NIST's own loose fibres instead, with one mix held out at a time, the same method reaches 5.8 points. Limits: differences between the
instruments, sample layers and the way the labels were made cannot be separated here, because no fabric was measured in both laboratories.

## Next steps

* The same fabrics measured in both laboratories, or on two instruments, to separate the causes in section 12.
* One set of cottons measured at several controlled humidities.
* Laboratory verification of the five label-disagreement samples.
* A uniform reference target, scanned at several positions, to find the cause of the drift across the camera's line.
* A check of the simulated noise levels against real images taken at different exposure times.
* Matching the model's key wavelengths to published NIR band assignments for cellulose and polyester.

## What is in the repository

| Path | Contents |
| --- | --- |
| `otnir/` | The reusable code: loading, preprocessing, cross-validation, noise, bands, maps and the NIST matching |
| `scripts/` | The study itself, one numbered script per step (01 to 20) |
| `results/` | Every figure and table that the scripts write, and the plan for the NIST test |
| `tests/` | 17 automatic checks, including that the article's result is reproduced |
| `data/` | Download instructions only. The datasets are too large to include and are free to download |
| `run_all.py` | Runs all steps in order. Steps whose data is missing are skipped |

Steps 01 to 07 cover sections 1 to 6, steps 08 to 11 sections 7 to 9, steps 12 to 15 section 10, steps 16 and 17 section 11, and steps 18 to 20 section 12.

## Run it

Made and tested with Python 3.12. Download the three small CSV files from Zenodo into `data/` first ([instructions](data/README.md)).
They are enough for steps 1 to 5, 7 and 12. The photographs, the image cubes (10.8 GB) and NIST's files are optional.

```
pip install -r requirements.txt
python run_all.py          # about 25 minutes on a laptop; a little over an hour more with the image cubes (steps 8 to 17)
                           # steps 18 to 20 need NIST's files and take about 2 minutes
python -m pytest -q tests  # tests that need missing data are skipped
```

## Data and credit

Data: T. Sormunen, E. Mahlamäki, S.-M. Mäkelä and M. Mäkelä, "Introducing OpenTextile-NIR: Near-infrared hyperspectral
imaging and photography dataset for optical identification of textiles", *Data in Brief* 65 (2026) 112559,
doi:10.1016/j.dib.2026.112559. Dataset: doi:10.5281/zenodo.18269172, licence CC BY 4.0. The data files are not
included in this repository.

Section 12: K. E. Goodge, C. J. Vederman, R. V. Patel, C. M. Wentz, Z. Tsinas, A. K. Landauer and A. L. Forster, "Near Infrared Spectra of
Origin-defined and Real-world Textiles (NIR-SORT)", National Institute of Standards and Technology, version 2, doi:10.18434/mds2-3325
(accessed 29 December 2026). The spectra were averaged to the camera's bands on that date for this study.
