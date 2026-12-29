# Plan for the NIST test, written before any prediction was made (29 December 2026)

**Question.** Does the model trained on VTT's textiles read cotton content correctly on other textiles, measured by another
laboratory with another instrument?

**Known before writing this:** file formats, the sample table (compositions, colours, form), instrument descriptions and the
number of files. No NIST spectrum had been plotted and no prediction had been made.

**Model (frozen).** 56 clean VTT textiles (`sample_45-2-1` left out, as in sections 8 to 11). Target: cotton + wool + lyocell,
as before. Article chain: absorbance, Savitzky-Golay (order 2, window 9), SNV, PLS with 4 components. One change is forced: NIST's
benchtop instrument stops at 2500 nm, so the range is 1411 to 2460 nm and not 1411 to 2536 nm. 2460 nm leaves room for the camera's
band shape and for the filter window. The model never sees NIST data in part A.

**Matching the instruments.** NIST: benchtop spectrometer, about 4149 points. Each VTT band is imitated by a Gaussian average of
the NIST reflectance (12 nm full width at half maximum, the value given for VTT's camera). The repeats of a specimen (nominally
7) are averaged. One specimen gives one prediction.

**Test groups.**
1. *Cloth*: woven or knitted, only cotton and/or polyester.
2. *Loose fibres*: NIST's own cotton/polyester mixes and their two pure materials, shredded.
3. *Cloth with elastane, viscose, modal or lyocell* next to cotton or polyester, or on their own.
4. *Fibres the model has not learned*: any nylon, wool or acrylic.

**Part A, main result.** RMSE, bias (mean error) and slope for groups 1 and 2, separately, without clipping. 95 % intervals from a
bootstrap over fabrics; the batches of one mix count as one fabric.
Judgement, fixed now, against 5.45 points (the model's nested error on VTT's textiles):
* RMSE up to 10.9 (twice that): transfers well;
* 10.9 to 20: transfers partly;
* above 20: does not transfer.
Also reported: the error from always guessing the VTT average.

**Part B, warning signal.** T² and Q limits are the 95th percentile of held-out VTT textiles, as in section 6. Reported: the share of each
group that is flagged. A useful warning flags group 4 and leaves group 1 mostly alone.

**Part C, repair.** With k = 2, 4, 8 or 16 NIST cloth fabrics as extra reference samples: (i) a straight-line correction of the predictions,
(ii) adding them to the training data. Scored only on the cloth fabrics not used, over 200 random draws. Same comparison for a model trained
on those k fabrics alone, to see whether VTT's data still helps.

**Part D, reasons.** Exploratory, and labelled so: repeats against each other, colour, group, and where the spectra differ.
