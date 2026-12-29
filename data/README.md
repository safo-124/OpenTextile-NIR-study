# Data

Download these files from the OpenTextile-NIR record on Zenodo
(https://doi.org/10.5281/zenodo.18269172, licence CC BY 4.0) and put them in this folder:

- `swir_mean_spectra.csv`
- `swir_mean_spectra_coordinates.csv`
- `ground_truth_final.csv`

For the photo sheet (step 6), unzip `RGB.zip` (37.5 MB) into `data/RGB/`.

The hyperspectral cubes (`SWIR-HSI.zip`, about 10.8 GB) are only needed for steps 8 to 17. Put the zip in this folder and
leave it zipped: the cubes are read one at a time. Without it those steps are skipped.

Steps 18 to 20 use NIST's NIR-SORT dataset, version 2 (https://doi.org/10.18434/mds2-3325, free to use with credit to NIST). Put
`SampleInformation.csv` and the folder `Spectroscopy/NearInfrared/` (30 MB without its `Absorbance` folders) in `data/nist_nir_sort/`,
keeping NIST's folder names and leaving the zip files zipped. The microscope images (several GB) are not needed. Without these files the steps
are skipped.
