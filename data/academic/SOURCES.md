# Public experimental data

These files are downloaded from Zenodo for exploratory analysis. They are
not synthetic examples and are separate from the root `tracks.csv`.

## CCL5 and netrin-1 mutant: 3D particle tracking

- Authors: Jamieson Anthony Leyland Howard and Mark Leake, University of York.
- DOI: https://doi.org/10.5281/zenodo.14770328
- Original file: `CCL5_Net1_mutant_trajectories.zip` (8,052,992 bytes).
- URL: https://zenodo.org/records/14770328/files/CCL5_Net1_mutant_trajectories.zip?download=1
- MD5 (provider): `9bf785ad8d256e168d40c9179195be6a`.
- License: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/
- Description: CCL5 with netrin-1 R348A/R349A mutant in a collagen matrix.

## CCL5 and wild-type netrin-1: matched tracking control

- Authors: Jamieson Anthony Leyland Howard and Mark Leake, University of York.
- DOI: https://doi.org/10.5281/zenodo.14767742
- Original file: `CCL5_Net1_trajectories.zip` (7,864,505 bytes).
- URL: https://zenodo.org/records/14767742/files/CCL5_Net1_trajectories.zip?download=1
- MD5 (provider): `ff1d881bb17e0238b8a6b6873b6cbbc3`.
- License: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/
- Description: CCL5 with netrin-1 in a collagen matrix.

## MreC–MreD: single-molecule FRET

- Authors: Morgan Sarah Ashley Gilman et al.
- Repository: https://zenodo.org/records/13910538
- Manuscript DOI: https://doi.org/10.1101/2024.10.08.617240
- Original file: `Data.zip` (46,017,564 bytes).
- URL: https://zenodo.org/records/13910538/files/Data.zip?download=1
- MD5 (provider): `a021a0ff561013d483f220adeb1d1c91`.
- License: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/
- Description: protein conformation measured by smFRET, with and without
  MreD and with mutant conditions; not spatial VHH tracking.

## Interpretation and limitations

The CCL5 archive contains ten `all_trajectories.dat` tables (tab-separated).
Columns are `trajectory`, `frame`, `x`, `y`, `spot_intensity`,
`bg_intensity`, `SNR`, `converged`, `widthx`, `widthy`. The archive does
not contain a z coordinate, frame duration, pixel-to-nm scale, or collagen
obstacle geometry in these tables. Despite the paper title referring to
3D cell guidance, these particular exported files are **2D tracking** and
cannot be fed into the 3D validator without separately obtaining those
missing metadata. They are not VHH–receptor or cellular crowding data.
The mutant and wild-type archives provide a matched condition comparison.

The FRET archive includes `traces.dat` files with six columns. The authors'
MATLAB code identifies column 1 as trajectory ID, column 4 as FRET
efficiency, column 5 as assigned state, and column 6 as the state mean.
It gives 0.25 s as a typical exposure example, not a verified value for
each condition. The summary CSVs and traces are experimental data, but
these are conformational FRET traces—not position trajectories, VHH
binding, or obstacle geometry. State labels are condition-specific and
should not be interpreted as universal biological labels.

The FRET archive contains byte-identical `traces.dat` files under
`MreC-F36R-MreD` and `MreC-L39E-MreD`. The inspector flags this; treat
them as duplicated data, not two independent observations, unless the
authors clarify the labeling.

The download command and local filenames are intentionally separate from
the synthetic example `tracks.csv` at the project root.

## B-cell receptors: real 3D tracking

- Authors: Sam Daly et al.
- DOI: https://doi.org/10.5281/zenodo.8190164
- Manuscript: https://doi.org/10.1101/2023.05.02.539032
- Original file: `3D tracking.zip` (914,331 bytes).
- URL: https://zenodo.org/records/8190164/files/3D%20tracking.zip?download=1
- MD5 (provider): `8e02f8ef6a82c3c099dfae304007848b`.
- License: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/
- This archive contains tracked BCR coordinates from live B cells in
  `tracks3D.csv`: x, y, z in micrometers, frame, and trajectory ID.
- The author script defaults to `exposure=20/1000` seconds. The supplied
  example's `info.txt` records 471 tracks and 221 fitted tracks; it does
  not separately record exposure, so 20 ms is an explicit script-default
  assumption and can be overridden.
- The archive does not supply obstacle positions or a 3D crowding field.
  It can test transport statistics, but not the directional crowding model
  or VHH binding.
- The converted CSV `bcr_tracks.csv` contains x/y/z in nm, time in ns,
  frame, trajectory ID, and source. It is experimental data, not synthetic.
