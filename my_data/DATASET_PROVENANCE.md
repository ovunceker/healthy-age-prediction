# Dataset provenance

- Dataset: **Autonomic Aging: A dataset to quantify changes of cardiovascular autonomic function during healthy aging**
- Version: **1.0.0**
- Official page: <https://physionet.org/content/autonomic-aging-cardiovascular/1.0.0/>
- DOI: <https://doi.org/10.13026/2hsy-t491>
- Download source: `s3://physionet-open/autonomic-aging-cardiovascular/1.0.0/`
- Official download command: `aws s3 sync --no-sign-request s3://physionet-open/autonomic-aging-cardiovascular/1.0.0/ DESTINATION`
- Local immutable source folder: `my_data/raw/`

The files in `raw/` were downloaded from the public PhysioNet S3 mirror and
validated against the dataset's official `SHA256SUMS.txt`. No synthetic records
or repaired signal files have been added.

The official release contains 1,121 entries in `RECORDS`, 1,121 `.hea` files,
and 1,120 `.dat` files. Record `0400` is listed and its header refers to
`0400.dat`, but that data file is not included in the official checksum
manifest or release. The pipeline therefore records `0400` as
`dropped_missing_signal_file`; it does not invent or repair the missing source
signal.

From the repository root, re-check all official files with:

```bash
python data/my_run_full_segmentation.py --verify-only
```
