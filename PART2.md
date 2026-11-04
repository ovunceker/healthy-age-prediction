# Part 2: subject splits and model input

The input is the **main-branch** `data/run_full_segmentation.py` output, not
the older ECG-only `segmentation-run` format. Generate `data/processed/*.npz`
and `data/processed/manifest.csv` with the Part 1 script first. Raw WFDB
records are expected under `data/raw/`.

## Make fixed splits

```bash
python data/make_splits.py
```

This writes `data/processed/splits.json`. It splits by **subject ID** (70/15/15
target, with small device/age strata kept in train). A subject's beats can
appear in only one split. The split seed is 42 by default. The script refuses
to create a split when a manifest subject marked `ok` lacks an NPZ file.
The script first reproduces the full device/age-stratified split, then assigns
all 25 subjects with a missing `Age_group` to training. The 1,095 age-labeled
subjects keep their original split membership. The resulting split has
**788 train / 166 validation / 166 test** subjects. Validation and test contain
only age-labeled subjects.
Run `python data/make_splits.py --include-missing-age --output
data/processed/splits_all_subjects.json` to reproduce the original 780/170/170
split. Age is used for split eligibility and balance; it is never returned
as a training target.

## Load tensors

```python
from torch.utils.data import DataLoader
from data.beat_dataset import SubjectDataset, collate_subjects

train = SubjectDataset("train")
person = train[0]
# person["signals"]: float32 Torch tensor, (n_beats, 2, 650)
# person["channel_mask"]: bool Torch tensor, (n_beats, 2)
# person["subject_index"]: integer index for a per-person latent code table
# person["subject_id"]: zero-padded ID

loader = DataLoader(train, batch_size=4, shuffle=True,
                    collate_fn=collate_subjects)
batch = next(iter(loader))
# batch["signals"]: (batch_size, max_beats, 2, 650)
# batch["channel_mask"]: (batch_size, max_beats, 2); padded beats are False
# batch["beat_mask"]: (batch_size, max_beats); True only for real beats
# batch["lengths"]: number of real beats per subject
# batch["rpeak_idx"]: padded with -1
```

Use `beat_mask` for beat-level operations such as attention or averaging.
Use `channel_mask` to exclude invalid channels and padded beats from losses.

To save masks as separate files, run `python -m data.export_channel_masks`
from the repository root. The direct script command
`python data/export_channel_masks.py` also works.
This creates `data/processed/channel_masks/####.npy`, one boolean
`(n_beats, 2)` array per included subject, plus an `index.json` summary.
Pass `mask_dir="data/processed/channel_masks"` to `SubjectDataset` to read
the saved masks. The loader checks each saved mask against the current data
and QC rule, so stale files raise an error.

Channel order is ECG, then NIBP. The BP mask uses a conservative technical
range screen on recovered raw values; an invalid BP beat still retains its
ECG. Multiply the reconstruction loss by `channel_mask` so invalid BP is not
treated as ground truth. The mask is a first-pass QC rule, not a clinical
validation. For raw-scale beats use `load_subject(id, normalized=False)`.

This loader deliberately omits age, sex and BMI. Read those separately from
`data/raw/subject-info.csv` for post-training probes. The processed data and
split JSON remain local until their size and sharing policy are confirmed.

## Current local run

The desktop full run yielded 1,120 processed subjects and 1,091,988 beats.The full fixed
split had 780 train, 170 validation and 170 test subjects, including 17, 4,
and 4 subjects without age labels, respectively. The current split moves the
eight unknown-age validation/test subjects to training. An audit of the
current split is in
`data/processed/part2_audit.json`: all loaded ECG beats pass the finite check;
1,023,007 of 1,091,988 BP beats pass the conservative BP range screen. There
are 65 subjects for whom fewer than half the BP beats pass. This warrants
visual review before training a joint ECG+BP reconstruction model.

`data/reference/manifest_ecg2.csv` is a 65-subject historical ECG2 subset.
`data/processed/ecg2_comparison.csv` compares it with the current full run;
the selected lead differs for 57 of those 65 subjects. It is a QC reference,
not the full manifest and not the source of split membership.
