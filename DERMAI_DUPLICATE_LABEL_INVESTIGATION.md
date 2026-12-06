# DermAI Duplicate-Image Label Investigation

**Investigation date:** 13 November 2026  
**Scope:** Read-only inspection of `dataset/metadata.csv`, supported image files, source ZIP member listings, and existing split CSVs. No dataset, label, code, split, checkpoint, metric, database, account, or existing report was modified. No training or evaluation was run.

## 1. Executive summary

The previous audit’s duplicate counts reproduced exactly. Hashing the bytes of every supported image file identified **15 unique duplicate groups**, each containing exactly two differently named image files. Therefore the total is **15 unique unordered image pairs**, spanning **30 metadata rows**. Of those, **12 pairs (24 metadata rows) have conflicting `diagnostic` values**; the remaining three pairs have matching labels.

All 15 exact-content pairs have the same `patient_id` on both rows and different `lesion_id` values. The 12 conflicting pairs therefore do not represent a repeated row for the same patient/lesion key. Across the full metadata file, 361 patient/lesion keys occur on multiple rows (768 rows total), but none of those repeated keys has more than one diagnostic label. Each `img_id` occurs exactly once in the metadata and maps to exactly one supported image basename.

All 12 conflicting pairs are inside a single existing split: seven pairs are in train, two in validation, and three in test. The three existing run manifests inspected have identical split membership. No patient or exact-content hash crosses the train/validation/test boundaries. Grouping prevents leakage, but it does not remove contradictory training targets within the same split.

The observed facts are consistent with an upstream image reuse, data assembly, or annotation issue, but this audit cannot determine which label is correct or why the same bytes were assigned to different lesions. The dataset is suitable for a transparent exploratory run only if the duplicate conflicts are explicitly handled and reported; it is **not ready for an unqualified confirmatory model comparison**.

## 2. Reproduced duplicate counts and methodology

Inspected `dataset/metadata.csv` and recursively enumerated files in `dataset/images/`. For files with `.jpg`, `.jpeg`, `.png`, or `.webp` extensions, the investigation:

1. Matched each metadata `img_id` to a unique supported file by case-insensitive basename.
2. Read each image file’s raw bytes and computed SHA-256.
3. Grouped records with identical SHA-256 values, then counted unique unordered pairs within each group using `n × (n - 1) / 2`.
4. Compared `diagnostic`, `patient_id`, and `lesion_id` across records in each hash group.

Results:

- Metadata rows: **2,298**.
- Supported image files: **2,298**; unmatched IDs: **0**; ambiguous basename matches: **0**.
- Duplicate hash groups: **15**, all of size two.
- Unique unordered duplicate pairs: **15** (not 30).
- Metadata rows participating in those pairs: **30**.
- Conflicting-label groups/pairs: **12**; metadata rows participating: **24**.
- Same-label duplicate pairs: **3**.
- Duplicate `img_id` rows: **0**.

The distinction is that 15 counts pair relationships, while 30 counts the two metadata rows per pair. Since every hash group has exactly two files, each duplicate group contributes one unique pair.

The directory also contains three ZIP archives, `imgs_part_1.zip`, `imgs_part_2.zip`, and `imgs_part_3.zip`. They are not supported image samples, so a count of every file in the directory is 2,301 (2,298 images plus 3 archives), while the sample image count is 2,298. Archive member listings were inspected without extracting or changing the archives.

## 3. Detailed table of conflicting pairs

For every entry below, the filename is also the metadata `img_id`. Each image ID occurs once in the metadata, so each pair is represented by exactly two metadata rows. `Biopsed` is included because it is an available label-adjacent metadata field; it does not establish which diagnostic label is correct. The part column identifies the extracted dataset directory and corresponding source ZIP member listing.

| Pair | Image A — filename / `img_id`; diagnostic; patient; lesion; biopsed | Image B — filename / `img_id`; diagnostic; patient; lesion; biopsed | SHA-256 | Same patient? | Same lesion? | Metadata occurrences | Archive part | Existing split |
|---:|---|---|---|---|---|---|---|---|
| 1 | `PAT_202_307_424.png`; BCC; PAT_202; 307; True | `PAT_202_308_721.png`; ACK; PAT_202; 308; True | `64eb82d804e7bdf3940184fcd6126d65f2a0590805cdd9e94c843b01e805d038` | Yes | No | 1 per ID; 2 rows total | part 1 | Validation |
| 2 | `PAT_302_650_477.png`; SCC; PAT_302; 650; True | `PAT_302_651_529.png`; BCC; PAT_302; 651; True | `ecb934c6885cb210cf61ac6fb91ea09a99b9d8e6ffe9cd66dbc49bfabfa2f6d4` | Yes | No | 1 per ID; 2 rows total | part 1 | Validation |
| 3 | `PAT_311_666_191.png`; SCC; PAT_311; 666; True | `PAT_311_667_416.png`; BCC; PAT_311; 667; True | `5e0296e7e90afeb717dd1f86d0d9ae6fb75b78e162f1bd79b2eacfc62ce8abd0` | Yes | No | 1 per ID; 2 rows total | part 1 | Test |
| 4 | `PAT_38_1002_34.png`; BCC; PAT_38; 1002; True | `PAT_38_1003_68.png`; ACK; PAT_38; 1003; True | `68f38859eb5a32caffdb7f38f23b21301dfc811b22ecad038b9fadb629594eb0` | Yes | No | 1 per ID; 2 rows total | part 1 | Train |
| 5 | `PAT_38_1002_668.png`; BCC; PAT_38; 1002; True | `PAT_38_1003_226.png`; ACK; PAT_38; 1003; True | `d409bcc6321c69a4b7a301a37ccd4a360230f3dc0d1f528f110b766b75c12b50` | Yes | No | 1 per ID; 2 rows total | part 1 | Train |
| 6 | `PAT_419_2767_323.png`; ACK; PAT_419; 2767; False | `PAT_419_833_148.png`; SCC; PAT_419; 833; True | `1ae85988730faf697776cf8d238f6faa302e16a96e4e7966ff18d67900b89f4e` | Yes | No | 1 per ID; 2 rows total | part 1 | Train |
| 7 | `PAT_56_86_479.png`; SCC; PAT_56; 86; True | `PAT_56_88_274.png`; BCC; PAT_56; 88; True | `f0d611660cc66dfe30dd8e06b7412bb88d5837543d4d9c2e1e6e3bf7d3af97a2` | Yes | No | 1 per ID; 2 rows total | part 1 | Train |
| 8 | `PAT_570_1084_637.png`; SCC; PAT_570; 1084; True | `PAT_570_1085_344.png`; BCC; PAT_570; 1085; True | `57be8229622151442e4b1be12a2b173241980e0fc58757ed9315f8858b3eb22e` | Yes | No | 1 per ID; 2 rows total | part 1 | Train |
| 9 | `PAT_570_1084_939.png`; SCC; PAT_570; 1084; True | `PAT_570_1085_429.png`; BCC; PAT_570; 1085; True | `ee72376f4f1aaacec409191fcb1e9d3aef35708ddbe1d216a039a1a0924a0742` | Yes | No | 1 per ID; 2 rows total | part 1 | Train |
| 10 | `PAT_691_1311_2.png`; BCC; PAT_691; 1311; True | `PAT_691_3994_671.png`; ACK; PAT_691; 3994; False | `41fcc309522efdb7d6b1d81b44bfc995f22352eb361c62a718389d54fdcf99cc` | Yes | No | 1 per ID; 2 rows total | part 2 | Test |
| 11 | `PAT_691_1311_890.png`; BCC; PAT_691; 1311; True | `PAT_691_3994_791.png`; ACK; PAT_691; 3994; False | `0a8d541f072a4694923b0f286fa43e47c7c083ee66d847ae1af917e27b42fa50` | Yes | No | 1 per ID; 2 rows total | part 2 | Test |
| 12 | `PAT_759_1433_914.png`; NEV; PAT_759; 1433; True | `PAT_759_1538_566.png`; BCC; PAT_759; 1538; True | `8148753acbbfd6921b5d03283ecd53aad435bad72f85c9e9796a2a4513eeeab2` | Yes | No | 1 per ID; 2 rows total | part 2 | Train |

## 4. Patient and lesion relationship analysis

### Verified facts

- In every conflicting pair, both rows have the same `patient_id`; none links two different patients.
- In every conflicting pair, the `lesion_id` values differ. The repeated byte content is associated with two lesion identifiers for the same patient.
- The complete metadata contains 361 patient/lesion keys with multiple rows (768 rows across those keys). No repeated patient/lesion key has conflicting `diagnostic` values.
- There are no repeated `img_id` values. Every metadata ID maps to one unique filename; duplicate hashes occur under distinct filenames/IDs rather than from a basename collision.
- Nine conflicting pairs have `biopsed=True` on both rows. Three have one `True` and one `False`; none has `False` on both. This field does not identify a correct diagnosis.
- The conflicting pairs are all present within one archive part: nine pairs in `imgs_part_1.zip` and three in `imgs_part_2.zip`. Across all 15 duplicate pairs, ten are in part 1 and five in part 2. No duplicate group spans different archive parts; part 3 has no exact duplicate pair in this audit.

### Possible explanations — not established

The same bytes attached to different lesion IDs for one patient could result from image reuse during dataset assembly, duplicated source content assigned to separate lesion records, an image-to-record mapping issue upstream, or inconsistent annotations. Different diagnosis values for identical bytes are also consistent with an annotation or source-data problem. The fact that each filename correctly matches a unique `img_id` rules out a simple basename collision in the local directory, but does not prove that upstream image-to-lesion associations are correct.

No available field identifies an annotation version, source-row provenance, or a correction history. The `biopsed` indicator varies for three pairs but cannot adjudicate between the conflicting diagnoses. This investigation does not decide which label is correct.

## 5. Train/validation/test split impact

Read-only inspection covered the existing split CSVs under:

- `backend/models/baseline_cnn/splits/`
- `backend/models/resnet18_run2/splits/`
- `backend/models/efficientnet_b0_run1/splits/`

Each run has 1,595 train, 346 validation, and 357 test records, and image-ID membership is identical across the three runs. For each of the 12 conflicting pairs, both rows have the same split assignment in all three runs:

- Train: pairs 4–9 and 12 (7 pairs).
- Validation: pairs 1–2 (2 pairs).
- Test: pairs 3 and 10–11 (3 pairs).
- Cross-boundary conflicting pairs: **0**.

Direct comparison of split `patient_id` sets and resolved image SHA-256 sets found zero overlap for train/validation, train/test, or validation/test. `backend/ml/dataset.py` builds connected leakage groups by patient ID and content hash before applying grouped splitting. Thus patient/content grouping prevents these identical-image pairs from leaking across splits. It does not resolve their contradictory labels: the model sees same-content examples with different targets inside train, validation, or test. In test, that makes the held-out result internally inconsistent for the affected content.

## 6. Verified findings versus unresolved questions

### Verified

- The 15-pair and 12-conflict counts reproduce from raw image bytes and current metadata.
- Every duplicate group has exactly two image files and exactly two metadata rows.
- All 12 conflicting pairs share a patient ID and differ in lesion ID.
- All 12 image IDs occur once and map to unique local basenames.
- No exact duplicate pair spans archive parts or split boundaries.
- Current split assignments are identical across the three saved experiment runs, and patient/content overlap across splits is zero.
- No repeated same-patient/same-lesion key has conflicting labels in the metadata examined.

### Unresolved

- Which diagnostic is authoritative for each byte-identical pair.
- Whether image reuse was intentional, whether the image-to-lesion associations are correct, or whether records were duplicated/mis-associated upstream.
- Why the 12 pairs have differing labels despite sharing bytes; local metadata and archive membership do not provide label provenance or correction history.
- Whether a future experiment should retain these rows, exclude both rows in each conflicting pair, or use provider-corrected records.

## 7. Recommended safe data-handling policy

1. **Preserve the source dataset and flag conflicts.** Keep the original CSV and image files unchanged. Maintain a separate audit ledger keyed by SHA-256 and dataset IDs. This retains provenance and makes the issue reproducible, but leaves contradictory supervision in any training run that consumes all rows.
2. **Seek authoritative provider clarification/correction.** Ask for source provenance or corrected image/lesion/diagnostic records before treating either label as ground truth. This is the best way to resolve the ambiguity, but may not be available promptly.
3. **If a future exploratory run must proceed before correction, pre-register an experiment-only exclusion policy.** Exclude both metadata rows for each of the 12 conflicting image pairs (24 rows total) in a separate, documented experiment manifest, then generate new splits from that manifest. Excluding both sides avoids choosing one label and avoids duplicate exact content surviving under the opposite label. It also reduces data, changes class counts and split membership, and can introduce selection bias. Preserve all original data and historical manifests. No exclusion or new manifest was made in this investigation.
4. **Do not silently relabel, merge, or retain only one side.** The current evidence cannot justify any of those choices. The three same-label duplicate pairs are not label conflicts; handling them should be documented separately if deduplication is later considered.

The current `backend/ml/train.py` reads the project metadata CSV and generates splits itself; it has no CLI option to consume an externally curated row manifest. Therefore, using an experiment-only exclusion list would require an explicitly reviewed data-preparation path before training. This report does not add that capability.

## 8. Readiness for a controlled training experiment

**Not ready for a confirmatory or unqualified model comparison using all current labels.** Twelve identical-content pairs have contradictory targets, including three pairs in the held-out test split. Leakage is controlled, but metrics can be distorted by duplicated content and inconsistent test targets.

**Technically usable for an explicitly exploratory run only after the protocol states how these 24 conflicting rows are handled.** The safest interim option, if approved, is to preserve the canonical source and use a separate, documented experiment manifest that excludes both members of each conflicting pair, followed by fresh patient/content-grouped splits. Provider-corrected records would be preferable. No training or dataset changes are authorized or performed here.

## Commands and files inspected

The read-only inspection used the project virtual environment to parse `dataset/metadata.csv`, compute SHA-256 for supported image files, and read the three ZIP central directories without extracting files. It also read the existing train/validation/test CSVs and compared patient IDs, image IDs, and content hashes. Source logic was inspected in `backend/ml/dataset.py` and `backend/ml/train.py`.

No test suite, training, or evaluation command was run. `check_role_passwords.py` and `reset_role_password.py` were not run. The only file created by this task is this new investigation report; existing working-tree changes were preserved.
