# Dataset audit results

Supported labeled images: **14,643**

| Class | Count |
|---|---:|
| acb | 37 |
| acd | 9 |
| ajb | 426 |
| ajd | 288 |
| ak | 788 |
| alm | 60 |
| angk | 39 |
| anm | 76 |
| bcc | 1,268 |
| bd | 37 |
| bdb | 163 |
| cb | 722 |
| ccb | 418 |
| ccd | 32 |
| cd | 498 |
| ch | 12 |
| cjb | 143 |
| db | 560 |
| df | 180 |
| dfsp | 4 |
| ha | 166 |
| isl | 6 |
| jb | 1,223 |
| jd | 5,275 |
| ks | 16 |
| la | 56 |
| lk | 8 |
| lm | 86 |
| lmm | 25 |
| ls | 25 |
| mcb | 123 |
| mel | 205 |
| mpd | 9 |
| nev_unspecified | 244 |
| pg | 7 |
| rd | 16 |
| sa | 14 |
| scc | 458 |
| sk | 842 |
| sl | 60 |
| srjd | 19 |

Split: train 10,039, validation 1,769, test 2,814.
Patient-group overlap counts (train/validation, train/test, validation/test): 0, 0, 0.
Raw rows with empty patient identifiers in metadata: 0; missing IDs are isolated by image ID and cannot guarantee patient-level separation.
Load exclusions: [{"metadata_file": "data\\combined_datasets\\ISIC\\metadata.csv", "rows_in_metadata": 12345, "rows_without_taxonomy_match": 0, "rows_without_image_file": 0, "rows_without_supported_label": 0}, {"metadata_file": "data\\combined_datasets\\PAD-UFES-20\\metadata.csv", "rows_in_metadata": 2298, "rows_without_taxonomy_match": 0, "rows_without_image_file": 0, "rows_without_supported_label": 0}, {"corrupt_image_files_excluded": 0, "corrupt_examples": [], "rows_after_file_and_label_validation": 14643}]; corrupt rows excluded before counts and splitting: 0.
Underrepresented classes (<100 images total): {"acb": 37, "acd": 9, "alm": 60, "angk": 39, "anm": 76, "bd": 37, "ccd": 32, "ch": 12, "dfsp": 4, "isl": 6, "ks": 16, "la": 56, "lk": 8, "lm": 86, "lmm": 25, "ls": 25, "mpd": 9, "pg": 7, "rd": 16, "sa": 14, "sl": 60, "srjd": 19}.
Images header/hash inspected: 14,643; invalid images: 0; exact duplicate groups: 17; exact duplicate groups crossing splits: 0.
Heuristic quality sample size: 92; results are not clinical quality labels.

See `metadata_missingness.json`, `image_dimensions.csv`, `invalid_images.json`, `exact_duplicates.json`, `duplicate_split_overlap.json`, `split_assignments.csv`, `quality_sample.csv`, `class_distribution.png`, and `sample_gallery.png`.
