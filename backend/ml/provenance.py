"""Pinned identities for the corrected Phase A and frozen Phase B experiment."""

from __future__ import annotations

PHASE_A_EXPERIMENT_NAME = "phase_a_no_conflicting_duplicates_20261113_s42_corrected"
PHASE_A_INDEX_SHA256 = "ac41e7f7892d50b4a1cc424c9db78dc5c07d6688fb321e130339d6b2c9ef0164"
PHASE_A_METADATA_SHA256 = "784190128d0ed126e73c2a7ec6e8beb02c939dc96a108ea5b34d252c48d31736"
PHASE_B_EXPERIMENT_NAME = "phase_b_shared_splits_20261113_s42"
PHASE_B_MANIFEST_SHA256 = "a696beb9f1c611e98e8cd31a0b440be9b65a49ccfa134147ebdc813cee020f30"
PHASE_B_SPLIT_SHA256 = {
    "train": "96755a9c1faa7449834e45ec4ac39123dd461181be53aaf7357f2b9a45bf0937",
    "validation": "dce37e8deb2cd5c3856ad50725d1cacaad0858ffe44a609a8e6d76bbe203948c",
    "test": "a24b3c7660c2112c0e3811999c9bc6b07b3b88cb68aeba71a1ea14e328ee0856",
}
EXPECTED_CLASSES = ("ACK", "BCC", "MEL", "NEV", "SCC", "SEK")


def validate_checkpoint_provenance(checkpoint: dict) -> dict:
    provenance = checkpoint.get("experiment_provenance")
    if not isinstance(provenance, dict):
        raise ValueError(
            "Checkpoint has no experiment provenance; only checkpoints trained on the frozen Phase A/B inputs are supported."
        )
    expected = {
        "phase_a_experiment": PHASE_A_EXPERIMENT_NAME,
        "phase_a_canonical_index_sha256": PHASE_A_INDEX_SHA256,
        "metadata_sha256": PHASE_A_METADATA_SHA256,
        "phase_b_experiment": PHASE_B_EXPERIMENT_NAME,
        "phase_b_manifest_sha256": PHASE_B_MANIFEST_SHA256,
        "split_sha256": PHASE_B_SPLIT_SHA256,
    }
    for key, value in expected.items():
        if provenance.get(key) != value:
            raise ValueError(f"Checkpoint experiment provenance does not match frozen {key}.")
    model_version = checkpoint.get("model_version")
    if not isinstance(model_version, str) or not model_version.strip():
        raise ValueError("Checkpoint is missing a model version identifier.")
    return provenance
