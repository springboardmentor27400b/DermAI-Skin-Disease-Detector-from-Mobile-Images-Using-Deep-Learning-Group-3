"""
DermAI - Training Pipeline Verification Test Suite
Verifies:
1. Checkpoint Protection & Baseline Backup Integrity (SHA256 matching)
2. Backbone Freezing and Unfreezing for MobileNetV3-Small & ResNet18
3. Differential Optimizer Parameter Groups & AdamW Weight Decay
4. Overfitting Protection: Early Stopping & Best State-Dict Restoration
5. Experiment Checkpoint Separation (No writing to production paths)
6. Dataset Manifest Loading (Exact 44 Train, 20 Val, 18 Test counts & Zero Leakage)
7. Architecture Initialization & Forward-Pass Output Shapes
"""

import copy
import hashlib
import os
from pathlib import Path
import unittest

import torch
import torch.nn as nn

from backend.app.ml.train_model import (
    MODELS_DIR,
    BACKUP_DIR,
    EXPERIMENTS_DIR,
    BASELINE_CHECKPOINTS,
    CLASS_ORDER,
    build_model,
    set_backbone_trainable,
    freeze_backbone_batchnorm,
    get_optimizer_param_groups,
    EarlyStopping,
    load_split_samples_from_manifests,
    verify_baseline_checkpoints_integrity,
    backup_baseline_checkpoints,
)


class TestDermAITrainingPipeline(unittest.TestCase):

    # --------------------------------------------------------------------------
    # 1. CHECKPOINT PROTECTION & BASELINE BACKUP
    # --------------------------------------------------------------------------
    def test_01_baseline_backup_directory_and_files_exist(self):
        """Verifies that models/baseline_backup/ exists and holds all three baseline files."""
        self.assertTrue(BACKUP_DIR.exists(), f"Backup dir missing: {BACKUP_DIR}")
        for filename in BASELINE_CHECKPOINTS:
            prod_path = MODELS_DIR / filename
            backup_path = BACKUP_DIR / filename
            self.assertTrue(prod_path.exists(), f"Production checkpoint missing: {prod_path}")
            self.assertTrue(backup_path.exists(), f"Backup checkpoint missing: {backup_path}")

    def test_02_baseline_backup_sha256_integrity(self):
        """Verifies that backups match the production checkpoints bit-for-bit (SHA256)."""
        integrity = verify_baseline_checkpoints_integrity()
        self.assertTrue(integrity["all_valid"], f"Integrity check failed: {integrity}")
        for filename in BASELINE_CHECKPOINTS:
            src = MODELS_DIR / filename
            dst = BACKUP_DIR / filename
            h_src = hashlib.sha256(src.read_bytes()).hexdigest()
            h_dst = hashlib.sha256(dst.read_bytes()).hexdigest()
            self.assertEqual(h_src, h_dst, f"SHA256 mismatch for {filename}")
            self.assertEqual(src.stat().st_size, dst.stat().st_size)

    # --------------------------------------------------------------------------
    # 2. EXPERIMENT CHECKPOINTS ISOLATION
    # --------------------------------------------------------------------------
    def test_03_experiments_directory_isolated(self):
        """Verifies models/experiments/ exists and is distinct from production MODELS_DIR."""
        self.assertTrue(EXPERIMENTS_DIR.exists())
        self.assertNotEqual(EXPERIMENTS_DIR, MODELS_DIR)
        self.assertNotEqual(EXPERIMENTS_DIR, BACKUP_DIR)
        # Verify no baseline checkpoints are placed directly inside experiments
        for filename in BASELINE_CHECKPOINTS:
            exp_file = EXPERIMENTS_DIR / filename
            self.assertFalse(exp_file.exists(), f"Production filename should not exist in experiments/: {filename}")

    # --------------------------------------------------------------------------
    # 3. TWO-PHASE TRANSFER LEARNING: BACKBONE FREEZING
    # --------------------------------------------------------------------------
    def test_04_mobilenet_backbone_freezing_phase1_and_phase2(self):
        """Verifies MobileNetV3-Small features freeze in Phase 1 and unfreeze in Phase 2."""
        model = build_model("mobilenet_v3_small", num_classes=len(CLASS_ORDER))

        # Phase 1: Frozen backbone
        set_backbone_trainable(model, "mobilenet_v3_small", trainable=False)
        for p in model.features.parameters():
            self.assertFalse(p.requires_grad, "MobileNet feature should be frozen in Phase 1")
        for p in model.classifier.parameters():
            self.assertTrue(p.requires_grad, "MobileNet classifier should be trainable in Phase 1")

        # Phase 2: Unfrozen backbone
        set_backbone_trainable(model, "mobilenet_v3_small", trainable=True)
        for p in model.features.parameters():
            self.assertTrue(p.requires_grad, "MobileNet feature should be unfrozen in Phase 2")
        for p in model.classifier.parameters():
            self.assertTrue(p.requires_grad, "MobileNet classifier should remain trainable in Phase 2")

    def test_05_resnet18_backbone_freezing_phase1_and_phase2(self):
        """Verifies ResNet18 backbone layers freeze in Phase 1 and unfreeze in Phase 2."""
        model = build_model("resnet18", num_classes=len(CLASS_ORDER))

        # Phase 1: Frozen backbone
        set_backbone_trainable(model, "resnet18", trainable=False)
        for name, p in model.named_parameters():
            if name.startswith("fc"):
                self.assertTrue(p.requires_grad, f"ResNet18 head {name} should be trainable in Phase 1")
            else:
                self.assertFalse(p.requires_grad, f"ResNet18 backbone {name} should be frozen in Phase 1")

        # Phase 2: Unfrozen backbone
        set_backbone_trainable(model, "resnet18", trainable=True)
        for name, p in model.named_parameters():
            self.assertTrue(p.requires_grad, f"ResNet18 param {name} should be trainable in Phase 2")

    # --------------------------------------------------------------------------
    # 4. OPTIMIZER PARAMETER GROUPS & DIFFERENTIAL LEARNING RATES
    # --------------------------------------------------------------------------
    def test_06_differential_optimizer_groups_mobilenet(self):
        """Verifies AdamW parameter groups for MobileNet have differential learning rates."""
        model = build_model("mobilenet_v3_small", num_classes=len(CLASS_ORDER))
        set_backbone_trainable(model, "mobilenet_v3_small", trainable=True)

        param_groups = get_optimizer_param_groups(
            model, "mobilenet_v3_small", lr_head=1e-4, lr_backbone=1e-5, weight_decay=1e-2
        )
        self.assertEqual(len(param_groups), 2)
        group_names = [g["name"] for g in param_groups]
        self.assertIn("backbone", group_names)
        self.assertIn("head", group_names)

        backbone_group = [g for g in param_groups if g["name"] == "backbone"][0]
        head_group = [g for g in param_groups if g["name"] == "head"][0]

        self.assertEqual(backbone_group["lr"], 1e-5)
        self.assertEqual(head_group["lr"], 1e-4)
        self.assertEqual(backbone_group["weight_decay"], 1e-2)
        self.assertEqual(head_group["weight_decay"], 1e-2)

        # Check AdamW instantiation
        opt = torch.optim.AdamW(param_groups)
        self.assertEqual(len(opt.param_groups), 2)

    def test_07_differential_optimizer_groups_resnet(self):
        """Verifies AdamW parameter groups for ResNet18 have differential learning rates."""
        model = build_model("resnet18", num_classes=len(CLASS_ORDER))
        set_backbone_trainable(model, "resnet18", trainable=True)

        param_groups = get_optimizer_param_groups(
            model, "resnet18", lr_head=1e-4, lr_backbone=1e-5, weight_decay=1e-2
        )
        self.assertEqual(len(param_groups), 2)
        backbone_group = [g for g in param_groups if g["name"] == "backbone"][0]
        head_group = [g for g in param_groups if g["name"] == "head"][0]

        self.assertLess(backbone_group["lr"], head_group["lr"])
        self.assertEqual(backbone_group["lr"], 1e-5)
        self.assertEqual(head_group["lr"], 1e-4)

    # --------------------------------------------------------------------------
    # 5. OVERFITTING PROTECTION: EARLY STOPPING
    # --------------------------------------------------------------------------
    def test_08_early_stopping_behavior_and_weights_restoration(self):
        """Tests that EarlyStopping tracks best val loss, triggers patience stop, and restores best weights."""
        model = nn.Sequential(nn.Linear(2, 2))
        es = EarlyStopping(patience=3, min_delta=1e-4)

        # Epoch 1: val_loss = 1.0 (Best)
        with torch.no_grad():
            model[0].weight.fill_(1.0)
        improved = es.step(1.0, epoch=1, model=model)
        self.assertTrue(improved)
        self.assertEqual(es.best_loss, 1.0)
        self.assertEqual(es.counter, 0)
        self.assertFalse(es.early_stop)

        # Epoch 2: val_loss = 1.1 (Worse)
        with torch.no_grad():
            model[0].weight.fill_(2.0)
        improved = es.step(1.1, epoch=2, model=model)
        self.assertFalse(improved)
        self.assertEqual(es.counter, 1)

        # Epoch 3: val_loss = 1.2 (Worse)
        with torch.no_grad():
            model[0].weight.fill_(3.0)
        improved = es.step(1.2, epoch=3, model=model)
        self.assertFalse(improved)
        self.assertEqual(es.counter, 2)

        # Epoch 4: val_loss = 1.3 (Exceeds patience 3)
        with torch.no_grad():
            model[0].weight.fill_(4.0)
        improved = es.step(1.3, epoch=4, model=model)
        self.assertFalse(improved)
        self.assertEqual(es.counter, 3)
        self.assertTrue(es.early_stop)

        # Verify restoration of Epoch 1 weights (fill_ = 1.0)
        es.restore_best_weights(model)
        self.assertAlmostEqual(float(model[0].weight[0, 0].item()), 1.0, places=4)

    # --------------------------------------------------------------------------
    # 6. DATASET MANIFEST LOADING (EXACT 44/20/18 COUNTS & ZERO LEAKAGE)
    # --------------------------------------------------------------------------
    def test_09_static_manifest_sample_counts_and_leakage(self):
        """Verifies dataset partitioning uses exactly 44 Train, 20 Val, 18 Test with 0% leakage."""
        train_s, val_s, test_s = load_split_samples_from_manifests()

        self.assertEqual(len(train_s), 44, f"Expected 44 train samples, got {len(train_s)}")
        self.assertEqual(len(val_s), 20, f"Expected 20 val samples, got {len(val_s)}")
        self.assertEqual(len(test_s), 18, f"Expected 18 test samples, got {len(test_s)}")
        self.assertEqual(len(train_s) + len(val_s) + len(test_s), 82)

        # Check zero image leakage
        tr_imgs = {s["image_id"] for s in train_s}
        vl_imgs = {s["image_id"] for s in val_s}
        te_imgs = {s["image_id"] for s in test_s}
        self.assertEqual(len(tr_imgs & vl_imgs), 0)
        self.assertEqual(len(tr_imgs & te_imgs), 0)
        self.assertEqual(len(vl_imgs & te_imgs), 0)

        # Check zero lesion leakage
        tr_les = {s["lesion_id"] for s in train_s}
        vl_les = {s["lesion_id"] for s in val_s}
        te_les = {s["lesion_id"] for s in test_s}
        self.assertEqual(len(tr_les & vl_les), 0)
        self.assertEqual(len(tr_les & te_les), 0)
        self.assertEqual(len(vl_les & te_les), 0)

        # Check all 7 classes represented in val and test
        vl_classes = {s["dx"] for s in val_s}
        te_classes = {s["dx"] for s in test_s}
        self.assertEqual(len(vl_classes), 7, f"Missing classes in Val: {set(CLASS_ORDER) - vl_classes}")
        self.assertEqual(len(te_classes), 7, f"Missing classes in Test: {set(CLASS_ORDER) - te_classes}")

    # --------------------------------------------------------------------------
    # 7. ARCHITECTURE FORWARD PASS OUTPUT SHAPES
    # --------------------------------------------------------------------------
    def test_10_architecture_forward_pass_output_shapes(self):
        """Verifies forward pass through both architectures produces (batch_size, 7) output logits."""
        dummy_input = torch.randn(2, 3, 224, 224)

        m_mobilenet = build_model("mobilenet_v3_small", num_classes=len(CLASS_ORDER))
        m_mobilenet.eval()
        with torch.no_grad():
            out_mb = m_mobilenet(dummy_input)
        self.assertEqual(out_mb.shape, torch.Size([2, 7]))

        m_resnet = build_model("resnet18", num_classes=len(CLASS_ORDER))
        m_resnet.eval()
        with torch.no_grad():
            out_rn = m_resnet(dummy_input)
        self.assertEqual(out_rn.shape, torch.Size([2, 7]))

    # --------------------------------------------------------------------------
    # 8. BATCHNORM PROTECTION & RUNNING STATISTICS AUDIT
    # --------------------------------------------------------------------------
    def test_11_mobilenet_batchnorm_running_stats_frozen_both_phases(self):
        """Verifies MobileNetV3-Small BatchNorm running_mean/var never change across Phase 1 & 2."""
        model = build_model("mobilenet_v3_small", num_classes=len(CLASS_ORDER))
        
        # Snapshot initial running stats
        initial_stats = {}
        for idx, m in enumerate(model.features.modules()):
            if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                initial_stats[idx] = (m.running_mean.clone(), m.running_var.clone())

        dummy_batch = torch.randn(8, 3, 224, 224)

        # --- Phase 1 ---
        set_backbone_trainable(model, "mobilenet_v3_small", trainable=False)
        model.train()
        freeze_backbone_batchnorm(model, "mobilenet_v3_small")
        _ = model(dummy_batch)

        for idx, m in enumerate(model.features.modules()):
            if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                mean_diff = (initial_stats[idx][0] - m.running_mean).abs().sum().item()
                var_diff = (initial_stats[idx][1] - m.running_var).abs().sum().item()
                self.assertEqual(mean_diff, 0.0, f"Phase 1: MobileNet BN {idx} running_mean drifted!")
                self.assertEqual(var_diff, 0.0, f"Phase 1: MobileNet BN {idx} running_var drifted!")

        # --- Phase 2 ---
        set_backbone_trainable(model, "mobilenet_v3_small", trainable=True)
        model.train()
        freeze_backbone_batchnorm(model, "mobilenet_v3_small")
        _ = model(dummy_batch)

        for idx, m in enumerate(model.features.modules()):
            if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                mean_diff = (initial_stats[idx][0] - m.running_mean).abs().sum().item()
                var_diff = (initial_stats[idx][1] - m.running_var).abs().sum().item()
                self.assertEqual(mean_diff, 0.0, f"Phase 2: MobileNet BN {idx} running_mean drifted!")
                self.assertEqual(var_diff, 0.0, f"Phase 2: MobileNet BN {idx} running_var drifted!")

    def test_12_resnet18_batchnorm_running_stats_frozen_both_phases(self):
        """Verifies ResNet18 BatchNorm running_mean/var never change across Phase 1 & 2."""
        model = build_model("resnet18", num_classes=len(CLASS_ORDER))

        initial_stats = {}
        for name, m in model.named_modules():
            if not name.startswith("fc") and isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                initial_stats[name] = (m.running_mean.clone(), m.running_var.clone())

        dummy_batch = torch.randn(8, 3, 224, 224)

        # --- Phase 1 ---
        set_backbone_trainable(model, "resnet18", trainable=False)
        model.train()
        freeze_backbone_batchnorm(model, "resnet18")
        _ = model(dummy_batch)

        for name, m in model.named_modules():
            if not name.startswith("fc") and isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                mean_diff = (initial_stats[name][0] - m.running_mean).abs().sum().item()
                var_diff = (initial_stats[name][1] - m.running_var).abs().sum().item()
                self.assertEqual(mean_diff, 0.0, f"Phase 1: ResNet BN {name} running_mean drifted!")
                self.assertEqual(var_diff, 0.0, f"Phase 1: ResNet BN {name} running_var drifted!")

        # --- Phase 2 ---
        set_backbone_trainable(model, "resnet18", trainable=True)
        model.train()
        freeze_backbone_batchnorm(model, "resnet18")
        _ = model(dummy_batch)

        for name, m in model.named_modules():
            if not name.startswith("fc") and isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                mean_diff = (initial_stats[name][0] - m.running_mean).abs().sum().item()
                var_diff = (initial_stats[name][1] - m.running_var).abs().sum().item()
                self.assertEqual(mean_diff, 0.0, f"Phase 2: ResNet BN {name} running_mean drifted!")
                self.assertEqual(var_diff, 0.0, f"Phase 2: ResNet BN {name} running_var drifted!")

    def test_13_classifier_head_remains_in_training_mode(self):
        """Verifies classifier head stays in training mode while backbone BN is in eval mode."""
        m_mobilenet = build_model("mobilenet_v3_small", num_classes=len(CLASS_ORDER))
        m_mobilenet.train()
        freeze_backbone_batchnorm(m_mobilenet, "mobilenet_v3_small")
        self.assertTrue(m_mobilenet.classifier.training, "MobileNet classifier must be in training mode")
        for m in m_mobilenet.features.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                self.assertFalse(m.training, "MobileNet backbone BN must be in eval mode")

        m_resnet = build_model("resnet18", num_classes=len(CLASS_ORDER))
        m_resnet.train()
        freeze_backbone_batchnorm(m_resnet, "resnet18")
        self.assertTrue(m_resnet.fc.training, "ResNet18 classifier (fc) must be in training mode")
        for name, m in m_resnet.named_modules():
            if not name.startswith("fc") and isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                self.assertFalse(m.training, f"ResNet backbone BN {name} must be in eval mode")

    def test_14_intended_parameters_receive_gradients_in_both_phases(self):
        """Verifies gradient flow: Phase 1 updates only head; Phase 2 updates backbone & head."""
        dummy_batch = torch.randn(4, 3, 224, 224)
        dummy_labels = torch.tensor([0, 1, 2, 3])
        criterion = nn.CrossEntropyLoss()

        # ResNet18 Phase 1
        model_rn = build_model("resnet18", num_classes=len(CLASS_ORDER))
        set_backbone_trainable(model_rn, "resnet18", trainable=False)
        model_rn.train()
        freeze_backbone_batchnorm(model_rn, "resnet18")

        loss_p1 = criterion(model_rn(dummy_batch), dummy_labels)
        loss_p1.backward()

        self.assertIsNotNone(model_rn.fc[1].weight.grad, "Phase 1: Classifier head must receive grad")
        self.assertGreater(model_rn.fc[1].weight.grad.norm().item(), 0.0)
        self.assertIsNone(model_rn.conv1.weight.grad, "Phase 1: Backbone conv1 must NOT receive grad")

        # ResNet18 Phase 2
        model_rn.zero_grad()
        set_backbone_trainable(model_rn, "resnet18", trainable=True)
        model_rn.train()
        freeze_backbone_batchnorm(model_rn, "resnet18")

        loss_p2 = criterion(model_rn(dummy_batch), dummy_labels)
        loss_p2.backward()

        self.assertIsNotNone(model_rn.fc[1].weight.grad, "Phase 2: Classifier head must receive grad")
        self.assertIsNotNone(model_rn.conv1.weight.grad, "Phase 2: Backbone conv1 must receive grad")
        self.assertIsNotNone(model_rn.bn1.weight.grad, "Phase 2: Backbone bn1 affine weight must receive grad")
        self.assertGreater(model_rn.conv1.weight.grad.norm().item(), 0.0)
        self.assertGreater(model_rn.bn1.weight.grad.norm().item(), 0.0)


if __name__ == "__main__":
    unittest.main()

