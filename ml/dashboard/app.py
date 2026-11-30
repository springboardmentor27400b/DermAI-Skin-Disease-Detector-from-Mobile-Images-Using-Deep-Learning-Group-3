# DermAI research dashboard: training, comparison, and image prediction.
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
ML_DIR = ROOT / "ml"
BACKEND_DIR = ROOT / "backend"
sys.path.insert(0, str(ML_DIR))
sys.path.insert(0, str(BACKEND_DIR))
from app.ml.archs import ARCHS  # noqa: E402

DEFAULT_RUNS = ROOT / "deliverables/model_training/runs"
ACTIVE_MODELS = BACKEND_DIR / "models"

st.set_page_config(page_title="DermAI model training and evaluation", layout="wide")
RUN_ROOT = Path(st.sidebar.text_input("Training runs folder", str(DEFAULT_RUNS))).expanduser().resolve()
st.title("DermAI · Model training and evaluation")
st.warning(
    "Research and screening support only. Model outputs are AI-assisted and are not medical diagnoses.",
    title="Research use",
)


def inventory(roots):
    entries = []
    for root in roots:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.metrics.json")):
            try:
                stat = path.stat()
                entries.append((str(path), stat.st_mtime_ns, stat.st_size))
            except OSError:
                continue
    return tuple(entries)


def comparison_cohort(metrics, fallback_name):
    config = metrics.get("config") or {}
    classes = metrics.get("classes")
    dataset_hash = config.get("dataset_metadata_sha256")
    split_hash = config.get("split_sha256")
    if not isinstance(classes, list) or not classes or not dataset_hash or not split_hash:
        return f"unverified:{fallback_name}", f"Unverified · {fallback_name}", False
    payload = {
        "dataset": dataset_hash,
        "splits": split_hash,
        "split_rows": config.get("split_rows"),
        "classes": classes,
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:10]
    settings = config.get("settings") or {}
    label = f"{len(classes)} classes · seed {settings.get('seed', '?')} · {digest}"
    return digest, label, True


@st.cache_data(ttl="15s", max_entries=8)
def load_completed_runs(root_paths, file_inventory):
    found = {}
    seen = set()
    active_root = ACTIVE_MODELS.resolve()
    for root_text in root_paths:
        root = Path(root_text)
        if not root.is_dir():
            continue
        for metrics_path in sorted(root.rglob("*.metrics.json")):
            resolved = metrics_path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            try:
                metrics = json.loads(metrics_path.read_text(encoding="utf-8-sig"))
            except (OSError, json.JSONDecodeError):
                continue
            arch = metrics.get("arch")
            test_metrics = metrics.get("test")
            if arch not in ARCHS or not isinstance(test_metrics, dict) or "accuracy" not in test_metrics:
                continue
            if root.resolve() == active_root:
                run_label = f"{arch} · active model"
            else:
                run_name = metrics.get("run_name") or metrics_path.parent.name
                run_label = f"{arch} · {run_name}"
            if run_label in found:
                run_label = f"{run_label} · {metrics_path.parent.name}"
            cohort_id, cohort_label, cohort_verified = comparison_cohort(metrics, run_label)
            found[run_label] = {
                "arch": arch, "run_dir": str(metrics_path.parent), "metrics": metrics,
                "cohort_id": cohort_id, "cohort_label": cohort_label,
                "cohort_verified": cohort_verified,
            }
    return dict(sorted(found.items(), key=lambda item: (ARCHS.index(item[1]["arch"]), item[0].lower())))


def metric_value(value, metric_name=None):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return round(number if metric_name == "mcc" else number * 100, 3 if metric_name == "mcc" else 2)


def validation_macro_f1(metrics):
    validation = metrics.get("best_validation") or metrics.get("validation") or {}
    value = validation.get("macro_f1")
    if value is None:
        value = (metrics.get("training") or {}).get("best_val_macro_f1")
    if value is None:
        values = [row.get("val_macro_f1") for row in metrics.get("history", []) if row.get("val_macro_f1") is not None]
        value = max(values) if values else None
    return metric_value(value, "macro_f1")


def macro_specificity(test_metrics):
    per_class = test_metrics.get("per_class") or {}
    values = []
    for item in per_class.values():
        value = item.get("specificity")
        if value is not None:
            try:
                number = float(value)
                if math.isfinite(number):
                    values.append(number)
            except (TypeError, ValueError):
                pass
    return metric_value(sum(values) / len(values), "specificity") if values else None


def comparison_frame(results):
    rows = []
    for label, run in results.items():
        metrics = run["metrics"]
        test = metrics.get("test") or {}
        rows.append({
            "Model / run": label,
            "Architecture": run["arch"],
            "Experiment cohort": run["cohort_label"],
            "Output classes": len(metrics.get("classes") or []),
            "Validation macro-F1 (%)": validation_macro_f1(metrics),
            "Accuracy (%)": metric_value(test.get("accuracy"), "accuracy"),
            "Precision macro (%)": metric_value(test.get("macro_precision"), "precision"),
            "Recall / sensitivity macro (%)": metric_value(test.get("macro_recall"), "recall"),
            "Specificity macro (%)": macro_specificity(test),
            "F1 macro (%)": metric_value(test.get("macro_f1"), "f1"),
            "Balanced accuracy (%)": metric_value(test.get("balanced_accuracy"), "balanced_accuracy"),
            "AUC-ROC macro OvR (%)": metric_value(test.get("macro_auc_ovr"), "auc_roc"),
            "Matthews correlation coefficient": metric_value(test.get("mcc"), "mcc"),
        })
    return pd.DataFrame(rows)


@st.cache_data(ttl="15m", max_entries=4)
def inspect_dataset(data_root, seed, refresh_key):
    import dataset as dataset_module
    from dataset import load_metadata, split

    metadata = load_metadata(data_root, validate_images=True)
    train_df, val_df, test_df = split(metadata, seed=seed)
    split_frames = {"Train": train_df, "Validation": val_df, "Test": test_df}
    split_sizes = [{"Split": name, "Images": len(frame), "Patients": frame["patient_group"].nunique()}
                   for name, frame in split_frames.items()]
    class_counts = []
    for name, frame in split_frames.items():
        counts = frame.groupby(["dataset", "class_name"], observed=True).size()
        for (dataset_name, class_name), count in counts.items():
            class_counts.append({"Split": name, "Dataset": dataset_name, "Class": class_name, "Images": int(count)})
    audit = []
    for row in dataset_module.LOAD_AUDIT:
        if "metadata_file" in row:
            audit.append({
                "Source": Path(row["metadata_file"]).parent.name,
                "Metadata rows": row.get("rows_in_metadata", 0),
                "Rows without image": row.get("rows_without_image_file", 0),
                "Rows without label": row.get("rows_without_supported_label", 0),
                "Taxonomy unmatched": row.get("rows_without_taxonomy_match", 0),
            })
        elif "corrupt_image_files_excluded" in row:
            audit.append({
                "Source": "Image validation",
                "Metadata rows": row.get("rows_after_file_and_label_validation", 0),
                "Rows without image": 0,
                "Rows without label": 0,
                "Taxonomy unmatched": 0,
                "Corrupt images excluded": row.get("corrupt_image_files_excluded", 0),
            })
    split_audit = {}
    for name, details in dataset_module.SPLIT_AUDIT.items():
        split_audit[name] = {key: value for key, value in details.items()
                             if key.endswith("_rows") or key.endswith("_groups") or key == "split_method"}
    return {"data_root": str(Path(data_root).resolve()), "seed": seed, "split_sizes": split_sizes,
            "class_counts": class_counts, "audit": audit, "split_audit": split_audit,
            "images": len(metadata)}


def load_job(path):
    if not path:
        return None
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def show_job(job):
    if not job:
        return
    status_path = Path(job["status_path"])
    state = load_job(status_path) or {"status": "starting"}
    label = job.get("label", "Training run")
    st.subheader("Latest training job")
    if state.get("status") == "completed":
        st.success(f"{label} completed. Best checkpoint: {state.get('checkpoint', 'see run folder')}")
    elif state.get("status") == "failed":
        st.error(f"{label} failed with exit code {state.get('return_code', 'unknown')}. Review the log below.")
    else:
        st.info(f"{label} is {state.get('status', 'starting')}. Use Refresh status to check progress.")
    st.button("Refresh status", key="refresh_training_status", icon=":material/refresh:")
    log_path = Path(job["log_path"])
    if log_path.is_file():
        try:
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            lines = []
        if lines:
            st.code("\n".join(lines[-80:]), language="text")
    run_dir = Path(job["run_dir"])
    if state.get("status") == "completed":
        st.caption(f"Run artifacts and checkpoint are saved in {run_dir}.")
        if (run_dir / f"{job['arch']}.metrics.json").is_file():
            st.caption("Refresh the model comparison view to see this run's evaluation metrics.")


def start_training_job(data):
    arch = data["arch"]
    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", data["run_name"]).strip("_-") or "run"
    run_id = f"{arch}_{safe_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    run_dir = RUN_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    log_path = run_dir / "training.log"
    status_path = run_dir / "job_status.json"
    config_path = run_dir / "job_config.json"
    command = [sys.executable, "-u", str(ML_DIR / "training" / "train.py"),
               "--data", str(data["data_root"]), "--arch", arch,
               "--epochs", str(data["epochs"]), "--bs", str(data["batch_size"]),
               "--lr", str(data["head_lr"]), "--finetune-lr", str(data["backbone_lr"]),
               "--freeze-epochs", str(data["freeze_epochs"]), "--min-lr", str(data["min_lr"]),
               "--size", str(data["image_size"]), "--loss", data["loss"],
               "--patience", str(data["patience"]), "--seed", str(data["seed"]),
               "--out", str(run_dir), "--run-name", safe_name]
    if data["oversample"]:
        command.append("--sampler")
        if data["samples_per_epoch"] > 0:
            command.extend(["--samples-per-epoch", str(data["samples_per_epoch"])])
    if not data["augmentation"]:
        command.append("--no-augmentation")
    config_path.write_text(json.dumps({"run_id": run_id, "label": f"{arch} · {safe_name}",
                                       "command": command, "project_root": str(ROOT),
                                       "run_dir": str(run_dir), "log_path": str(log_path),
                                       "status_path": str(status_path), "arch": arch}, indent=2), encoding="utf-8")
    status_path.write_text(json.dumps({"status": "starting", "run_id": run_id,
                                       "started_at": datetime.now(timezone.utc).isoformat()}, indent=2), encoding="utf-8")
    worker = ML_DIR / "training" / "training_job.py"
    launch = [sys.executable, "-u", str(worker), "--job-config", str(config_path)]
    kwargs = {"cwd": str(ROOT), "stdin": subprocess.DEVNULL,
              "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        kwargs["start_new_session"] = True
    subprocess.Popen(launch, **kwargs)
    return {"label": f"{arch} · {safe_name}", "arch": arch, "run_dir": str(run_dir),
            "log_path": str(log_path), "status_path": str(status_path)}


page = st.segmented_control(
    "Workspace", ["Training and tuning", "Model comparison", "Image prediction"],
    default="Training and tuning", key="research_workspace", width="stretch", required=True,
)

if page == "Training and tuning":
    st.header("Training lifecycle")
    st.caption(
        "Validate source images and patient-level splits before training. Each run saves its configuration, "
        "training history, metrics, plots, and best validation checkpoint in a separate folder."
    )
    data_root_text = st.text_input("Combined dataset folder", str(ROOT / "data/combined_datasets"), key="training_data_root")
    seed = st.number_input("Random seed", min_value=0, max_value=2**31 - 1, value=42, step=1, key="training_seed")
    data_root = Path(data_root_text).expanduser()
    if st.button("Validate dataset and preview splits", icon=":material/fact_check:"):
        try:
            with st.spinner("Loading metadata, validating image files, and creating patient-level splits…"):
                st.session_state["dataset_report"] = inspect_dataset(str(data_root.resolve()), int(seed), time.time_ns())
                st.session_state["dataset_report_error"] = None
        except Exception as exc:
            st.session_state["dataset_report"] = None
            st.session_state["dataset_report_error"] = str(exc)
    report = st.session_state.get("dataset_report")
    report_error = st.session_state.get("dataset_report_error")
    if report_error:
        st.error(f"Dataset validation failed: {report_error}")
    if report and report.get("data_root") == str(data_root.resolve()):
        st.success(f"Validated {report['images']:,} usable images. Split seed: {report['seed']}.")
        st.dataframe(pd.DataFrame(report["split_sizes"]), hide_index=True, alt="Training, validation, and test split sizes and patient counts")
        if report["audit"]:
            st.dataframe(pd.DataFrame(report["audit"]), hide_index=True, alt="Dataset file and label validation summary")
        with st.expander("Class counts in each patient split"):
            st.dataframe(pd.DataFrame(report["class_counts"]), hide_index=True, alt="Image counts for every class in train, validation, and test")
        if report["split_audit"]:
            st.json(report["split_audit"])
    elif report:
        st.info("The dataset folder changed. Run validation again to preview its split.")

    st.subheader("Training and hyperparameter tuning")
    st.caption(
        "Change learning rates, image size, loss, batch size, or other settings between named runs. "
        "Compare candidates by validation macro-F1; use held-out test metrics for final reporting, not tuning."
    )
    active_job = st.session_state.get("active_training_job")
    active_state = load_job(active_job.get("status_path")) if active_job else None
    running = bool(active_state and active_state.get("status") in ("starting", "running"))
    with st.form("training_configuration", border=True):
        col1, col2 = st.columns(2)
        with col1:
            arch = st.selectbox("Model architecture", ARCHS, index=ARCHS.index("efficientnet_b0"))
            run_name = st.text_input("Run name", value="baseline", help="Use a new name for each hyperparameter experiment.")
            epochs = st.number_input("Maximum epochs", min_value=1, max_value=300, value=8, step=1)
            batch_size = st.number_input("Batch size", min_value=1, max_value=512, value=32, step=1)
            image_size = st.selectbox("Input image size", [128, 160, 192, 224, 256, 320], index=3)
        with col2:
            head_lr = st.number_input("Head learning rate", min_value=0.000001, max_value=0.1, value=0.001, format="%.6f")
            backbone_lr = st.number_input("Fine-tuning learning rate", min_value=0.000001, max_value=0.1, value=0.0001, format="%.6f")
            min_lr = st.number_input("Scheduler minimum learning rate", min_value=0.00000001, max_value=0.01, value=0.000001, format="%.8f")
            freeze_epochs = st.number_input("Head-only warmup epochs", min_value=0, max_value=299, value=2, step=1)
            patience = st.number_input("Early-stopping patience", min_value=1, max_value=100, value=6, step=1)
        loss = st.selectbox("Class-balanced loss", ["focal", "weighted_ce", "ce"], index=0)
        oversample = st.checkbox("Oversample minority classes", value=False)
        samples_per_epoch = st.number_input("Oversampled examples per epoch (0 = training-set size)", min_value=0, max_value=1000000, value=0, step=1000, disabled=not oversample)
        augmentation = st.checkbox("Use image augmentation", value=True)
        submitted = st.form_submit_button("Start training", type="primary", icon=":material/play_arrow:", disabled=running, width="stretch")
    if submitted:
        if not data_root.is_dir():
            st.error(f"Dataset folder does not exist: {data_root}")
        elif int(freeze_epochs) >= int(epochs):
            st.error("Head-only warmup epochs must be less than the maximum epoch count.")
        elif float(min_lr) > min(float(head_lr), float(backbone_lr)):
            st.error("Scheduler minimum learning rate must not exceed either initial learning rate.")
        elif running:
            st.warning("Wait for the active training job to finish before starting another job in this session.")
        else:
            try:
                st.session_state["active_training_job"] = start_training_job({
                    "arch": arch, "run_name": run_name, "data_root": data_root.resolve(),
                    "epochs": int(epochs), "batch_size": int(batch_size), "image_size": int(image_size),
                    "head_lr": float(head_lr), "backbone_lr": float(backbone_lr), "min_lr": float(min_lr),
                    "freeze_epochs": int(freeze_epochs), "patience": int(patience), "loss": loss,
                    "oversample": oversample, "samples_per_epoch": int(samples_per_epoch),
                    "augmentation": augmentation, "seed": int(seed),
                })
                st.success("Training job started. It writes a separate checkpoint and log under the runs folder.")
            except Exception as exc:
                st.error(f"Could not start training: {exc}")
    if running:
        st.info("A training run is in progress. Starting a second run is disabled in this browser session.")
    show_job(st.session_state.get("active_training_job"))

elif page == "Model comparison":
    st.header("Model comparison")
    model_roots = [RUN_ROOT, ACTIVE_MODELS.resolve()]
    root_paths = tuple(dict.fromkeys(str(path.resolve()) for path in model_roots))
    results = load_completed_runs(root_paths, inventory([Path(path) for path in root_paths]))
    if not results:
        st.info("No completed evaluation files were found. Train a model first; this page never shows placeholder scores.")
        st.caption("Supported architectures: " + ", ".join(ARCHS))
    else:
        frame = comparison_frame(results)
        cohorts = {}
        for label, run in results.items():
            cohort = cohorts.setdefault(run["cohort_id"], {
                "label": run["cohort_label"], "verified": run["cohort_verified"], "runs": [],
            })
            cohort["runs"].append(label)
        cohort_ids = list(cohorts)
        default_cohort = max(cohort_ids, key=lambda key: len(cohorts[key]["runs"]))
        selected_cohort = st.selectbox(
            "Rank within a matching dataset and label set",
            cohort_ids,
            index=cohort_ids.index(default_cohort),
            format_func=lambda key: f"{cohorts[key]['label']} · {len(cohorts[key]['runs'])} runs",
        )
        cohort = cohorts[selected_cohort]
        cohort_frame = frame[frame["Experiment cohort"] == cohort["label"]]
        eligible = cohort_frame.dropna(subset=["Validation macro-F1 (%)"])
        if cohort["verified"] and eligible["Architecture"].nunique() >= 2 and not eligible.empty:
            best = eligible.sort_values("Validation macro-F1 (%)", ascending=False).iloc[0]
            st.subheader(f"Top candidate by validation macro-F1: {best['Model / run']} · {best['Validation macro-F1 (%)']:.2f}%")
        else:
            st.info("No cross-model winner is asserted for this cohort. Matching dataset, split, and class fingerprints are required.")
        st.caption(
            "Validation macro-F1 ranks candidate checkpoints inside the selected cohort. Test-set scores are held-out reporting metrics. "
            "This ranks trained configurations; it does not isolate architecture effects when training settings differ."
        )
        with st.container(horizontal=True):
            st.metric("Completed runs", len(results), border=True)
            st.metric("Architectures supported", len(ARCHS), border=True)
            st.metric("Validation set used for ranking", "Macro-F1", border=True)
        st.dataframe(frame.sort_values(
            ["Experiment cohort", "Validation macro-F1 (%)"],
            ascending=[True, False], na_position="last",
        ), hide_index=True, alt="All completed model runs, grouped by compatible dataset and label fingerprints")
        st.download_button("Download comparison CSV", frame.to_csv(index=False), "dermai_model_comparison.csv",
                           mime="text/csv", icon=":material/download:")
        metric_options = ["Accuracy (%)", "Precision macro (%)", "Recall / sensitivity macro (%)",
                          "Specificity macro (%)", "F1 macro (%)", "Balanced accuracy (%)", "AUC-ROC macro OvR (%)",
                          "Matthews correlation coefficient"]
        selected_metrics = st.multiselect("Metrics to compare", metric_options,
                                          default=["Accuracy (%)", "F1 macro (%)", "Balanced accuracy (%)"])
        if selected_metrics:
            st.bar_chart(frame.set_index("Model / run")[selected_metrics],
                         alt="Held-out accuracy, precision, sensitivity, specificity, F1, balanced accuracy, and ROC-AUC by run")

        selected_run = st.selectbox("Inspect run details", list(results), key="comparison_run")
        run = results[selected_run]
        metrics = run["metrics"]
        test = metrics.get("test") or {}
        run_dir = Path(run["run_dir"])
        checkpoint = run_dir / f"{run['arch']}.pt"
        st.subheader(f"{run['arch']} · {metrics.get('run_name') or run_dir.name}")
        checkpoint_size = f" · {checkpoint.stat().st_size / (1024 * 1024):.1f} MB" if checkpoint.is_file() else " · checkpoint file unavailable"
        st.caption(f"Best checkpoint: {checkpoint}{checkpoint_size}")
        with st.container(horizontal=True):
            st.metric("Accuracy", f"{metric_value(test.get('accuracy')):.2f}%" if test.get("accuracy") is not None else "N/A", border=True)
            st.metric("Balanced accuracy", f"{metric_value(test.get('balanced_accuracy')):.2f}%" if test.get("balanced_accuracy") is not None else "N/A", border=True)
            st.metric("Macro-F1", f"{metric_value(test.get('macro_f1')):.2f}%" if test.get("macro_f1") is not None else "N/A", border=True)
            st.metric("AUC-ROC", f"{metric_value(test.get('macro_auc_ovr')):.2f}%" if test.get("macro_auc_ovr") is not None else "N/A", border=True)
        plot_cols = st.columns(2)
        for col, filename, alt in (
            (plot_cols[0], f"{run['arch']}.confusion.png", f"Confusion matrix plot for {run['arch']}"),
            (plot_cols[1], "roc_curves.png", f"One-versus-rest ROC curves for {run['arch']}"),
        ):
            image_path = run_dir / filename
            if image_path.is_file():
                col.image(str(image_path), caption=filename, alt=alt)
        for filename, alt in (("precision_recall_curves.png", f"Precision-recall curves for {run['arch']}"),
                              ("training_history.png", f"Training and validation history for {run['arch']}")):
            image_path = run_dir / filename
            if image_path.is_file():
                st.image(str(image_path), caption=filename, alt=alt)
        if test.get("confusion_matrix"):
            st.checkbox("Show numeric confusion matrix", key="show_confusion_matrix")
            if st.session_state.get("show_confusion_matrix"):
                classes = metrics.get("classes") or [str(i) for i in range(len(test["confusion_matrix"]))]
                matrix = pd.DataFrame(test["confusion_matrix"], index=classes, columns=classes)
                st.dataframe(matrix, alt=f"Actual-by-predicted confusion matrix counts for {run['arch']}")
        per_class = test.get("per_class") or {}
        if per_class:
            records = []
            for class_name, values in per_class.items():
                records.append({
                    "Class": class_name,
                    "Support": values.get("support"),
                    "Precision (%)": metric_value(values.get("precision")),
                    "Sensitivity / recall (%)": metric_value(values.get("recall_sensitivity")),
                    "Specificity (%)": metric_value(values.get("specificity")),
                    "F1 (%)": metric_value(values.get("f1")),
                    "AUC-ROC OvR (%)": metric_value(values.get("auc_ovr")),
                    "TP": values.get("tp"), "FP": values.get("fp"), "FN": values.get("fn"), "TN": values.get("tn"),
                })
            st.subheader("Per-class test metrics")
            st.dataframe(pd.DataFrame(records), hide_index=True, alt=f"Per-class test precision, sensitivity, specificity, F1, AUC, and confusion counts for {run['arch']}")
            with st.expander("Inspect one-vs-rest confusion matrix by class"):
                selected_class = st.selectbox("Positive class", list(per_class), key=f"class_confusion_{selected_run}")
                values = per_class[selected_class]
                binary_matrix = values.get("confusion_matrix_ovr") or [
                    [values.get("tn", 0), values.get("fp", 0)],
                    [values.get("fn", 0), values.get("tp", 0)],
                ]
                matrix_frame = pd.DataFrame(
                    binary_matrix,
                    index=[f"Actual: not {selected_class}", f"Actual: {selected_class}"],
                    columns=["Predicted: not class", f"Predicted: {selected_class}"],
                )
                st.caption("One-vs-rest counts; the selected disease is the positive class.")
                st.dataframe(matrix_frame, alt=f"One-vs-rest confusion matrix for {selected_class}")
        history_path = run_dir / "history.csv"
        if history_path.is_file():
            history = pd.read_csv(history_path)
            columns = [name for name in ("train_loss", "val_loss", "val_macro_f1", "val_balanced_acc") if name in history]
            if columns and "epoch" in history:
                st.subheader("Training history")
                st.line_chart(history.set_index("epoch")[columns], alt=f"Loss and validation metrics across epochs for {run['arch']}")

elif page == "Image prediction":
    st.header("Image prediction")
    roots = [RUN_ROOT, ACTIVE_MODELS.resolve()]
    root_paths = tuple(dict.fromkeys(str(path.resolve()) for path in roots))
    results = load_completed_runs(root_paths, inventory([Path(path) for path in root_paths]))
    predictable = {label: run for label, run in results.items()
                   if (Path(run["run_dir"]) / f"{run['arch']}.pt").is_file()}
    if not predictable:
        st.info("No model checkpoints with completed evaluation metrics are available for prediction.")
    else:
        upload = st.file_uploader("Choose a JPG or PNG image", type=["jpg", "jpeg", "png"])
        selected = st.selectbox("Prediction model", list(predictable))
        mode = st.segmented_control("Prediction mode", ["Selected model", "All available models"],
                                    default="Selected model", key="prediction_mode", required=True)
        st.caption("Predictions are experimental screening information, not a diagnosis.")
        if upload and st.button("Predict", type="primary", icon=":material/analytics:"):
            from predict import predict_one
            targets = list(predictable.items()) if mode == "All available models" else [(selected, predictable[selected])]
            suffix = Path(upload.name).suffix.lower() or ".jpg"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp:
                temp.write(upload.getvalue())
                image_path = Path(temp.name)
            try:
                with st.spinner("Running model inference…"):
                    predictions = []
                    for label, run in targets:
                        checkpoint = Path(run["run_dir"]) / f"{run['arch']}.pt"
                        result = predict_one(image_path, checkpoint)
                        predictions.append({
                            "Model / run": label,
                            "Predicted class": result["predicted_class"],
                            "Confidence (%)": metric_value(result["confidence"]),
                            "Top 3": ", ".join(f"{item['class']} ({item['probability']:.1%})" for item in result["probabilities"][:3]),
                        })
                st.dataframe(pd.DataFrame(predictions), hide_index=True, alt="Image prediction results for selected trained models")
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
            finally:
                image_path.unlink(missing_ok=True)
