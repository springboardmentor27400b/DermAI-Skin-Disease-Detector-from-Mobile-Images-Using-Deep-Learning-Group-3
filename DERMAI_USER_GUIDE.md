# DermAI User Guide

DermAI is an experimental skin-image workflow for research and learning. It does not diagnose disease, provide validated risk, or replace professional medical care. Use only de-identified or synthetic examples in this student project unless the appropriate data authorization is in place.

## Sign in and choose a role

Register a general-user account from the public registration page, then sign in. Other supported roles are clinician, researcher, data scientist, and administrator. The administrator assigns clinicians to cases. Each role sees only the workflows allowed for that role.

## Patient or general user

1. Create a case and select a body location if you want to record one.
2. Upload a skin image or capture one from a supported browser. Review image-quality feedback; it describes photographic properties and does not assess medical suitability.
3. Use the image workbench to crop or rotate before attaching an image. The selected source is retained separately when the upload flow supplies it; the preprocessed image is used by the analysis workflow.
4. Open an assigned case to review original and preprocessed images, saved segmentation output where available, and any saved model result. Heuristic localization is labeled experimental. A segmentation mask is displayed only when a saved artifact exists.
5. Open Prediction History to filter saved analyses by date, compare two saved records, review follow-up plans, and download PDF, JSON, or CSV reports. Exports use saved records and do not rerun inference.
6. Use Notifications to read in-app analysis, poor-photo-quality, and follow-up updates. The inbox does not send email or text messages.

## Clinician

Open assigned cases from the dashboard or case directory. Inspect the source and processed images, saved prediction details, segmentation artifacts, and Grad-CAM visualization when available. Grad-CAM is qualitative and does not confirm lesion boundaries or medical correctness. Add clinical notes or a follow-up plan only within the assigned case. Follow-up status changes are recorded in the case history.

## Researcher

Use Data Explore for de-identified case summaries and aggregate project information. Identifiable case records, patient names, contact details, and clinical notes are not available from the researcher view.

## Data scientist

Use Data Explore to inspect aggregate image and analysis metadata, saved training/evaluation artifacts, model comparisons, and the read-only model registry. Validation metrics are reported as experimental results. A checkpoint shown as present has not necessarily been validated for loading or deployment.

## Administrator

Use the case directory to assign clinicians, the dashboard for aggregate platform activity, and Model Registry to record an audit snapshot for an existing local model run. Registration does not activate, deploy, replace, or roll back a model.

## Results and limitations

- A missing classifier checkpoint produces an unavailable prediction state. Real-image inference is optional and requires an explicitly configured compatible local checkpoint.
- Displayed model scores are uncalibrated model outputs, not medical probabilities.
- Clinical risk is unavailable because validated severity labels and approved rules are not present.
- Normal/abnormal classification, SHAP, and validated lesion segmentation are not provided.
- The current project has no automatic in-app follow-up scheduler and sends no email or SMS.
- Browser downloads, live mobile layouts, zoomed crop gestures, and authenticated end-to-end workflows require manual verification in the supported deployment environment.

## Local setup

Follow the repository [README](README.md) for local development setup. The Compose and cloud deployment steps are postponed; Docker and production infrastructure are not verified by this guide.
