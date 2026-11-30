
import { useCallback, useEffect, useState } from "react";
import { Activity, CheckCircle, Play, RefreshCw } from "lucide-react";
import {
  api,
  type ClassificationModelName,
  type ClassificationModelStatus,
  type ClassificationJob,
  type ClassificationExperiment,
  type ClassificationComparison,
  type ClassificationCandidate,
  type ClassificationEvaluation,
  type ClassificationTrainingRequest,
} from "@/lib/api";

const modelNames: ClassificationModelName[] = [
  "resnet50",
  "densenet121",
  "efficientnet_b0",
  "mobilenet_v3_large",
  "convnext_tiny",
  "vit_b_16",
  "swin_t",
];

function modelLabel(name: string) {
  const labels: Record<string, string> = {
    resnet50: "ResNet50",
    densenet121: "DenseNet121",
    efficientnet_b0: "EfficientNet-B0",
    mobilenet_v3_large: "MobileNetV3-Large",
    convnext_tiny: "ConvNeXt-Tiny",
    vit_b_16: "Vision Transformer (ViT-B/16)",
    swin_t: "Swin Transformer (Swin-T)",
  };
  return labels[name] ?? name;
}

function percent(value: number | null | undefined) {
  return typeof value === "number"
    ? `${(value * 100).toFixed(2)}%`
    : "-"
}

export function ClassificationWorkbench() {
  const [models, setModels] = useState<
    Partial<Record<ClassificationModelName, ClassificationModelStatus>>
  >({});

  const [jobs, setJobs] = useState<ClassificationJob[]>([]);
  const [experiments, setExperiments] = useState<ClassificationExperiment[]>([]);
  const [comparison, setComparison] = useState<ClassificationComparison[]>([]);
  const [candidate, setCandidate] = useState<ClassificationCandidate | null>(null);
  const [evaluation, setEvaluation] = useState<ClassificationEvaluation | null>(null);

  // General training settings
  const [epochs, setEpochs] = useState(5);
  const [batchSize, setBatchSize] = useState(8);

  // Feature 1: Transfer Learning
  const [pretrained, setPretrained] = useState(true);

  // Feature 2: Fine-Tuning
  const [finetuningStrategy, setFinetuningStrategy] = useState<
    "feature_extraction" | "partial_finetune" | "full_finetune"
  >("feature_extraction");

  const [unfreezeLastN, setUnfreezeLastN] = useState(1);

  // Feature 3: Focal Loss
  // Feature 4: Weighted Loss
  const [lossType, setLossType] = useState<"cross_entropy" | "focal">(
    "cross_entropy"
  );

  const [useClassWeights, setUseClassWeights] = useState(true);
  const [focalGamma, setFocalGamma] = useState(2.0);

  // Feature 5: Balanced Sampling
  const [useBalancedSampling, setUseBalancedSampling] = useState(false);

  // Existing experiment settings
  const [selectedRun, setSelectedRun] = useState("");
  const [evaluationSplit, setEvaluationSplit] = useState<"validation" | "test">(
    "test"
  );

  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");

  const refreshData = useCallback(async () => {
    try {
      const [
        modelData,
        jobData,
        experimentData,
        comparisonData,
        candidateData,
      ] = await Promise.all([
        api.classificationModels(),
        api.classificationJobs(),
        api.classificationExperiments(),
        api.classificationComparison(),
        api.classificationCandidate(),
      ]);

      setModels(modelData.models);
      setJobs(jobData.jobs);
      setExperiments(experimentData.experiments);
      setComparison(comparisonData.comparison);
      setCandidate(candidateData.candidate);

      setSelectedRun((current) =>
        current ||
        experimentData.experiments.find(
          (item) => item.status === "completed"
        )?.run_id ||
        ""
      );

      setError("");
    } catch (cause) {
      setError(
        cause instanceof Error
          ? cause.message
          : "Could not load classification data."
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshData();

    const timer = window.setInterval(
      () => void refreshData(),
      5000
    );

    return () => window.clearInterval(timer);
  }, [refreshData]);

  // All selected Module 7 settings are sent to the backend.
  const trainingRequest: ClassificationTrainingRequest = {
    epochs,
    batch_size: batchSize,

    // Feature 1: Transfer Learning
    pretrained,

    // Feature 2: Fine-Tuning
    fine_tune: finetuningStrategy !== "feature_extraction",
    finetuning_strategy: finetuningStrategy,
    unfreeze_last_n: unfreezeLastN,

    // Features 3 and 4: Loss Functions
    loss_type: lossType,
    use_class_weights: useClassWeights,
    focal_gamma: focalGamma,

    // Feature 5: Balanced Sampling
    use_balanced_sampling: useBalancedSampling,
  };

  async function startTraining(modelName: ClassificationModelName) {
    setBusy(true);
    setError("");
    setMessage("");

    try {
      const job = await api.trainClassificationModel(
        modelName,
        trainingRequest
      );

      setMessage(
        `Training job started for ${modelLabel(modelName)}. Job ID: ${job.job_id}`
      );

      await refreshData();
    } catch (cause) {
      setError(
        cause instanceof Error
          ? cause.message
          : "Could not start model training."
      );
    } finally {
      setBusy(false);
    }
  }

  async function startAllTraining() {
    setBusy(true);
    setError("");
    setMessage("");

    try {
      const job = await api.trainAllClassificationModels(trainingRequest);

      setMessage(
        `Training for all models started. Job ID: ${job.job_id}`
      );

      await refreshData();
    } catch (cause) {
      setError(
        cause instanceof Error
          ? cause.message
          : "Could not start all-model training."
      );
    } finally {
      setBusy(false);
    }
  }

  async function evaluateExperiment() {
    if (!selectedRun) {
      setError("Select a completed experiment first.");
      return;
    }

    setBusy(true);
    setError("");
    setMessage("");

    try {
      const result = await api.evaluateClassificationExperiment(
        selectedRun,
        { split: evaluationSplit }
      );

      setEvaluation(result);
      setMessage(
        `Evaluation completed using the ${evaluationSplit} split.`
      );
    } catch (cause) {
      setError(
        cause instanceof Error
          ? cause.message
          : "Evaluation failed."
      );
    } finally {
      setBusy(false);
    }
  }

  async function selectCandidate() {
    if (!selectedRun) return;

    setBusy(true);
    setError("");
    setMessage("");

    try {
      const result = await api.selectClassificationCandidate(selectedRun);

      setCandidate(result);
      setMessage(
        "Candidate selected and submitted for approval. Production was not changed."
      );

      await refreshData();
    } catch (cause) {
      setError(
        cause instanceof Error
          ? cause.message
          : "Could not select candidate."
      );
    } finally {
      setBusy(false);
    }
  }

  const completedExperiments = experiments.filter(
    (item) => item.status === "completed"
  );

  return (
    <section className="space-y-6">
      <div>
        <p className="text-sm font-semibold uppercase tracking-wide text-primary">
          Module 7
        </p>

        <h2 className="mt-1 font-display text-2xl font-bold text-navy">
          CNN Classification Workbench
        </h2>

        <p className="mt-2 text-sm text-muted-foreground">
          Train, evaluate, and compare experimental classification models.
          These experiments do not automatically replace the production model.
        </p>
      </div>

      {error && (
        <p
          role="alert"
          className="rounded-lg bg-destructive/10 p-3 text-sm text-destructive"
        >
          {error}
        </p>
      )}

      {message && (
        <p
          role="status"
          className="rounded-lg bg-green-50 p-3 text-sm text-green-800"
        >
          {message}
        </p>
      )}

      {/* Module 7 Training Configuration */}
      <div className="card-surface space-y-4 p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h3 className="font-display text-lg font-semibold text-navy">
            Training Configuration
          </h3>

          <button
            type="button"
            onClick={() => void refreshData()}
            disabled={loading || busy}
            className="inline-flex items-center gap-2 rounded-lg border border-border px-3 py-2 text-sm"
          >
            <RefreshCw className="h-4 w-4" />
            Refresh
          </button>
        </div>

        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">

          {/* General: Epochs */}
          <label className="text-sm">
            <span className="mb-1 block text-muted-foreground">
              Epochs
            </span>

            <input
              type="number"
              min={1}
              max={100}
              value={epochs}
              onChange={(event) =>
                setEpochs(Number(event.target.value))
              }
              className="w-full rounded-lg border border-border bg-background p-2"
            />
          </label>

          {/* General: Batch Size */}
          <label className="text-sm">
            <span className="mb-1 block text-muted-foreground">
              Batch Size
            </span>

            <select
              value={batchSize}
              onChange={(event) =>
                setBatchSize(Number(event.target.value))
              }
              className="w-full rounded-lg border border-border bg-background p-2"
            >
              {[4, 8, 16, 32].map((value) => (
                <option key={value} value={value}>
                  {value}
                </option>
              ))}
            </select>
          </label>

          {/* Feature 1: Transfer Learning */}
          <label className="flex items-center gap-2 self-end pb-2 text-sm">
            <input
              type="checkbox"
              checked={pretrained}
              onChange={(event) =>
                setPretrained(event.target.checked)
              }
            />
            Use ImageNet pretrained weights
          </label>

          {/* Feature 2: Fine-Tuning */}
          <label className="text-sm">
            <span className="mb-1 block text-muted-foreground">
              Fine-Tuning Strategy
            </span>

            <select
              value={finetuningStrategy}
              onChange={(event) =>
                setFinetuningStrategy(
                  event.target.value as
                    | "feature_extraction"
                    | "partial_finetune"
                    | "full_finetune"
                )
              }
              className="w-full rounded-lg border border-border bg-background p-2"
            >
              <option value="feature_extraction">
                Feature Extraction
              </option>

              <option value="partial_finetune">
                Partial Fine-Tuning
              </option>

              <option value="full_finetune">
                Full Fine-Tuning
              </option>
            </select>
          </label>

          {/* Fine-Tuning Configuration */}
          <label className="text-sm">
            <span className="mb-1 block text-muted-foreground">
              Layers to Unfreeze (Partial Fine-Tuning)
            </span>

            <input
              type="number"
              min={1}
              max={20}
              value={unfreezeLastN}
              disabled={finetuningStrategy !== "partial_finetune"}
              onChange={(event) =>
                setUnfreezeLastN(Number(event.target.value))
              }
              className="w-full rounded-lg border border-border bg-background p-2 disabled:opacity-50"
            />
          </label>

          {/* Feature 3: Focal Loss */}
          <label className="text-sm">
            <span className="mb-1 block text-muted-foreground">
              Loss Function
            </span>

            <select
              value={lossType}
              onChange={(event) =>
                setLossType(
                  event.target.value as "cross_entropy" | "focal"
                )
              }
              className="w-full rounded-lg border border-border bg-background p-2"
            >
              <option value="cross_entropy">
                Cross Entropy Loss
              </option>

              <option value="focal">
                Focal Loss
              </option>
            </select>
          </label>

          {/* Focal Loss Gamma */}
          <label className="text-sm">
            <span className="mb-1 block text-muted-foreground">
              Focal Loss Gamma
            </span>

            <input
              type="number"
              min={0.1}
              max={10}
              step={0.1}
              value={focalGamma}
              disabled={lossType !== "focal"}
              onChange={(event) =>
                setFocalGamma(Number(event.target.value))
              }
              className="w-full rounded-lg border border-border bg-background p-2 disabled:opacity-50"
            />
          </label>

          {/* Feature 4: Weighted Loss */}
          <label className="flex items-center gap-2 self-end pb-2 text-sm">
            <input
              type="checkbox"
              checked={useClassWeights}
              onChange={(event) =>
                setUseClassWeights(event.target.checked)
              }
            />
            Use Class-Weighted Loss
          </label>

          {/* Feature 5: Balanced Sampling */}
          <label className="flex items-center gap-2 self-end pb-2 text-sm">
            <input
              type="checkbox"
              checked={useBalancedSampling}
              onChange={(event) =>
                setUseBalancedSampling(event.target.checked)
              }
            />
            Enable Balanced Sampling
          </label>

        </div>

        <p className="text-xs text-muted-foreground">
          Transfer learning uses pretrained ImageNet weights. Fine-tuning
          controls which model layers are trainable. Select Cross Entropy
          or Focal Loss, enable class-weighted loss, and use balanced
          sampling to address class imbalance. Training all seven models
          runs sequentially and may take considerable time.
        </p>

        <p className="text-xs text-amber-700">
          Note: Enabling both class-weighted loss and balanced sampling
          together may overcorrect class imbalance. Use one balancing
          method initially.
        </p>

        <button
          type="button"
          onClick={() => void startAllTraining()}
          disabled={busy || loading || epochs < 1 || epochs > 100}
          className="inline-flex items-center gap-2 rounded-lg bg-primary px-4 py-2.5 text-sm font-semibold text-white disabled:opacity-50"
        >
          <Play className="h-4 w-4" />
          Train All Seven Models
        </button>
      </div>

      {/* Available Classification Models */}
      <div>
        <h3 className="mb-3 font-display text-lg font-semibold text-navy">
          Available Classification Models
        </h3>

        {loading ? (
          <p className="card-surface p-4 text-sm text-muted-foreground">
            Loading classification models...
          </p>
        ) : (
          <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
            {modelNames.map((name) => {
              const status = models[name];

              return (
                <article
                  key={name}
                  className="card-surface space-y-3 p-4"
                >
                  <div className="flex items-center justify-between gap-2">
                    <h4 className="font-semibold text-navy">
                      {modelLabel(name)}
                    </h4>

                    {status?.checkpoint_available ? (
                      <span className="text-xs font-medium text-green-700">
                        Checkpoint available
                      </span>
                    ) : (
                      <span className="text-xs text-muted-foreground">
                        Not trained yet
                      </span>
                    )}
                  </div>

                  <p className="text-sm text-muted-foreground">
                    Saved checkpoints: {status?.available_checkpoints ?? 0}
                  </p>

                  {status?.latest_experiment && (
                    <p className="text-sm text-muted-foreground">
                      Latest experiment: {status.latest_experiment.status}
                    </p>
                  )}

                  <button
                    type="button"
                    onClick={() => void startTraining(name)}
                    disabled={
                      busy ||
                      loading ||
                      epochs < 1 ||
                      epochs > 100
                    }
                    className="w-full rounded-lg border border-primary px-3 py-2 text-sm font-semibold text-primary disabled:opacity-50"
                  >
                    Train {modelLabel(name)}
                  </button>
                </article>
              );
            })}
          </div>
        )}
      </div>

      {/* Training Jobs */}
      <div className="card-surface space-y-4 p-5">
        <h3 className="font-display text-lg font-semibold text-navy">
          Training Jobs
        </h3>

        {jobs.length === 0 ? (
          <p className="text-sm text-muted-foreground">
            No training jobs found yet.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[500px] text-left text-sm">
              <thead className="border-b border-border text-muted-foreground">
                <tr>
                  <th className="p-2">Model</th>
                  <th className="p-2">Job Type</th>
                  <th className="p-2">Status</th>
                  <th className="p-2">Started</th>
                  <th className="p-2">Details</th>
                </tr>
              </thead>

              <tbody className="divide-y divide-border">
                {jobs.map((job) => (
                  <tr key={job.job_id}>
                    <td className="p-2">
                      {modelLabel(job.model_name)}
                    </td>
                    <td className="p-2">{job.job_type}</td>
                    <td className="p-2">{job.status}</td>
                    <td className="p-2">
                      {new Date(job.started_at).toLocaleString()}
                    </td>
                    <td className="p-2 text-destructive">
                      {job.error ?? "No error details available"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Experiment History and Evaluation */}
      <div className="card-surface space-y-4 p-5">
        <h3 className="font-display text-lg font-semibold text-navy">
          Experiment History and Evaluation
        </h3>

        {experiments.length === 0 ? (
          <p className="text-sm text-muted-foreground">
            No experiments available yet.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[550px] text-left text-sm">
              <thead className="border-b border-border text-muted-foreground">
                <tr>
                  <th className="p-2">Model</th>
                  <th className="p-2">Status</th>
                  <th className="p-2">Validation Macro F1</th>
                  <th className="p-2">Created</th>
                </tr>
              </thead>

              <tbody className="divide-y divide-border">
                {experiments.map((experiment) => (
                  <tr key={experiment.run_id}>
                    <td className="p-2">
                  {modelLabel(experiment.model_name)}
                    </td>
                    <td className="p-2">{experiment.status}</td>
                    <td className="p-2">
                      {percent(experiment.best_validation_macro_f1)}
                    </td>
                    <td className="p-2">
                      {new Date(experiment.created_at).toLocaleString()}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        <div className="grid gap-3 sm:grid-cols-2">
          <label className="text-sm">
            <span className="mb-1 block text-muted-foreground">
              Completed Experiment
            </span>

            <select
              value={selectedRun}
              onChange={(event) => {
                setSelectedRun(event.target.value);
                setEvaluation(null);
              }}
              className="w-full rounded-lg border border-border bg-background p-2"
            >
              <option value="">Select an experiment</option>

              {completedExperiments.map((experiment) => (
                <option
                  key={experiment.run_id}
                  value={experiment.run_id}
                >
                  {modelLabel(experiment.model_name)}
                </option>
              ))}
            </select>
          </label>

          <label className="text-sm">
            <span className="mb-1 block text-muted-foreground">
              Evaluation Split
            </span>

            <select
              value={evaluationSplit}
              onChange={(event) =>
                setEvaluationSplit(
                  event.target.value as "validation" | "test"
                )
              }
              className="w-full rounded-lg border border-border bg-background p-2"
            >
              <option value="validation">Validation</option>
              <option value="test">Test</option>
            </select>
          </label>
        </div>

        <div className="flex flex-wrap gap-3">
          <button
            type="button"
            onClick={() => void evaluateExperiment()}
            disabled={busy || !selectedRun}
            className="rounded-lg bg-primary px-4 py-2 text-sm font-semibold text-white disabled:opacity-50"
          >
            Evaluate Selected Model
          </button>

          <button
            type="button"
            onClick={() => void selectCandidate()}
            disabled={busy || !selectedRun}
            className="rounded-lg border border-primary px-4 py-2 text-sm font-semibold text-primary disabled:opacity-50"
          >
            Select as Candidate
          </button>
        </div>
      </div>

      {/* Evaluation Results */}
      {evaluation && (
        <div className="card-surface space-y-4 p-5">
          <h3 className="font-display text-lg font-semibold text-navy">
            Evaluation Results - {evaluation.model_name}
          </h3>

          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
            {Object.entries(evaluation.overall).map(([key, value]) => (
              <div
                key={key}
                className="rounded-lg bg-secondary/60 p-3"
              >
                <p className="text-xs capitalize text-muted-foreground">
                  {key.replaceAll("_", " ")}
                </p>

                <p className="mt-1 text-lg font-semibold text-navy">
                  {key === "auc_roc_classes_evaluated" ? value : key === "mcc" || key === "matthews_correlation_coefficient" ? value.toFixed(3) : percent(value)}
                </p>
              </div>
            ))}
          </div>

          <p className="text-sm text-muted-foreground">
            Split: {evaluation.split} | Samples: {evaluation.total_samples}
          </p>

          <h4 className="font-semibold text-navy">
            Per-Class Metrics
          </h4>

          <div className="overflow-x-auto">
            <table className="w-full min-w-[450px] text-left text-sm">
              <thead className="border-b border-border text-muted-foreground">
                <tr>
                  <th className="p-2">Class</th>
                  <th className="p-2">Precision</th>
                  <th className="p-2">Recall</th>
                  <th className="p-2">F1 Score</th>
                  <th className="p-2">TP</th>
                  <th className="p-2">TN</th>
                  <th className="p-2">FP</th>
                  <th className="p-2">FN</th>
                  <th className="p-2">Support</th>
                </tr>
              </thead>

              <tbody className="divide-y divide-border">
                {Object.entries(evaluation.per_class).map(
                  ([name, metrics]) => (
                    <tr key={name}>
                      <td className="p-2">{name}</td>
                      <td className="p-2">
                        {percent(metrics.precision)}
                      </td>
                      <td className="p-2">
                        {percent(metrics.recall)}
                      </td>
                      <td className="p-2">
                        {percent(metrics.f1_score)}
                      </td>
                      <td className="p-2">{metrics.TP}</td>
                      <td className="p-2">{metrics.TN}</td>
                      <td className="p-2">{metrics.FP}</td>
                      <td className="p-2">{metrics.FN}</td>
                      <td className="p-2">{metrics.support}</td>
                    </tr>
                  )
                )}
              </tbody>
            </table>
          </div>

          <h4 className="font-semibold text-navy">
            Confusion Matrix
          </h4>

          <div className="overflow-x-auto">
            <table className="text-center text-xs">
              <thead>
                <tr>
                  <th className="p-2">Actual / Predicted</th>

                  {evaluation.class_names.map((name) => (
                    <th key={name} className="p-2">
                      {name}
                    </th>
                  ))}
                </tr>
              </thead>

              <tbody>
                {evaluation.confusion_matrix.map((row, index) => (
                  <tr key={index}>
                    <th className="p-2 text-left">
                      {evaluation.class_names[index]}
                    </th>

                    {row.map((value, column) => (
                      <td
                        key={column}
                        className="border border-border p-2"
                      >
                        {value}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Model Comparison */}
      <div className="card-surface space-y-4 p-5">
        <h3 className="font-display text-lg font-semibold text-navy">
          Model Comparison
        </h3>

        {comparison.length === 0 ? (
          <p className="text-sm text-muted-foreground">
            Comparison results will appear after model evaluation.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[850px] text-left text-sm">
              <thead className="border-b border-border text-muted-foreground">
                <tr>
                  <th className="p-2">Model</th>
                  <th className="p-2">Accuracy</th>
                  <th className="p-2">Balanced Accuracy</th>
                  <th className="p-2">Macro Precision</th>
                  <th className="p-2">Macro Recall</th>
                  <th className="p-2">Macro F1</th>
                  <th className="p-2">Specificity</th>
                  <th className="p-2">AUC-ROC</th>
                  <th className="p-2">MCC</th>
                </tr>
              </thead>

              <tbody className="divide-y divide-border">
                {comparison.map((item) => (
                  <tr key={item.model_name}>
                    <td className="p-2 font-medium">
                      {modelLabel(item.model_name)}
                    </td>
                    <td className="p-2">{percent(item.accuracy)}</td>
                    <td className="p-2">{percent(item.balanced_accuracy)}</td>
                    <td className="p-2">{percent(item.precision_macro)}</td>
                    <td className="p-2">{percent(item.recall_macro)}</td>
                    <td className="p-2 font-semibold">{percent(item.f1_macro)}</td>
                    <td className="p-2">{percent(item.specificity)}</td>
                    <td className="p-2">{percent(item.auc_roc)}</td>
                    <td className="p-2">
                      {typeof item.mcc === "number" ? item.mcc.toFixed(3) : "ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
      {/* Candidate Model Approval */}
      <div className="card-surface space-y-3 p-5">
        <h3 className="flex items-center gap-2 font-display text-lg font-semibold text-navy">
          <CheckCircle className="h-5 w-5 text-primary" />
          Candidate Model Approval
        </h3>

        {candidate ? (
          <>
            <p className="text-sm text-navy">
              Candidate:{" "}
              <strong>{modelLabel(candidate.model_name)}</strong>
            </p>

            <p className="text-sm text-muted-foreground">
              Status: {candidate.status}
            </p>

            <p className="text-sm text-muted-foreground">
              Production deployment: No
            </p>

            <p className="text-xs text-muted-foreground">
              This selection is awaiting approval. It does not replace
              the production model.
            </p>
          </>
        ) : (
          <p className="text-sm text-muted-foreground">
            No candidate model has been selected.
          </p>
        )}
      </div>

      <p className="flex items-center gap-2 text-xs text-muted-foreground">
        <Activity className="h-4 w-4" />

        Dashboard data refreshes periodically. Model metrics are
        experimental results, not proof of clinical performance.
      </p>
    </section>
  );
}

