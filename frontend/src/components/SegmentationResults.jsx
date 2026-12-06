export default function SegmentationResults({ result }) {
  if (!result) return null;

  return (
    <section className="panel segmentation-results" aria-live="polite">
      <span className="eyebrow">{result.mode === "external_model" ? "EXTERNAL MODEL MASK" : "HEURISTIC CANDIDATE MASKS"}</span>
      <h3>Skin region and lesion candidates</h3>
      <p className="muted">{result.warning}</p>
      <p className="muted">
        Method: {result.method} · {result.candidate_count} candidate{result.candidate_count === 1 ? "" : "s"} ·
        {" "}{result.image_size?.width} × {result.image_size?.height} standardized pixels
      </p>
      {result.model?.kind === "external_unet" && (
        <p className="muted">
          Checkpoint: {result.model.version}; device: {result.model.device}; probability calibration: not established.
        </p>
      )}

      <div className="segmentation-preview-grid">
        <figure>
          <img src={result.sourceImageUrl} alt="Canonical unenhanced standardized source image" />
          <figcaption>Canonical unenhanced source</figcaption>
        </figure>
        <figure>
          <img src={result.overviewOverlayUrl} alt="Overview overlay showing skin region and candidate masks" />
          <figcaption>Skin and candidate overlay</figcaption>
        </figure>
        <figure>
          <img src={result.skinRegion?.maskUrl} alt="Heuristic visible-skin region binary mask" />
          <figcaption>Heuristic skin region mask · {result.skinRegion?.status}</figcaption>
        </figure>
        <figure>
          <img src={result.skinRegion?.overlayUrl} alt="Visible-skin region overlay on the source image" />
          <figcaption>Skin region overlay</figcaption>
        </figure>
      </div>

      {result.candidates?.length ? (
        <div className="segmentation-candidates">
          {result.candidates.map((candidate) => (
            <article className="segmentation-candidate" key={candidate.id}>
              <h4>{candidate.id}</h4>
              <p className="muted">
                Box: x={candidate.bounding_box.x}, y={candidate.bounding_box.y},
                {" "}{candidate.bounding_box.width} × {candidate.bounding_box.height} px
              </p>
              <p className="muted">
                ROI: x={candidate.roi_coordinates.x}, y={candidate.roi_coordinates.y},
                {" "}{candidate.roi_coordinates.width} × {candidate.roi_coordinates.height} px
                {" "}(coordinates relative to the standardized source)
              </p>
              <p className="muted">
                Mask area: {candidate.area_px} px ({(candidate.area_ratio * 100).toFixed(2)}%).
                {candidate.mask_quality?.heuristic_contrast_score != null
                  ? ` Heuristic contrast score: ${candidate.mask_quality.heuristic_contrast_score} (uncalibrated).`
                  : " Probability confidence is not calibrated."}
              </p>
              <div className="segmentation-preview-grid">
                <figure>
                  <img src={candidate.overlayUrl} alt={`${candidate.id} mask overlay and bounding box`} />
                  <figcaption>Candidate overlay</figcaption>
                </figure>
                <figure>
                  <img src={candidate.maskUrl} alt={`${candidate.id} binary mask`} />
                  <figcaption>Binary mask</figcaption>
                </figure>
                <figure>
                  <img src={candidate.roiUrl} alt={`${candidate.id} ROI crop with surrounding context`} />
                  <figcaption>ROI with context</figcaption>
                </figure>
              </div>
            </article>
          ))}
        </div>
      ) : (
        <p className="muted">No candidate regions passed the configured proposal threshold.</p>
      )}
    </section>
  );
}
