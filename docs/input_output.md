# Input and output formats

## Tasks and slides

An inference call processes a single case. `--wsi` accepts one or multiple file
paths from that same case. The question includes the diagnostic scope and every
answer option, or report-generation instructions. Known organ context is provided
separately with `--organ`. Task files are UTF-8 plain text.

The program never needs a reference label for inference. Training labels belong in
the offline policy-learning manifest, not in task text or caption context.

## Measured array ST

The measured-expression adapter expects a registered histology image, a tab-separated
count matrix and a coordinate CSV. It is an adapter for a regular array with spot
IDs of the form `rowxcolumn`, not a reader for arbitrary spatial-omics file formats.

Example count matrix, optionally gzip-compressed:

```text
spot_id\tENSG00000148773\tENSG00000119888
1x1\t12\t30
1x2\t6\t21
2x1\t15\t8
```

The separators above denote actual tabs. Genes are Ensembl identifiers, optionally
with version suffixes. The separate JSON vocabulary maps symbols to Ensembl IDs.
Do not supply already log-transformed or scaled expression as raw counts.

Example coordinate CSV:

```csv
spot_id,X,Y
1x1,500,500
1x2,900,500
2x1,500,900
```

`X` and `Y` are spot centers in the registered image's level-0 pixel coordinates.
The registration must match the supplied image. Spot IDs must be unique. At least
95% of coordinate IDs must match count-matrix rows. Counts must be finite and
nonnegative, with a positive total count for every matched spot.

The adapter applies `log1p(count / total_counts_for_spot * 10000)`, using all
measured genes in the denominator. It restricts signature design to available
genes, skips GigaPath/STPath expression prediction, and preserves the same regional
evidence and reasoning interfaces. No expression is imputed outside registered
spots. The array provenance assumes a 200-micrometer pitch and 100-micrometer
capture diameter. Other assay geometries require an adapted reader and provenance,
not merely renamed files.

Supply verified image calibration in both `measured_expression.mpp` and the
TRIDENT MPP settings, as illustrated in `examples/measured_st.yaml`. Image crops
are centered on spots and resampled to the configured patch size at the 20x
reference scale. The crop footprint is not the molecular capture footprint.
Multi-slide measured-ST inference is not supported by this adapter.

## Output layout

```text
case_output/
  run_config.yaml
  pipeline.log
  trident/
  patches/
  stpath/
    active_signatures.json
    signature_designer_result.json
    gene_predictions.json
    signature_scores.json
    wsi_signature_summary.json
  iterations/
  final/
    final_result.json
    final_report.md
```

Multi-slide runs additionally retain a slide manifest, per-slide preprocessing
under `slides/`, and `multislide_patches.json`. ROI identifiers are unique within
the case. Slide identifiers disambiguate coordinates across sections.

The final result includes `task`, `status`, `final_answer`, `reasoning`,
`missing_evidence` and `rois`. ROI records include retrieval route, coordinates,
magnification, patch path, morphology description and signature measurements when
available. Preserve the associated patch and slide files to inspect regional
evidence. Absolute paths in *runtime outputs* refer to the local inputs and caches.
They are not portable patient-data bundles.

The output statuses distinguish sufficient evidence, explicitly forced choice and
incomplete processing. Do not interpret an incomplete case as a negative diagnosis.
If forced choice is enabled, inspect the evidence-sufficiency and missing-evidence
fields independently of the returned answer.

## Static signatures

To reuse a fixed catalog without another design request, set
`signature_designer.frozen_signatures` in an overlay:

```yaml
signature_designer:
  frozen_signatures:
    epithelial_context:
      genes: [EPCAM, KRT8, KRT18, KRT19]
      aggregation: mean
      rationale: Epithelial tissue context
```

Frozen genes must be present in the selected expression vocabulary. Policy-learning
outputs can freeze the training signature definitions to preserve the meaning of
learned thresholds. Never transfer a numerical threshold to a different gene set,
aggregation rule or expression normalization without recalibration.
