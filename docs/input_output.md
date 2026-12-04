# Input and output formats

## Tasks and slides

An inference call processes a single case. `--wsi` accepts one or multiple file
paths from that same case. The question includes the diagnostic scope and every
answer option, or report-generation instructions. Known organ context is provided
separately with `--organ`. Task files are UTF-8 plain text.

Store training labels in the CSV manifest used by the offline policy learner.

## Measured array ST

For measured ST, provide one registered histology image, a tab-separated count
matrix and a coordinate CSV per run. Use a regular array with spot IDs in the form
`rowxcolumn`.

Example count matrix, optionally gzip-compressed:

```text
spot_id\tENSG00000148773\tENSG00000119888
1x1\t12\t30
1x2\t6\t21
2x1\t15\t8
```

Use actual tabs as separators and raw, unnormalized counts as values. Gene columns
use Ensembl identifiers, optionally with version suffixes. Provide a separate JSON
vocabulary mapping gene symbols to Ensembl IDs.

Example coordinate CSV:

```csv
spot_id,X,Y
1x1,500,500
1x2,900,500
2x1,500,900
```

Set `X` and `Y` to spot centers in the supplied image's level-0 pixel coordinates.
Assign a unique ID to each spot and match at least 95% of coordinate IDs to
count-matrix rows. Use finite, nonnegative counts and a positive total count for
every matched spot.

The adapter applies `log1p(count / total_counts_for_spot * 10000)`, using all
measured genes in the denominator. Signature design uses the available genes, and
registered spot measurements supply the expression input for regional retrieval
and reasoning. The array metadata specifies a 200-micrometer pitch and a
100-micrometer capture diameter. For another assay geometry, update the reader and
array metadata to match the assay.

Supply verified image calibration in both `measured_expression.mpp` and the
TRIDENT MPP settings, as illustrated in `examples/measured_st.yaml`. Image crops
are centered on spots and resampled to the configured patch size at the 20x
reference scale. Use the patch size and MPP to determine image crop dimensions,
and use the assay's capture diameter to describe the molecular measurement area.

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
available. Open the patch and slide paths recorded in the result to inspect the
regional evidence. Keep the referenced input and cache files available at the
recorded paths.

Read `status` to check whether inference reached sufficient evidence, returned an
explicitly forced choice, or ended with incomplete processing. For forced-choice
outputs, review the evidence-sufficiency and missing-evidence fields alongside
the answer. For incomplete processing, inspect `pipeline.log` and address the
reported issue before rerunning the case.

## Static signatures

To reuse a fixed set of signatures, set `signature_designer.frozen_signatures`
in an overlay:

```yaml
signature_designer:
  frozen_signatures:
    epithelial_context:
      genes: [EPCAM, KRT8, KRT18, KRT19]
      aggregation: mean
      rationale: Epithelial tissue context
```

Choose genes present in the selected expression vocabulary. Use the frozen
training signatures included in a learned policy to apply its numerical
thresholds. Recalibrate thresholds when changing the gene set, aggregation rule
or expression normalization.
