# Diagnostic policy learning

Use the offline policy learner to derive diagnostic rules from completed training
inference records and reference labels. Apply the resulting text rules through a
policy configuration while keeping pretrained model weights fixed.

## Training manifest

Prepare a manifest for one diagnostic task, with one CSV row per case and
inference round:

```csv
ID,Task,Slide,Answer,Prediction,correct,status,final_result_path
case_01,breast_subtype,slide_01.svs,A,A,true,sufficient,cases/case_01/final/final_result.json
case_02,breast_subtype,slide_02.svs,B,A,false,sufficient,cases/case_02/final/final_result.json
```

`final_result_path` can be absolute or relative to the CSV's directory. `Answer`
is the reference option identifier and `Prediction` is the predicted identifier.
Copy predictions from the inference results and leave unavailable predictions
empty. The default learner accepts final results with `sufficient` or
`forced_choice` status.

For each case, place `case_metadata.json` beside the `final/` directory:

```json
{
  "task_text": "What is the breast carcinoma subtype?\nA. Ductal carcinoma\nB. Lobular carcinoma",
  "row": {
    "ID": "case_01",
    "Task": "breast_subtype",
    "Slide": "slide_01.svs",
    "patient_id": "training_patient_01",
    "A": "Ductal carcinoma",
    "B": "Lobular carcinoma",
    "Answer": "A"
  }
}
```

Use metadata to map option identifiers to diagnostic meanings. The learner also
reads the final reasoning, retained ROIs and `wsi_signature_summary.json` under
`final/` or `stpath/`.
Keep the complete training outputs available until policy learning finishes.

## Learning and review

```bash
stpathagent-learn \
  --predictions /path/to/training/predictions.csv \
  --task_filter breast_subtype \
  --task_config examples/classification.yaml \
  --samples_per_class 10 --sample_seed 42 \
  --policy_review_rounds 3 \
  --output_dir outputs/learned_policy
```

Add `--config /path/to/config.yaml` to supply custom LLM settings. Choose one of
the following sampling settings:

- `--samples_per_class N`: draw N distinct usable cases from each class. Set N to
  a value at or below the smallest class count.
- `--stratified_sample_size N`: draw N cases in total, preserving class proportions.
- Omit both options to use all eligible records.

The learner summarizes class-conditional expression, regional morphology and
prediction errors. Internal cross-validation and repeated training subsamples
screen candidate numerical and directional rules. LLM review checks the draft
against this evidence. Rules encode diagnostic meanings, corroborating findings
and conflict handling. Review the training summaries and validation records
listed below to inspect the selected rules.

For repeated training inference rounds, repeat `--predictions` in chronological
order. The learner uses the latest available record for each unique case for
feature calibration and retains round-to-round transitions separately. Supply
`--round_policy` once per round or place `run_config.yaml` beside each CSV. Explicit
`--round_policy none` marks a round with an unavailable policy snapshot. Use
consistent reference labels for the same case across rounds.

## Outputs

| File | Content |
| --- | --- |
| `learned_policy.yaml` | Policy overlay for inference, including frozen training signatures when available |
| `learned_task_config.yaml` | Task overlay combined with learned guidance |
| `training_evidence_summary.json` | Training cases, sampling and feature summaries |
| `learned_policy_audit.json` | Drafts, review decisions and final policy validation |
| `signal_transfer_audit.json` | Retained and excluded candidate-signal checks |
| `policy_learning_progress.json` | Current learning stage |
| `policy_learning_failure.json` | Validation issues and information for retrying the learning run |

To retry after a validation failure, inspect `policy_learning_failure.json`,
address the reported issues and rerun the learning command. Existing policy files
remain available until a new candidate passes validation. Use training cases to
select rules and thresholds, then keep the saved policy fixed during evaluation.
