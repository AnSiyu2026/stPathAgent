# Diagnostic policy learning

The policy learner is an offline component. It consumes completed inference
trajectories and reference labels from a training set. It does not optimize model
weights and does not require benchmark-specific evaluation scripts.

## Training manifest

Create one CSV row per case and inference round:

```csv
ID,Task,Slide,Answer,Prediction,correct,status,final_result_path
case_01,breast_subtype,slide_01.svs,A,A,true,sufficient,cases/case_01/final/final_result.json
case_02,breast_subtype,slide_02.svs,B,A,false,sufficient,cases/case_02/final/final_result.json
```

`final_result_path` can be absolute or relative to the CSV's directory. `Answer`
is the reference option identifier and `Prediction` is the predicted identifier.
Provide actual predictions rather than filling a value for incomplete outputs.
The default excludes final results with statuses other than `sufficient` or
`forced_choice`. Do not pool different tasks into a single policy-learning run.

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

Metadata maps option identifiers to diagnostic meanings so learned rules do not
depend on answer-letter order. The learner also reads the final reasoning,
retained ROIs and `wsi_signature_summary.json` under `final/` or `stpath/`.
Keep the complete training outputs until policy learning finishes. These metadata
files are for the offline learner and are not part of the diagnostic question.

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

Add `--config /path/to/config.yaml` if the LLM settings differ from the packaged
default. `--samples_per_class` samples without replacement and fails if a class
has too few usable cases. `--stratified_sample_size` instead sets a proportional
class-stratified total. With neither option, all eligible records are used.

The learner summarizes class-conditional expression, regional morphology and
prediction errors. Internal cross-validation and repeated training subsamples
screen candidate numerical and directional rules. LLM review checks the draft
against this evidence. Rules encode diagnostic meanings, corroborating findings
and conflict handling. Stability checks are internal training checks, not
independent test-set validation or proof of biological causality.

For repeated training inference rounds, repeat `--predictions` in chronological
order. The learner uses the latest available record for each unique case for
feature calibration and retains round-to-round transitions separately. Supply
`--round_policy` once per round or place `run_config.yaml` beside each CSV. Explicit
`--round_policy none` indicates that a snapshot is unavailable. Incompatible labels
across rounds are rejected.

## Outputs

| File | Content |
| --- | --- |
| `learned_policy.yaml` | Policy overlay for inference, including frozen training signatures when available |
| `learned_task_config.yaml` | Task overlay combined with learned guidance |
| `training_evidence_summary.json` | Training cases, sampling and feature summaries |
| `learned_policy_audit.json` | Drafts, review decisions and final policy validation |
| `signal_transfer_audit.json` | Retained and excluded candidate-signal checks |
| `policy_learning_progress.json` | Current learning stage |
| `policy_learning_failure.json` | Failure diagnostics when a candidate cannot pass validation |

Failed candidate validation leaves existing learned policy files in place. Inspect
the failure diagnostics before retrying. Keep the selected policy fixed during
evaluation and never use test labels to choose rules or thresholds.

## Optional training-example memory

The inference memory is separate from textual policies and is disabled by default.
Build it only from the designated training cases:

```bash
stpathagent-memory --input_dir /path/to/training/cases \
  --output /path/to/training/memory.jsonl
```

Enable it through an overlay setting `experience_memory.enabled: true` and
`experience_memory.memory_path`. The runtime retrieves similar feature summaries
and supplies labeled training examples as contextual guidance. Case IDs and
reference labels in the memory may be sent to the configured text API. Use
deidentified identifiers and keep the memory outside version control.
