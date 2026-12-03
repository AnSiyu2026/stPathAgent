# stPathAgent

An agentic system for whole-slide diagnosis and pathology report generation with
interpretable morphology and spatial transcriptomic (ST) evidence.

stPathAgent takes a diagnostic question or report instruction and one or more
slides from the same case. Task-directed gene signatures guide ST retrieval,
text-image retrieval supplies complementary morphology, and an evidence synthesis
agent combines the retained regional findings. A separate policy learner derives
textual guidance from labeled training trajectories. Pretrained model weights
remain fixed.

## Features

- Task-directed gene signature design with gene-vocabulary validation and repair.
- Complementary ST and morphology retrieval, with regional consistency checks.
- Iterative evidence assessment with reviewable regions, scores and reasoning.
- Single-slide and same-case multi-slide inference with one final diagnostic answer or report.
- Predicted spatial expression and a registered array-ST input adapter.
- Diagnostic policy learning from labeled training trajectories without updating pretrained weights.

This repository contains the core agent, model adapters, prompts, configuration
examples and software tests. It does not contain benchmark runners, evaluation
metrics, experiment configurations, manuscript figures, patient data, model weights
or prelearned cohort-specific policies. Examples demonstrate the input interfaces,
not reproduction of a particular experimental result.

## Core components

| Component | Implementation | Responsibility |
| --- | --- | --- |
| Workflow | `pipeline.py`, `multislide.py` | Coordinate preprocessing, retrieval and iterative reasoning |
| Signature designer | `signature_designer.py` | Design, normalize, repair, cache and freeze gene signatures |
| ST retrieval | `st_agent.py`, `signature_summary.py` | Find regional expression patterns and summarize their distributions |
| Morphology retrieval | `morphology_agent.py` | Retrieve tissue with text queries and check expression compatibility |
| Evidence synthesis | `judge_agent.py`, `llm_wrapper.py` | Assess evidence, request another search and produce an answer or report |
| Policy learning | `policy_learning.py`, `policy_signals.py` | Derive and review conditional rules from labeled training outputs |
| Optional memory | `experience_memory.py`, `memory_builder.py` | Retrieve similar labeled training examples |
| Image processing | `wsi_processing.py`, `direct_patch.py`, `shared_patch_encoding.py` | Segment tissue, crop on demand and share image reads between encoders |
| Expression input | `stpath_wrapper.py`, `measured_expression.py` | Use predicted expression or registered array-ST measurements |

All implementations are under `pathology_agent/`. LLM prompts are packaged under
`pathology_agent/configs/`. Patho-R1 image-description prompts are in
`pathology_agent/pathor1_wrapper.py`.

## Official tool repositories

Obtain external code and checkpoints through the original projects below. Each
project documents installation, model access and applicable license terms.

| Tool | Role in stPathAgent | Official code repository |
| --- | --- | --- |
| TRIDENT | Tissue segmentation, WSI coordinates and patch reading | [mahmoodlab/TRIDENT](https://github.com/mahmoodlab/TRIDENT) |
| HEST | Tissue segmenter used through TRIDENT | [mahmoodlab/HEST](https://github.com/mahmoodlab/HEST) |
| GigaPath | Frozen patch encoder for expression prediction | [prov-gigapath/prov-gigapath](https://github.com/prov-gigapath/prov-gigapath) |
| STPath | Spatial gene expression prediction | [Graph-and-Geometric-Learning/STPath](https://github.com/Graph-and-Geometric-Learning/STPath) |
| Patho-R1 | Morphology descriptions of selected regions | [Wenchuan-Zhang/Patho-R1](https://github.com/Wenchuan-Zhang/Patho-R1) |
| PathoCLIP | Text-image retrieval of tissue regions | [Patho-R1/clip](https://github.com/Wenchuan-Zhang/Patho-R1/tree/main/clip) |
| OpenSlide | Whole-slide image reading | [openslide/openslide](https://github.com/openslide/openslide) |

PathoCLIP is distributed within the Patho-R1 project. Follow the model access
instructions in the upstream repositories to obtain the corresponding weights.
See [external model setup](docs/model_setup.md) for the interfaces expected by
the stPathAgent adapters.

### Study evaluation tools and baselines

These links identify the original tools used for comparison and ROI similarity
analysis. They are not required for core agent inference, and their evaluation
runners and checkpoints are not included in this repository.

| Tool or model | Use in the study | Official code repository |
| --- | --- | --- |
| CONCH | Image embeddings for ROI similarity analysis | [mahmoodlab/CONCH](https://github.com/mahmoodlab/CONCH) |
| SlideChat | Whole-slide vision-language baseline | [uni-medical/SlideChat](https://github.com/uni-medical/SlideChat) |
| WSI-LLaVA | Whole-slide vision-language baseline | [XinhengLyu/WSI-LLaVA](https://github.com/XinhengLyu/WSI-LLaVA) |
| LLaVA-Med | Biomedical vision-language baseline | [microsoft/LLaVA-Med](https://github.com/microsoft/LLaVA-Med) |
| Quilt-LLaVA | Pathology vision-language baseline | [aldraus/quilt-llava](https://github.com/aldraus/quilt-llava) |

## Installation

Use Python 3.10 or later in a dedicated environment. A CUDA-capable GPU is needed
for practical inference with the full model stack.

```bash
git clone https://github.com/AnSiyu2026/stPathAgent.git
cd stPathAgent
python -m pip install -e '.[models]'
```

The package installs adapters, not the external model repositories or checkpoints.
Prepare compatible TRIDENT and STPath installations, GigaPath and PathoCLIP
checkpoints, and a local Patho-R1 model directory. Install the native OpenSlide
library for your operating system. Install any additional dependencies required by
the external model repositories separately. See [model setup](docs/model_setup.md)
for the integration interfaces and dependency versions.

The default configuration expects this layout relative to the working directory:

```text
external/
  TRIDENT/run_batch_of_slides.py
  STPath/stpath/
  STPath/utils_data/symbol2ensembl.json
models/
  gigapath/pytorch_model.bin
  stpath/stfm.pth
  pathoclip/Patho-CLIP-L.pt
  pathor1/
```

Alternatively, set the path variables used in `examples/local_paths.yaml` and pass
that file as a `--task-config` overlay. Model access and usage remain subject to
each provider's terms.

## Configuration

The packaged `default.yaml` is loaded automatically. Repeat `--task-config` to
merge local paths, task settings and other overlays in order. `--policy` is merged
last. Relative paths in an overlay are resolved against that YAML file's directory.
Relative paths in the packaged default are resolved against the current working
directory. Paths support environment variables and `~`.

`evidence.mode` selects `full`, `morphology_only` or `st_only`.
`evidence.conflict_filtering` controls compatibility checks between morphology and
expression. The default uses both routes with filtering enabled. A single-route
configuration does not silently convert missing evidence into a negative finding.

Text reasoning uses an OpenAI-compatible API client. The supplied configuration
selects the DeepSeek endpoint and reads the key from `DEEPSEEK_API_KEY`.
Configure `llm.model`, `llm.base_url`, token limits and thinking options for the API
model available to your account. Keep credentials out of YAML files and source
control. In Bash, a key can be entered without placing the value in shell history:

```bash
read -rs -p 'DeepSeek API key: ' DEEPSEEK_API_KEY
export DEEPSEEK_API_KEY
```

For another credential variable, change `llm.api_key_env`. Configuration snapshots
redact credential fields. API requests include task text, regional captions and
expression summaries. Remove patient identifiers before inference and confirm that
your data governance permits sending this information to the configured service.

## Single-slide classification

Provide the complete question and all answer options. Use `--organ` for independently
known organ context. Do not include a reference diagnosis or outcome in the task.

```bash
stpathagent \
  --wsi /path/to/slide.svs \
  --task-file examples/classification.txt \
  --task-config examples/classification.yaml \
  --organ breast --gpu 0 \
  --output-dir outputs/example_classification
```

`python -m pathology_agent` and `python run_agent.py` expose the same interface.
GPU indices are relative to `CUDA_VISIBLE_DEVICES` when that variable is set.

## Multi-slide report generation

Pass all slides belonging to one case. Preprocessing remains slide specific.
Retrieval searches the joint candidate pool, with slide identity preserved in
coordinates and patch identifiers, and produces one report for the case.

```bash
stpathagent \
  --wsi /path/to/section_1.svs /path/to/section_2.svs \
  --task-file examples/report.txt \
  --task-config examples/report.yaml \
  --organ breast --gpu 0 \
  --output-dir outputs/example_report
```

For measured expression, use the registered count and coordinate format described
in [input and output formats](docs/input_output.md) and the
`examples/measured_st.yaml` overlay. The measured-ST adapter currently supports a
single registered section per run.

## Policy learning

Run inference on a designated training set, then prepare a CSV manifest linking
the predictions, training labels and case outputs. Labels are consumed by the
offline learner, not supplied as input to inference. The learner performs balanced
sampling when requested, summarizes numerical and morphological evidence, checks
rule stability using internal training partitions, and reviews candidate rules.

```bash
stpathagent-learn \
  --predictions /path/to/training/predictions.csv \
  --task_config examples/classification.yaml \
  --samples_per_class 10 --sample_seed 42 \
  --policy_review_rounds 3 \
  --output_dir outputs/learned_policy
```

Use `--samples_per_class` only when each class contains the requested number of
usable training cases. Omit the option to use all eligible cases. Apply the learned
overlay to subsequent inference with:

```bash
stpathagent \
  --wsi /path/to/new_slide.svs \
  --task-file examples/classification.txt \
  --task-config examples/classification.yaml \
  --policy outputs/learned_policy/learned_policy.yaml \
  --organ breast --gpu 0 \
  --output-dir outputs/example_with_policy
```

See [policy learning](docs/policy_learning.md) for the manifest schema, multiple
training rounds, frozen signatures and optional experience memory. Keep evaluation
labels and outcomes separate from policy development.

## Outputs and recovery

Each run writes `run_config.yaml`, `pipeline.log`, retained ROI records, signature
definitions and summaries, iterative judgments, `final/final_result.json` and
`final/final_report.md`. The JSON includes the answer, reasoning, evidence status
and regional findings. These records are retained for review, not stripped as
temporary debugging output.

The CLI exits with status 0 for a sufficient answer or an explicitly enabled
forced-choice answer, 1 for an incomplete pipeline result, and 2 for invalid CLI
arguments. Forced choice is disabled by default and remains marked as insufficient
evidence when enabled. Existing final results are protected unless `--overwrite`
is passed. There is no benchmark scheduling or automatic case-list resumption in
this core implementation.

`--preprocessing-dir` allows reuse of preprocessing for the same slide inputs.
Use separate output directories for different tasks and configurations. Preprocessing
identity checks do not replace proper separation of case outputs or model versions.
`--mpp` accepts verified micrometers-per-pixel calibration, not a guessed default.
Do not use the same MPP override for multiple slides with different calibrations.

## Software tests

```bash
python -m pip install -e '.[test]'
python -m pytest
```

Tests use synthetic fixtures and mocked model calls. They cover configuration,
input safety, signature caching, image handling, policy validation, and single-
and multi-slide workflow execution. They do not establish diagnostic performance
or verify external model checkpoint compatibility. Flags named `mock` are for
software tests only and are disabled in normal configuration.

## Scope and licensing

This is research software. Predicted expression is not a measured molecular assay,
and generated reports require independent clinical review. Patient data, outputs
and API keys must not be committed to a public repository.

A project license has not yet been specified. Contact the authors regarding reuse
permissions. External packages and model weights retain their own licenses and
access restrictions. See
[third-party dependencies](THIRD_PARTY_NOTICES.md).
