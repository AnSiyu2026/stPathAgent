# External model setup

The core package does not download, bundle or modify external repositories or
model weights. Obtain them from the [official tool repositories](../README.md#official-tool-repositories).
Configure existing installations with `examples/local_paths.yaml`:

| Environment variable | Expected resource |
| --- | --- |
| `TRIDENT_ROOT` | Repository containing `run_batch_of_slides.py` and the `trident` package |
| `STPATH_ROOT` | Repository containing the `stpath` package |
| `GIGAPATH_CHECKPOINT` | GigaPath patch encoder state dictionary |
| `STPATH_CHECKPOINT` | STPath expression predictor checkpoint |
| `STPATH_GENE_VOCABULARY` | JSON mapping gene symbols to Ensembl identifiers |
| `PATHOCLIP_CHECKPOINT` | PathoCLIP ViT-L-14 checkpoint compatible with OpenCLIP |
| `PATHOR1_CHECKPOINT` | Local Patho-R1 directory containing model and processor files |

Pass the overlay before a task overlay:

```bash
stpathagent --wsi /path/to/slide.svs \
  --task-file examples/classification.txt \
  --task-config examples/local_paths.yaml \
  --task-config examples/classification.yaml \
  --output-dir outputs/example --gpu 0
```

## TRIDENT

The adapter invokes `run_batch_of_slides.py` with the `seg` and `coords` tasks,
an OpenSlide reader, the HEST segmenter, a per-case input directory and a job
directory. The Python interpreter defaults to the interpreter running the agent.
Set `trident.python` to an absolute interpreter path if TRIDENT uses another
environment. That interpreter must import Torch and all TRIDENT dependencies.

The default direct-cropping backend requires coordinate HDF5 files under
`<scale>_<size>px_<overlap>px_overlap/patches/`. The coordinate data must include
patch size, target magnification and source magnification metadata. The reader
uses `trident.wsi_objects.OpenSlideWSI.OpenSlideWSI`, `create_patcher()` and
`get_tile_xy()` to crop at recorded level-0 coordinates. No complete patch-image
dump is required. Selected patches are materialized for captioning.

Optional MPP-based patching requires the external command to support
`--use_mpp_for_patching` and record `source_mpp`, `target_mpp`, `patch_size_level0`
and `patching_scale_basis=mpp` in the coordinate HDF5 metadata. The optional PNG
backend requires the `--dump_patches` interface. These are version-dependent
integration requirements, not capabilities guaranteed for every upstream TRIDENT
checkout. Verify the command's `--help` and the reader API before inference.
This export does not bundle modified TRIDENT source.

MPP overrides use a custom WSI CSV with `wsi,mpp` columns. Missing physical
calibration must be resolved from scanner metadata or validated registration.
An incorrect MPP changes the physical region sampled at every magnification.

## Encoders and STPath

GigaPath uses the frozen patch encoder with 1,536-dimensional features. The default
path extracts 20x features in batches. PathoCLIP uses normalized OpenCLIP image and
text embeddings for cosine-similarity retrieval. When enabled, shared 20x encoding
reads each patch once before applying the separate model transforms.

STPath must expose `stpath.app.pipeline.inference.STPathInference` and the model
and tokenizer interfaces used by `stpath_wrapper.py`. The adapter supplies visual
features and spatial coordinates in batches and maps gene identifiers back to
symbols through the configured vocabulary. A different STPath API needs a matching
adapter. Only configure organ or technology conditioning labels accepted by the
installed predictor.

Patho-R1 is loaded with `Qwen2_5_VLForConditionalGeneration`, `AutoProcessor` and
`qwen_vl_utils`. The captioner receives selected images and known organ context.
It does not receive ground-truth labels. `pathor1.prompt_profile` accepts
`morphology` and `observation_only`.

## Dependency reference

The following versions were present in the source working environment. The release
checks exercise software with mocked inference, not a fresh full-model installation.

| Dependency | Version |
| --- | --- |
| Python | 3.10 |
| PyTorch / torchvision | 2.5.1+cu121 / 0.20.1+cu121 |
| Transformers | 4.51.2 |
| timm / open_clip_torch | 1.0.3 / 3.3.0 |
| qwen-vl-utils / accelerate | 0.0.10 / 1.13.0 |
| NumPy / pandas / h5py | 1.26.4 / 2.2.3 / 3.8.0 |
| Pillow / openslide-python | 12.2.0 / 1.4.3 |
| geopandas / PyYAML | 1.1.3 / 6.0.3 |
| openai / threadpoolctl | 2.38.0 / 3.6.0 |

External repositories can impose different dependency constraints. Resolve those
constraints in a dedicated environment and verify checkpoint loading before
processing a cohort. The optional package dependency ranges are not a complete
lockfile for external repositories.
