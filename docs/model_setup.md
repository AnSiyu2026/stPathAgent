# External model setup

Install the external tools and download model weights from the
[official tool repositories](../README.md#official-tool-repositories).
Set the following environment variables and load `examples/local_paths.yaml`:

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
directory. By default, TRIDENT uses the same Python interpreter as the agent.
To use a separate environment, set `trident.python` to its absolute interpreter
path and install PyTorch and the TRIDENT dependencies in that environment.

For the default direct-cropping backend, generate coordinate HDF5 files under
`<scale>_<size>px_<overlap>px_overlap/patches/`, including patch size, target
magnification and source magnification metadata. The reader
uses `trident.wsi_objects.OpenSlideWSI.OpenSlideWSI`, `create_patcher()` and
`get_tile_xy()` to crop at recorded level-0 coordinates. Images are read on demand,
and selected patches are saved for captioning.

To use MPP-based patching, select a TRIDENT installation supporting
`--use_mpp_for_patching`, with `source_mpp`, `target_mpp`, `patch_size_level0` and
`patching_scale_basis=mpp` recorded in the coordinate HDF5 metadata. To use the PNG
backend, select an installation providing `--dump_patches`. Check the installed
command's `--help` and reader API for the backend you choose.

Provide MPP overrides in a custom WSI CSV with `wsi,mpp` columns. Obtain the MPP
for each slide from scanner metadata or validated image registration to set the
physical size of sampled regions.

## Encoders and STPath

GigaPath uses the frozen patch encoder with 1,536-dimensional features. The default
path extracts 20x features in batches. PathoCLIP uses normalized OpenCLIP image and
text embeddings for cosine-similarity retrieval. When enabled, shared 20x encoding
reads each patch once before applying the separate model transforms.

Use an STPath installation exposing `stpath.app.pipeline.inference.STPathInference`
and the model and tokenizer interfaces used by `stpath_wrapper.py`. The adapter
supplies visual features and spatial coordinates in batches and maps gene identifiers back to
symbols through the configured vocabulary. For another STPath API, update the
adapter to match that interface. Set organ and technology conditioning using the
labels accepted by the installed predictor.

Patho-R1 is loaded with `Qwen2_5_VLForConditionalGeneration`, `AutoProcessor` and
`qwen_vl_utils`. The captioner receives selected images and known organ context.
Set `pathor1.prompt_profile` to `morphology` or `observation_only` to choose the
image-description prompt.

## Dependency reference

Use the following versions from the source working environment as a reference
when configuring model dependencies.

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

Install each external project's dependencies in a dedicated environment. Verify
checkpoint loading with an example case before processing a cohort.
