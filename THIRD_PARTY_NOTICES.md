# Third-party dependencies

This repository supplies integration code for external software and models.
External source repositories, checkpoints, datasets and model licenses are not
included in this repository. Obtain each dependency from its provider, retain the
provider's notices, and comply with its access and redistribution terms.

| Dependency | Use |
| --- | --- |
| [TRIDENT](https://github.com/mahmoodlab/TRIDENT) and [HEST](https://github.com/mahmoodlab/HEST) | Tissue segmentation and WSI coordinate extraction |
| [OpenSlide](https://github.com/openslide/openslide) | Reading whole-slide images |
| [GigaPath](https://github.com/prov-gigapath/prov-gigapath) and timm | Pathology image feature encoding |
| [STPath](https://github.com/Graph-and-Geometric-Learning/STPath) | Spatial expression prediction and gene vocabulary |
| [PathoCLIP](https://github.com/Wenchuan-Zhang/Patho-R1/tree/main/clip) and OpenCLIP | Text-image retrieval |
| [Patho-R1](https://github.com/Wenchuan-Zhang/Patho-R1), Transformers and Qwen-VL utilities | Regional morphology descriptions |
| DeepSeek API / OpenAI-compatible client | Text-based signature design, reasoning and policy review |
| NumPy, pandas, h5py, Pillow, GeoPandas and PyYAML | Numerical data, images and configuration |

Official repositories for CONCH and the study baselines are listed separately in
the [README](README.md#study-evaluation-tools-and-baselines). These evaluation
tools are not bundled with the core agent.

Model checkpoints may have terms distinct from their accompanying source code.
API terms are separate from software licenses. No third-party model license is
granted by installing this package.

A project license has not yet been specified. Contact the authors regarding reuse
permissions. This file does not grant a license or replace any upstream license
notice.
