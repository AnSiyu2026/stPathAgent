from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image

from pathology_agent.pathoclip_wrapper import PathoCLIPWrapper


class _FakePathoCLIPModel:
    def __init__(self) -> None:
        self.image_batch_sizes: list[int] = []

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        self.image_batch_sizes.append(int(images.shape[0]))
        return images[:, :, 0, 0]

    def encode_text(self, tokens: torch.Tensor) -> torch.Tensor:
        vectors = {
            0: torch.tensor([1.0, 0.2, 0.1]),
            1: torch.tensor([0.1, 1.0, 0.2]),
        }
        return torch.stack([vectors[int(value)] for value in tokens[:, 0]])


class _OOMOncePathoCLIPModel(_FakePathoCLIPModel):
    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        if int(images.shape[0]) > 1:
            raise RuntimeError("CUDA out of memory")
        return super().encode_image(images)


class _FakeTokenizer:
    def __call__(self, queries: list[str]) -> torch.Tensor:
        values = [0 if query == "red" else 1 for query in queries]
        return torch.tensor(values, dtype=torch.long).unsqueeze(1)


def _preprocess(image: Image.Image) -> torch.Tensor:
    pixel = image.getpixel((0, 0))
    return torch.tensor(pixel, dtype=torch.float32).reshape(3, 1, 1)


class PathoCLIPWrapperTests(unittest.TestCase):
    def test_embeddings_are_batched_reused_saved_and_deleted_per_case(self) -> None:
        config = {
            "pathoclip": {
                "mock": False,
                "device": "cpu",
                "embedding_batch_size": 2,
                "embedding_cache_subdir": "pathoclip_embedding_cache",
            }
        }
        wrapper = PathoCLIPWrapper(config)
        model = _FakePathoCLIPModel()
        wrapper._model = model
        wrapper._preprocess = _preprocess
        wrapper._tokenizer = _FakeTokenizer()
        wrapper._device = "cpu"

        with tempfile.TemporaryDirectory() as temporary_directory:
            case_dir = Path(temporary_directory) / "case"
            patch_dir = case_dir / "patches" / "20x"
            patch_dir.mkdir(parents=True)
            colors = [(255, 10, 5), (10, 255, 5), (5, 10, 255), (180, 120, 20)]
            patches = []
            for index, color in enumerate(colors):
                patch_path = patch_dir / f"{index:03d}.png"
                Image.new("RGB", (2, 2), color=color).save(patch_path)
                patches.append(
                    {
                        "patch_id": f"20x:{index:06d}",
                        "coords": [index, 0, index + 1, 1],
                        "scale": "20x",
                        "patch_path": str(patch_path),
                    }
                )

            wrapper.begin_case(case_dir)
            red_results = wrapper.retrieve("red", patches, "20x", top_k=len(patches))
            green_results = wrapper.retrieve("green", patches, "20x", top_k=len(patches))

            self.assertEqual(model.image_batch_sizes, [2, 2])
            self.assertEqual(len(red_results), len(patches))
            self.assertEqual(len(green_results), len(patches))
            self.assertEqual(red_results[0]["patch_id"], "20x:000000")
            self.assertEqual(green_results[0]["patch_id"], "20x:000001")

            cache_path = case_dir / "pathoclip_embedding_cache" / "20x_embeddings.h5"
            self.assertTrue(cache_path.exists())
            with h5py.File(cache_path, "r") as handle:
                embeddings = handle["embeddings"][:]
                self.assertEqual(embeddings.shape[0], len(patches))
                np.testing.assert_allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-6)
                self.assertTrue(bool(handle.attrs["normalized"]))

            wrapper.end_case()
            self.assertFalse(cache_path.parent.exists())
            self.assertEqual(wrapper._embedding_cache, {})

    def test_image_batch_is_split_on_cuda_oom_without_dropping_patches(self) -> None:
        wrapper = PathoCLIPWrapper({"pathoclip": {"mock": False}})
        model = _OOMOncePathoCLIPModel()
        wrapper._model = model
        wrapper._device = "cpu"

        embeddings = wrapper._encode_image_tensor_batch(
            [
                torch.tensor([1.0, 0.0, 0.0]).reshape(3, 1, 1),
                torch.tensor([0.0, 1.0, 0.0]).reshape(3, 1, 1),
            ]
        )

        self.assertEqual(embeddings.shape, (2, 3))
        self.assertEqual(model.image_batch_sizes, [1, 1])


if __name__ == "__main__":
    unittest.main()
