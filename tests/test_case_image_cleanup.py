from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from pathology_agent.io_utils import cleanup_case_images


class CaseImageCleanupTests(unittest.TestCase):
    def test_only_intermediate_images_are_deleted(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            case = Path(temporary) / "case"
            images = [
                case / "patches/20x/patch.PNG",
                case / "trident/20x/patch_images/patch.png",
                case / "trident/visualization/overview.jpg",
                case / "tissue_mask/mask.tiff",
            ]
            preserved = [
                case / "trident/contours_geojson/slide.geojson",
                case / "trident/20x/patches/coordinates.h5",
                case / "stpath/features.h5",
                case / "stpath/wsi_signature_summary.json",
                case / "iterations/iteration_0.json",
                case / "final/final_result.json",
                case / "final/final_report.md",
                case / "final/evidence.png",
                case / "trident_wsi_input/original.jpg",
                case / "trident_wsi_input/original.svs",
                case / "case_metadata.json",
                case / "pipeline.log",
            ]
            for path in images + preserved:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"fixture")
            self.assertEqual(cleanup_case_images(case), len(images))
            self.assertTrue(all(not path.exists() for path in images))
            self.assertTrue(all(path.read_bytes() == b"fixture" for path in preserved))
            self.assertEqual(cleanup_case_images(case), 0)

    def test_image_links_are_removed_without_deleting_their_targets(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original = root / "original.png"
            original.write_bytes(b"original")
            patches = root / "case/patches/20x"
            patches.mkdir(parents=True)
            link = patches / "patch.png"
            link.symlink_to(original)
            broken = patches / "broken.png"
            broken.symlink_to(root / "missing.png")
            self.assertEqual(cleanup_case_images(root / "case"), 2)
            self.assertFalse(link.is_symlink())
            self.assertFalse(broken.is_symlink())
            self.assertEqual(original.read_bytes(), b"original")

    def test_directory_links_are_not_followed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            outside = root / "outside"
            outside.mkdir()
            original = outside / "original.png"
            original.write_bytes(b"original")
            case = root / "case"
            (case / "trident").mkdir(parents=True)
            (case / "patches").symlink_to(outside, target_is_directory=True)
            (case / "trident/external").symlink_to(outside, target_is_directory=True)
            self.assertEqual(cleanup_case_images(case), 2)
            self.assertEqual(original.read_bytes(), b"original")
            self.assertFalse((case / "patches").is_symlink())
            self.assertFalse((case / "trident/external").is_symlink())

    def test_symlinked_case_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            outside = root / "outside"
            outside.mkdir()
            case = root / "case"
            case.symlink_to(outside, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "symlinked case directory"):
                cleanup_case_images(case)

    def test_missing_case_is_a_noop(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            self.assertEqual(cleanup_case_images(Path(temporary) / "missing"), 0)

if __name__ == "__main__":
    unittest.main()
