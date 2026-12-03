import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pathology_agent.data_structures import ExternalModelError
from pathology_agent import wsi_processing as w


class SegmentationCacheTests(unittest.TestCase):
    def test_invalid_cache_and_completion_marker_are_quarantined(self):
        for content in (b"", b'{"type":', b'{}'):
            with self.subTest(content=content), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                geo = root / "contours_geojson/slide.geojson"
                jpg = root / "contours/slide.jpg"
                geo.parent.mkdir(); jpg.parent.mkdir()
                geo.write_bytes(content); jpg.write_bytes(b"marker")
                w._repair_invalid_segmentation_cache(str(root), "slide")
                self.assertFalse(geo.exists()); self.assertFalse(jpg.exists())
                self.assertEqual(next(geo.parent.glob("*.invalid-*")).read_bytes(), content)
                self.assertEqual(next(jpg.parent.glob("*.invalid-*")).read_bytes(), b"marker")

    def test_valid_empty_collection_is_not_treated_as_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            geo = root / "contours_geojson/slide.geojson"
            geo.parent.mkdir()
            geo.write_text(json.dumps({"type": "FeatureCollection", "features": []}))
            w._repair_invalid_segmentation_cache(str(root), "slide")
            self.assertTrue(geo.exists())
            self.assertFalse(list(root.rglob("*.invalid-*")))

    def test_missing_geojson_invalidates_jpg_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            jpg = Path(tmp) / "contours/slide.jpg"
            jpg.parent.mkdir(); jpg.write_bytes(b"marker")
            w._repair_invalid_segmentation_cache(tmp, "slide")
            self.assertFalse(jpg.exists())

    def test_corrupt_new_output_is_rejected_before_returning_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            slide = root / "slide.svs"; slide.touch()
            runner = root / "runner.py"; runner.touch()
            output = root / "output"
            cfg = {"paths": {"trident_root": str(root)}, "trident": {"run_batch_script": str(runner)}}
            def produce(*args, **kwargs):
                path = output / "trident/contours_geojson/slide.geojson"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"")
            with patch.object(w, "_run_command", side_effect=produce):
                with self.assertRaisesRegex(ExternalModelError, "Invalid TRIDENT tissue GeoJSON"):
                    w.segment_tissue_with_trident(str(slide), str(output), cfg)

    def test_retry_regenerates_and_returns_readable_geojson(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            slide = root / "slide.svs"; slide.touch()
            runner = root / "runner.py"; runner.touch()
            output = root / "output"
            geo = output / "trident/contours_geojson/slide.geojson"
            jpg = output / "trident/contours/slide.jpg"
            geo.parent.mkdir(parents=True); jpg.parent.mkdir(parents=True)
            geo.write_bytes(b""); jpg.write_bytes(b"old marker")
            payload = {"type": "FeatureCollection", "features": [{
                "type": "Feature", "properties": {}, "geometry": {
                    "type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]
                }
            }]}
            def produce(*args, **kwargs):
                self.assertFalse(geo.exists()); self.assertFalse(jpg.exists())
                geo.write_text(json.dumps(payload))
            cfg = {"paths": {"trident_root": str(root)}, "trident": {"run_batch_script": str(runner)}}
            with patch.object(w, "_run_command", side_effect=produce) as run:
                mask = w.segment_tissue_with_trident(str(slide), str(output), cfg)
            self.assertEqual(run.call_count, 1)
            self.assertEqual(json.loads(Path(mask).read_text()), payload)


if __name__ == "__main__":
    unittest.main()
