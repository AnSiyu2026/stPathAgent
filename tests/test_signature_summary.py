from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from pathology_agent.experience_memory import build_feature_vector
from pathology_agent.signature_summary import (
    build_wsi_signature_summary,
    save_wsi_signature_summary_outputs,
)


class SignatureSummaryTests(unittest.TestCase):
    @staticmethod
    def grid_inputs() -> tuple[dict[str, dict[str, float]], dict[str, list[dict]]]:
        clustered_hotspots = {(0, 0): 100.0, (1, 0): 99.0, (0, 1): 98.0, (1, 1): 97.0}
        scattered_hotspots = {(0, 0): 100.0, (3, 0): 99.0, (0, 3): 98.0, (3, 3): 97.0}
        scores: dict[str, dict[str, float]] = {}
        patches = []
        for y in range(4):
            for x in range(4):
                patch_id = f"patch_{y}_{x}"
                patches.append(
                    {
                        "patch_id": patch_id,
                        "coords": [x * 10, y * 10, x * 10 + 10, y * 10 + 10],
                        "scale": "20x",
                        "patch_path": f"/{patch_id}.png",
                    }
                )
                low_value = float(y * 4 + x)
                scores[patch_id] = {
                    "clustered": clustered_hotspots.get((x, y), low_value),
                    "scattered": scattered_hotspots.get((x, y), low_value),
                }
        return scores, {"20x": patches}

    def test_dynamic_signatures_compute_adaptive_topology(self) -> None:
        scores, patches = self.grid_inputs()
        config = {
            "signature_designer": {"enabled": True},
            "wsi_signature_summary": {
                "reference_scale": "20x",
                "signature_topology": {
                    "enabled": "auto",
                    "hotspot_percentile": 75,
                    "min_patches": 4,
                    "include_pairwise_colocalization": True,
                },
            },
        }

        summary = build_wsi_signature_summary(scores, patches, config)

        self.assertEqual(summary["immune_hot"]["status"], "not_computed")
        self.assertIsNone(summary["immune_hot"]["patch_count"])
        topology = summary["signature_topology"]
        self.assertEqual(topology["status"], "computed")
        self.assertEqual(topology["computed_signature_count"], 2)
        self.assertEqual(topology["signatures"]["clustered"]["patch_count"], 4)
        self.assertEqual(topology["signatures"]["clustered"]["component_count"], 1)
        self.assertEqual(topology["signatures"]["scattered"]["component_count"], 4)
        self.assertIsNotNone(topology["signatures"]["clustered"]["morans_i"])
        self.assertIn("clustered__scattered", topology["pairwise_colocalization"])

        features = build_feature_vector({"wsi_signature_summary": summary, "rois": []})
        self.assertIn("wsi.clustered.topology_morans_i", features)
        self.assertIn(
            "spatial_pair.clustered__scattered.hotspot_jaccard",
            features,
        )

    def test_configured_legacy_hotspot_threshold_still_works(self) -> None:
        scores, patches = self.grid_inputs()
        config = {
            "signature_designer": {"enabled": False},
            "wsi_signature_summary": {
                "reference_scale": "20x",
                "hotspot_signature_thresholds": {"clustered": 90.0},
                "signature_topology": {"enabled": False},
            },
        }

        summary = build_wsi_signature_summary(scores, patches, config)

        self.assertEqual(summary["immune_hot"]["status"], "computed")
        self.assertEqual(summary["immune_hot"]["patch_count"], 4)
        self.assertEqual(summary["immune_hot"]["component_count"], 1)
        self.assertEqual(summary["signature_topology"]["status"], "not_computed")

    def test_compact_csv_contains_topology_and_missing_status(self) -> None:
        scores, patches = self.grid_inputs()
        config = {
            "signature_designer": {"enabled": True},
            "wsi_signature_summary": {
                "reference_scale": "20x",
                "signature_topology": {
                    "hotspot_percentile": 75,
                    "min_patches": 4,
                },
            },
        }
        summary = build_wsi_signature_summary(scores, patches, config)

        with tempfile.TemporaryDirectory() as tmpdir:
            save_wsi_signature_summary_outputs(summary, tmpdir)
            with (Path(tmpdir) / "wsi_signature_summary.csv").open(
                newline="", encoding="utf-8"
            ) as handle:
                rows = list(csv.DictReader(handle))

        immune_hot = next(row for row in rows if row["section"] == "immune_hot")
        self.assertEqual(immune_hot["status"], "not_computed")
        self.assertEqual(immune_hot["patch_count"], "")
        self.assertTrue(any(row["section"] == "signature_topology" for row in rows))
        self.assertTrue(any(row["section"] == "signature_colocalization" for row in rows))


if __name__ == "__main__":
    unittest.main()
