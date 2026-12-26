"""100% offline unit tests for `blackflow.board_annotator` using synthetic fixtures."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import blackflow.board_annotator as ba
from blackflow.models import make_minimal_png
from blackflow.board_annotator import (
    BoardAnnotationError,
    BoardCalibration,
    CalibrationError,
    ResolutionMismatchError,
    is_cv_available,
    is_pil_available,

    render_board_calibration_overlay,
    validate_png_bytes,
)


ROOT = Path(__file__).resolve().parent.parent
ATLAS_HTML = ROOT / "tests" / "board.html"
DRAFT_1_1 = ROOT / "tests" / "draft.json"


def _project_1600x900(gx: float, gy: float) -> tuple[float, float]:
    """Smooth projective perspective transform keeping 11x7 board cleanly inside 1600x900."""
    w = 1.0 + 0.008 * gx + 0.012 * gy
    px = (260.0 + 104.0 * gx + 6.0 * gy) / w
    py = (140.0 + 3.0 * gx + 96.0 * gy) / w
    return (px, py)


def _make_1_1_calibration(*, perturb_checkpoint_px: float = 0.0) -> tuple[BoardCalibration, list[dict]]:
    anchors = [
        {"grid": [0, 0], "screen": list(_project_1600x900(0, 0)), "label": "a0"},
        {"grid": [10, 0], "screen": list(_project_1600x900(10, 0)), "label": "a1"},
        {"grid": [10, 6], "screen": list(_project_1600x900(10, 6)), "label": "a2"},
        {"grid": [0, 6], "screen": list(_project_1600x900(0, 6)), "label": "a3"},
        {"grid": [5, 3], "screen": list(_project_1600x900(5, 3)), "label": "a4"},
    ]
    checkpoints = [
        {"grid": [1, 3], "screen": list(_project_1600x900(1, 3)), "label": "cp-blocker"},
        {"grid": [2, 2], "screen": list(_project_1600x900(2, 2)), "label": "cp-dps"},
        {
            "grid": [7, 4],
            "screen": [
                _project_1600x900(7, 4)[0] + perturb_checkpoint_px,
                _project_1600x900(7, 4)[1],
            ],
            "label": "cp-far",
        },
    ]
    cal = BoardCalibration("1-1", 1600, 900)
    cal.fit_view("normal", anchors, checkpoints=checkpoints, require_pass=False)
    return cal, checkpoints


class BoardAnnotatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.frame_png = make_minimal_png(1600, 900, rgb=(24, 28, 36))

    def setUp(self) -> None:
        self.tmp = Path(self.enterContext(TemporaryDirectory()))
        self.img_1600 = self.tmp / "frame_1600x900.png"
        self.img_1600.write_bytes(self.frame_png)

    def test_valid_calibration_with_real_atlas_and_profile_a_draft(self) -> None:
        atlas_before = hashlib.sha256(ATLAS_HTML.read_bytes()).hexdigest()
        cal, checkpoints = _make_1_1_calibration(perturb_checkpoint_px=2.0)  # ~0.02 tiles <= 0.15
        out_png = self.tmp / "overlay_1_1.png"

        report = render_board_calibration_overlay(
            image_source=self.img_1600,
            stage_id="1-1",
            atlas_path=ATLAS_HTML,
            calibration=cal,
            out_path=out_png,
            draft=DRAFT_1_1,
            checkpoints=checkpoints,
            renderer="auto",
        )

        # Atlas must remain 100% read-only
        self.assertEqual(hashlib.sha256(ATLAS_HTML.read_bytes()).hexdigest(), atlas_before)

        self.assertEqual(report.stage_id, "1-1")
        self.assertEqual(report.stage_name, "Synthetic")
        self.assertEqual(report.grid_size, (11, 7))
        self.assertEqual(report.resolution, (1600, 900))
        self.assertTrue(report.evaluation.passed)
        self.assertLessEqual(report.evaluation.max_error_tiles, 0.15)
        self.assertEqual(len(report.tiles), 77)
        self.assertEqual(report.blue_boxes, ((0, 3),))
        self.assertGreaterEqual(len(report.red_boxes), 1)
        self.assertEqual(report.draft_status, "unverified")
        self.assertEqual(len(report.placements), 3)
        self.assertEqual([(p.x, p.y, p.direction_code) for p in report.placements], [
            (1, 3, "RIGHT"),
            (2, 2, "DOWN"),
            (1, 4, "UP"),
        ])

        # JSON serializable check
        as_dict = report.to_dict()
        dumped = json.dumps(as_dict, ensure_ascii=False)
        self.assertIn("Synthetic", dumped)

        # If PIL or cv2 is installed, PNG must be written and valid 1600x900
        if is_cv_available() or is_pil_available():
            self.assertTrue(report.rendered_png)
            self.assertTrue(out_png.is_file())
            out_bytes = out_png.read_bytes()
            self.assertEqual(validate_png_bytes(out_bytes), (1600, 900))
            self.assertNotEqual(out_bytes, self.img_1600.read_bytes())

    def test_rejects_error_above_015_tiles_and_resolution_or_stage_mismatch(self) -> None:
        # 1. Checkpoint error > 0.15 tiles (~0.40 tiles) rejected & output NOT created
        bad_cal, bad_cps = _make_1_1_calibration(perturb_checkpoint_px=42.0)
        bad_out = self.tmp / "should_not_exist.png"
        with self.assertRaises(CalibrationError):
            render_board_calibration_overlay(
                image_source=self.img_1600,
                stage_id="1-1",
                atlas_path=ATLAS_HTML,
                calibration=bad_cal,
                out_path=bad_out,
                draft=DRAFT_1_1,
                checkpoints=bad_cps,
            )
        self.assertFalse(bad_out.exists())

        # 2. Resolution mismatch (1280x720 image vs 1600x900 requirement)
        img_720 = self.tmp / "frame_1280x720.png"
        img_720.write_bytes(make_minimal_png(1280, 720, rgb=(10, 10, 10)))
        good_cal, good_cps = _make_1_1_calibration()
        with self.assertRaises(ResolutionMismatchError):
            render_board_calibration_overlay(
                image_source=img_720,
                stage_id="1-1",
                atlas_path=ATLAS_HTML,
                calibration=good_cal,
                out_path=bad_out,
                checkpoints=good_cps,
            )

        # 3. Stage ID mismatch between calibration (1-1) and requested stage (1-2)
        with self.assertRaises(BoardAnnotationError):
            render_board_calibration_overlay(
                image_source=self.img_1600,
                stage_id="1-2",
                atlas_path=ATLAS_HTML,
                calibration=good_cal,
                out_path=bad_out,
                checkpoints=good_cps,
            )

        # 4. Missing checkpoints completely rejected
        no_cp_cal = BoardCalibration("1-1", 1600, 900)
        no_cp_cal.fit_view(
            "normal",
            [
                ((0, 0), _project_1600x900(0, 0)),
                ((10, 0), _project_1600x900(10, 0)),
                ((10, 6), _project_1600x900(10, 6)),
                ((0, 6), _project_1600x900(0, 6)),
            ],
        )
        with self.assertRaises(CalibrationError):
            render_board_calibration_overlay(
                image_source=self.img_1600,
                stage_id="1-1",
                atlas_path=ATLAS_HTML,
                calibration=no_cp_cal,
                out_path=bad_out,
            )

    def test_graceful_json_fallback_when_optional_renderers_unavailable(self) -> None:
        cal, checkpoints = _make_1_1_calibration()
        out_png = self.tmp / "fallback_overlay.png"
        with (
            mock.patch.object(ba, "is_cv_available", return_value=False),
            mock.patch.object(ba, "is_pil_available", return_value=False),
        ):
            report = render_board_calibration_overlay(
                image_source=self.img_1600,
                stage_id="1-1",
                atlas_path=ATLAS_HTML,
                calibration=cal,
                out_path=out_png,
                draft=DRAFT_1_1,
                checkpoints=checkpoints,
                renderer="auto",
            )
        self.assertFalse(report.rendered_png)
        self.assertEqual(report.renderer, "none")
        self.assertIsNone(report.output_png_path)
        self.assertFalse(out_png.exists())
        self.assertTrue(report.evaluation.passed)
        self.assertEqual(len(report.tiles), 77)
        self.assertEqual(len(report.placements), 3)

    @unittest.skipUnless(is_pil_available(), "Pillow not installed in current Python")
    def test_pil_renderer_writes_valid_1600x900_png(self) -> None:
        cal, checkpoints = _make_1_1_calibration()
        out_png = self.tmp / "overlay_pil.png"
        report = render_board_calibration_overlay(
            image_source=self.img_1600,
            stage_id="1-1",
            atlas_path=ATLAS_HTML,
            calibration=cal,
            out_path=out_png,
            draft=DRAFT_1_1,
            checkpoints=checkpoints,
            renderer="pil",
        )
        self.assertTrue(report.rendered_png)
        self.assertEqual(report.renderer, "pil")
        self.assertTrue(out_png.is_file())
        self.assertEqual(validate_png_bytes(out_png.read_bytes()), (1600, 900))

    @unittest.skipUnless(is_cv_available(), "OpenCV not installed in system Python")
    def test_cv2_renderer_writes_valid_1600x900_png(self) -> None:
        cal, checkpoints = _make_1_1_calibration()
        out_png = self.tmp / "overlay_cv2.png"
        report = render_board_calibration_overlay(
            image_source=self.img_1600,
            stage_id="1-1",
            atlas_path=ATLAS_HTML,
            calibration=cal,
            out_path=out_png,
            draft=DRAFT_1_1,
            checkpoints=checkpoints,
            renderer="cv2",
        )
        self.assertTrue(report.rendered_png)
        self.assertEqual(report.renderer, "cv2")
        self.assertTrue(out_png.is_file())
        self.assertEqual(validate_png_bytes(out_png.read_bytes()), (1600, 900))


if __name__ == "__main__":
    unittest.main()
