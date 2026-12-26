"""M0 数据模型与 PNG 校验单测。"""

from __future__ import annotations

import hashlib
import unittest
from unittest.mock import patch

from blackflow.models import (
    ActionRecord,
    ActionResultRecord,
    FailureCategory,
    FailureRecord,
    Frame,
    FrameMeta,
    ObservationRecord,
    make_minimal_png,
    validate_png_bytes,
)


class ModelsTests(unittest.TestCase):
    def test_frame_digest_reused_only_for_the_same_frame(self):
        data = make_minimal_png()
        digest = hashlib.sha256(data).hexdigest()
        meta = FrameMeta("test", 2, 2, 0, 0, sha256=digest)
        frame = Frame(meta, data)
        with patch("blackflow.models.hashlib.sha256", wraps=hashlib.sha256) as sha:
            self.assertEqual(frame.sha256, digest)
            frame.verify_integrity()
            sha.assert_called_once_with(data)
            with self.assertRaises(ValueError):
                Frame(meta, make_minimal_png(rgb=(1, 2, 3))).verify_integrity()
            self.assertEqual(sha.call_count, 2)

    def test_failure_categories_match_design_doc(self):
        expected = {
            "识别出错",
            "输入未生效",
            "队伍不满足",
            "战术失败",
            "资源不足",
            "主动退出",
            "网络中断",
        }
        actual = {cat.value for cat in FailureCategory}
        self.assertEqual(actual, expected)
        self.assertEqual(len(FailureCategory), 7)

    def test_frame_and_png_integrity(self):
        raw = make_minimal_png(16, 9, (10, 20, 30))
        self.assertEqual(validate_png_bytes(raw), (16, 9))
        digest = hashlib.sha256(raw).hexdigest()
        meta = FrameMeta(
            instance_id="sample",
            width=16,
            height=9,
            timestamp_ms=1000,
            frame_seq=1,
            image_path="frames/run-1/frame_000001.png",
            sha256=digest,
        )
        frame = Frame(meta=meta, image_bytes=raw)
        frame.verify_integrity(check_png=True)
        self.assertEqual(FrameMeta.from_dict(meta.to_dict()), meta)

        # 哈希不匹配
        bad_meta = FrameMeta(
            instance_id="sample",
            width=16,
            height=9,
            timestamp_ms=1000,
            frame_seq=1,
            sha256="0" * 64,
        )
        with self.assertRaises(ValueError):
            Frame(meta=bad_meta, image_bytes=raw).verify_integrity()

        # PNG 尺寸与元数据不符
        wrong_size = FrameMeta(
            instance_id="sample",
            width=32,
            height=9,
            timestamp_ms=1000,
            frame_seq=1,
            sha256=digest,
        )
        with self.assertRaises(ValueError):
            Frame(meta=wrong_size, image_bytes=raw).verify_integrity(check_png=True)

        # PNG CRC 损坏
        corrupt = bytearray(raw)
        corrupt[-1] ^= 0xFF
        with self.assertRaises(ValueError):
            validate_png_bytes(bytes(corrupt))

    def test_frame_meta_rejects_invalid_fields(self):
        with self.assertRaises(ValueError):
            FrameMeta(instance_id="", width=16, height=9, timestamp_ms=0, frame_seq=0)
        with self.assertRaises(ValueError):
            FrameMeta(instance_id="m1", width=True, height=9, timestamp_ms=0, frame_seq=0)
        with self.assertRaises(ValueError):
            FrameMeta(instance_id="m1", width=16, height=0, timestamp_ms=0, frame_seq=0)
        with self.assertRaises(ValueError):
            FrameMeta(instance_id="m1", width=16, height=9, timestamp_ms=-1, frame_seq=0)
        with self.assertRaises(ValueError):
            FrameMeta(instance_id="m1", width=16, height=9, timestamp_ms=0, frame_seq=0, sha256="short")

    def test_observation_action_result_failure_round_trip(self):
        obs = ObservationRecord(
            run_id="run-1",
            seq=1,
            state_version=2,
            frame_seq=5,
            timestamp_ms=1500,
            page_type="battle",
            confidence=0.95,
            payload={"dp": 15, "stage": "1-1"},
            conflicts=("dp_ocr_diff",),
        )
        self.assertEqual(ObservationRecord.from_dict(obs.to_dict()), obs)

        action = ActionRecord(
            run_id="run-1",
            action_id="act-001",
            seq=1,
            state_version=2,
            page_precondition="battle",
            expires_at_ms=2500,
            action_type="deploy",
            params={"x": 1, "y": 3, "dir": "右"},
            expected_change="dp_decreased",
            pre_state={"dp": 15},
            created_at_ms=1600,
        )
        self.assertEqual(ActionRecord.from_dict(action.to_dict()), action)
        self.assertFalse(action.is_expired(2500))
        self.assertTrue(action.is_expired(2501))
        self.assertTrue(action.matches_precondition("battle", 2))
        self.assertFalse(action.matches_precondition("map", 2))
        self.assertFalse(action.matches_precondition("battle", 3))

        result = ActionResultRecord(
            run_id="run-1",
            action_id="act-001",
            seq=1,
            status="confirmed",
            sent_at_ms=1620,
            first_change_ms=1700,
            confirmed_at_ms=1900,
            pre_frame_seq=5,
            post_frame_seq=8,
            detail="部署确认",
            deviated=False,
            evidence={"dp_after": 3},
        )
        self.assertEqual(ActionResultRecord.from_dict(result.to_dict()), result)

        failure = FailureRecord(
            run_id="run-1",
            seq=1,
            timestamp_ms=5000,
            category=FailureCategory.INPUT_INEFFECTIVE,
            summary="拖拽未触发选向界面",
            first_deviation_action_id="act-001",
            frame_seq=8,
            details={"reason": "no_direction_ring"},
        )
        self.assertEqual(FailureRecord.from_dict(failure.to_dict()), failure)

    def test_invalid_record_bounds(self):
        with self.assertRaises(ValueError):
            ObservationRecord(
                run_id="r1", seq=1, state_version=1, frame_seq=1,
                timestamp_ms=10, page_type="map", confidence=1.5,
            )
        with self.assertRaises(ValueError):
            ActionRecord(
                run_id="r1", action_id="a1", seq=1, state_version=1,
                page_precondition="map", expires_at_ms=500, action_type="tap",
                created_at_ms=600,
            )


if __name__ == "__main__":
    unittest.main()
