"""BlackFlow N16 M0 核心数据模型与纯标准库校验工具。"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from functools import cached_property
import hashlib
import struct
from typing import Any
import zlib


def _is_non_negative_int(value: Any) -> bool:
    return type(value) is int and value >= 0


def _is_positive_int(value: Any) -> bool:
    return type(value) is int and value > 0


def validate_png_bytes(data: bytes) -> tuple[int, int]:
    """校验 PNG 字节流的签名、IHDR、所有块 CRC 及 IEND，返回 (width, height)。"""
    if not isinstance(data, (bytes, bytearray)) or not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("无效的 PNG 文件头。")
    view = memoryview(data)
    pos = 8
    image_bytes = 0
    width = 0
    height = 0
    while pos + 12 <= len(data):
        length, kind = struct.unpack_from(">I4s", data, pos)
        end = pos + 8 + length
        if end + 4 > len(data):
            raise ValueError("PNG 数据块长度越界。")
        expected_crc = struct.unpack_from(">I", data, end)[0]
        if (zlib.crc32(view[pos + 4 : end]) & 0xFFFFFFFF) != expected_crc:
            raise ValueError("PNG 数据块 CRC 校验失败。")
        if pos == 8:
            if kind != b"IHDR" or length != 13:
                raise ValueError("PNG 缺少有效的 IHDR 块。")
            width, height = struct.unpack_from(">II", data, pos + 8)
            if not (0 < width < 2**31 and 0 < height < 2**31):
                raise ValueError("PNG 图像尺寸无效。")
        elif kind == b"IHDR":
            raise ValueError("PNG 重复出现 IHDR 块。")
        elif kind == b"IDAT":
            image_bytes += length
        elif kind == b"IEND":
            if length != 0 or image_bytes == 0 or end + 4 != len(data):
                raise ValueError("PNG 图像数据缺失或 IEND 结尾无效。")
            return width, height
        pos = end + 4
    raise ValueError("PNG 缺少完整的 IEND 块。")


def make_minimal_png(width: int = 2, height: int = 2, rgb: tuple[int, int, int] = (0, 0, 0)) -> bytes:
    """生成最小合法 RGB PNG 字节流（纯标准库，便于离线测试与合成样本）。"""
    if not (_is_positive_int(width) and _is_positive_int(height)):
        raise ValueError("width 和 height 必须为正整数。")
    r, g, b = rgb
    if not all(type(c) is int and 0 <= c <= 255 for c in (r, g, b)):
        raise ValueError("rgb 分量必须为 0..255 的整数。")

    def _chunk(kind: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(kind + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    scanline = b"\x00" + bytes((r, g, b)) * width
    raw = scanline * height
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw))
        + _chunk(b"IEND", b"")
    )


class FailureCategory(str, Enum):
    """对齐设计文档第 6 节的 7 类失败归因。"""

    RECOGNITION_ERROR = "识别出错"
    INPUT_INEFFECTIVE = "输入未生效"
    SQUAD_UNSATISFIED = "队伍不满足"
    TACTICAL_FAILURE = "战术失败"
    INSUFFICIENT_RESOURCES = "资源不足"
    VOLUNTARY_EXIT = "主动退出"
    NETWORK_DISCONNECTED = "网络中断"


@dataclass(frozen=True)
class FrameMeta:
    """单帧元数据，对应设计文档第 3 节的帧字段约定。"""

    instance_id: str
    width: int
    height: int
    timestamp_ms: int
    frame_seq: int
    image_path: str | None = None
    sha256: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.instance_id, str) or not self.instance_id.strip():
            raise ValueError("instance_id 必须为非空字符串。")
        if not _is_positive_int(self.width) or not _is_positive_int(self.height):
            raise ValueError("width 和 height 必须为正整数。")
        if not _is_non_negative_int(self.timestamp_ms):
            raise ValueError("timestamp_ms 必须为非负整数。")
        if not _is_non_negative_int(self.frame_seq):
            raise ValueError("frame_seq 必须为非负整数。")
        if self.image_path is not None and (not isinstance(self.image_path, str) or not self.image_path.strip()):
            raise ValueError("image_path 若提供则必须为非空字符串。")
        if self.sha256 is not None and (not isinstance(self.sha256, str) or len(self.sha256) != 64):
            raise ValueError("sha256 若提供则必须为 64 位十六进制摘要。")

    @property
    def resolution(self) -> tuple[int, int]:
        return (self.width, self.height)

    def to_dict(self) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "width": self.width,
            "height": self.height,
            "timestamp_ms": self.timestamp_ms,
            "frame_seq": self.frame_seq,
            "image_path": self.image_path,
            "sha256": self.sha256,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FrameMeta:
        return cls(
            instance_id=data["instance_id"],
            width=data["width"],
            height=data["height"],
            timestamp_ms=data["timestamp_ms"],
            frame_seq=data["frame_seq"],
            image_path=data.get("image_path"),
            sha256=data.get("sha256"),
        )


@dataclass(frozen=True)
class Frame:
    """帧元数据与原始图像字节。"""

    meta: FrameMeta
    image_bytes: bytes

    def __post_init__(self) -> None:
        if not isinstance(self.meta, FrameMeta):
            raise TypeError("meta 必须为 FrameMeta 实例。")
        if not isinstance(self.image_bytes, bytes) or len(self.image_bytes) == 0:
            raise ValueError("image_bytes 必须为非空 bytes。")

    @cached_property
    def sha256(self) -> str:
        return hashlib.sha256(self.image_bytes).hexdigest()

    def verify_integrity(self, *, check_png: bool = True) -> None:
        """校验哈希与可选 PNG 结构/分辨率一致性。"""
        actual_hash = self.sha256
        if self.meta.sha256 is not None and actual_hash != self.meta.sha256.lower():
            raise ValueError(
                f"帧 {self.meta.frame_seq} SHA-256 不匹配：预期 {self.meta.sha256}，实际 {actual_hash}。"
            )
        if check_png:
            width, height = validate_png_bytes(self.image_bytes)
            if (width, height) != (self.meta.width, self.meta.height):
                raise ValueError(
                    f"帧 {self.meta.frame_seq} 分辨率不匹配：元数据为 {self.meta.width}x{self.meta.height}，"
                    f"PNG 实际为 {width}x{height}。"
                )


@dataclass(frozen=True)
class ObservationRecord:
    """视觉识别后的结构化观察记录。"""

    run_id: str
    seq: int
    state_version: int
    frame_seq: int
    timestamp_ms: int
    page_type: str
    confidence: float
    payload: dict[str, Any] = field(default_factory=dict)
    conflicts: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.run_id, str) or not self.run_id.strip():
            raise ValueError("run_id 必须为非空字符串。")
        for name, value in (
            ("seq", self.seq),
            ("state_version", self.state_version),
            ("frame_seq", self.frame_seq),
            ("timestamp_ms", self.timestamp_ms),
        ):
            if not _is_non_negative_int(value):
                raise ValueError(f"{name} 必须为非负整数。")
        if not isinstance(self.page_type, str) or not self.page_type.strip():
            raise ValueError("page_type 必须为非空字符串。")
        if type(self.confidence) is bool or not isinstance(self.confidence, (int, float)):
            raise ValueError("confidence 必须为数值。")
        if not (0.0 <= float(self.confidence) <= 1.0):
            raise ValueError("confidence 必须在 [0.0, 1.0] 范围内。")
        if not isinstance(self.payload, dict):
            raise ValueError("payload 必须为 dict。")

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "seq": self.seq,
            "state_version": self.state_version,
            "frame_seq": self.frame_seq,
            "timestamp_ms": self.timestamp_ms,
            "page_type": self.page_type,
            "confidence": float(self.confidence),
            "payload": dict(self.payload),
            "conflicts": list(self.conflicts),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ObservationRecord:
        return cls(
            run_id=data["run_id"],
            seq=data["seq"],
            state_version=data["state_version"],
            frame_seq=data["frame_seq"],
            timestamp_ms=data["timestamp_ms"],
            page_type=data["page_type"],
            confidence=float(data["confidence"]),
            payload=dict(data.get("payload", {})),
            conflicts=tuple(data.get("conflicts", ())),
        )


@dataclass(frozen=True)
class ActionRecord:
    """待执行或已发出的单条动作记录，携带前置状态与过期约束。"""

    run_id: str
    action_id: str
    seq: int
    state_version: int
    page_precondition: str
    expires_at_ms: int
    action_type: str
    params: dict[str, Any] = field(default_factory=dict)
    expected_change: str = ""
    pre_state: dict[str, Any] = field(default_factory=dict)
    created_at_ms: int = 0

    def __post_init__(self) -> None:
        for name, value in (
            ("run_id", self.run_id),
            ("action_id", self.action_id),
            ("page_precondition", self.page_precondition),
            ("action_type", self.action_type),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} 必须为非空字符串。")
        for name, value in (
            ("seq", self.seq),
            ("state_version", self.state_version),
            ("expires_at_ms", self.expires_at_ms),
            ("created_at_ms", self.created_at_ms),
        ):
            if not _is_non_negative_int(value):
                raise ValueError(f"{name} 必须为非负整数。")
        if self.expires_at_ms < self.created_at_ms:
            raise ValueError("expires_at_ms 不能早于 created_at_ms。")
        if not isinstance(self.params, dict) or not isinstance(self.pre_state, dict):
            raise ValueError("params 和 pre_state 必须为 dict。")

    def is_expired(self, now_ms: int) -> bool:
        if not _is_non_negative_int(now_ms):
            raise ValueError("now_ms 必须为非负整数。")
        return now_ms > self.expires_at_ms

    def matches_precondition(self, current_page: str, current_state_version: int) -> bool:
        return current_page == self.page_precondition and current_state_version == self.state_version

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "action_id": self.action_id,
            "seq": self.seq,
            "state_version": self.state_version,
            "page_precondition": self.page_precondition,
            "expires_at_ms": self.expires_at_ms,
            "action_type": self.action_type,
            "params": dict(self.params),
            "expected_change": self.expected_change,
            "pre_state": dict(self.pre_state),
            "created_at_ms": self.created_at_ms,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ActionRecord:
        return cls(
            run_id=data["run_id"],
            action_id=data["action_id"],
            seq=data["seq"],
            state_version=data["state_version"],
            page_precondition=data["page_precondition"],
            expires_at_ms=data["expires_at_ms"],
            action_type=data["action_type"],
            params=dict(data.get("params", {})),
            expected_change=data.get("expected_change", ""),
            pre_state=dict(data.get("pre_state", {})),
            created_at_ms=data.get("created_at_ms", 0),
        )


@dataclass(frozen=True)
class ActionResultRecord:
    """动作发送与下一帧读回核对结果。"""

    run_id: str
    action_id: str
    seq: int
    status: str
    sent_at_ms: int
    first_change_ms: int | None = None
    confirmed_at_ms: int | None = None
    pre_frame_seq: int | None = None
    post_frame_seq: int | None = None
    detail: str = ""
    deviated: bool = False
    evidence: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name, value in (("run_id", self.run_id), ("action_id", self.action_id), ("status", self.status)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} 必须为非空字符串。")
        if not _is_non_negative_int(self.seq) or not _is_non_negative_int(self.sent_at_ms):
            raise ValueError("seq 和 sent_at_ms 必须为非负整数。")
        for name, value in (
            ("first_change_ms", self.first_change_ms),
            ("confirmed_at_ms", self.confirmed_at_ms),
            ("pre_frame_seq", self.pre_frame_seq),
            ("post_frame_seq", self.post_frame_seq),
        ):
            if value is not None and not _is_non_negative_int(value):
                raise ValueError(f"{name} 若提供则必须为非负整数。")
        if type(self.deviated) is not bool:
            raise ValueError("deviated 必须为 bool。")
        if not isinstance(self.evidence, dict):
            raise ValueError("evidence 必须为 dict。")

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "action_id": self.action_id,
            "seq": self.seq,
            "status": self.status,
            "sent_at_ms": self.sent_at_ms,
            "first_change_ms": self.first_change_ms,
            "confirmed_at_ms": self.confirmed_at_ms,
            "pre_frame_seq": self.pre_frame_seq,
            "post_frame_seq": self.post_frame_seq,
            "detail": self.detail,
            "deviated": self.deviated,
            "evidence": dict(self.evidence),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ActionResultRecord:
        return cls(
            run_id=data["run_id"],
            action_id=data["action_id"],
            seq=data["seq"],
            status=data["status"],
            sent_at_ms=data["sent_at_ms"],
            first_change_ms=data.get("first_change_ms"),
            confirmed_at_ms=data.get("confirmed_at_ms"),
            pre_frame_seq=data.get("pre_frame_seq"),
            post_frame_seq=data.get("post_frame_seq"),
            detail=data.get("detail", ""),
            deviated=bool(data.get("deviated", False)),
            evidence=dict(data.get("evidence", {})),
        )


@dataclass(frozen=True)
class FailureRecord:
    """失败归因记录。"""

    run_id: str
    seq: int
    timestamp_ms: int
    category: FailureCategory
    summary: str
    first_deviation_action_id: str | None = None
    frame_seq: int | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.run_id, str) or not self.run_id.strip():
            raise ValueError("run_id 必须为非空字符串。")
        if not _is_non_negative_int(self.seq) or not _is_non_negative_int(self.timestamp_ms):
            raise ValueError("seq 和 timestamp_ms 必须为非负整数。")
        if not isinstance(self.category, FailureCategory):
            raise ValueError("category 必须为 FailureCategory 枚举值。")
        if not isinstance(self.summary, str) or not self.summary.strip():
            raise ValueError("summary 必须为非空字符串。")
        if self.frame_seq is not None and not _is_non_negative_int(self.frame_seq):
            raise ValueError("frame_seq 若提供则必须为非负整数。")
        if not isinstance(self.details, dict):
            raise ValueError("details 必须为 dict。")

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "seq": self.seq,
            "timestamp_ms": self.timestamp_ms,
            "category": self.category.value,
            "summary": self.summary,
            "first_deviation_action_id": self.first_deviation_action_id,
            "frame_seq": self.frame_seq,
            "details": dict(self.details),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FailureRecord:
        raw_cat = data["category"]
        category = raw_cat if isinstance(raw_cat, FailureCategory) else FailureCategory(raw_cat)
        return cls(
            run_id=data["run_id"],
            seq=data["seq"],
            timestamp_ms=data["timestamp_ms"],
            category=category,
            summary=data["summary"],
            first_deviation_action_id=data.get("first_deviation_action_id"),
            frame_seq=data.get("frame_seq"),
            details=dict(data.get("details", {})),
        )


@dataclass(frozen=True)
class InputReceipt:
    """设备层发送单条动作后的回执（仅代表已发送，不代表游戏内已生效）。"""

    action_id: str
    accepted: bool
    sent_at_ms: int
    detail: str = ""
