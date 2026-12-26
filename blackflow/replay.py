"""设备协议抽象与离线确定性录像回放器（零实机依赖）。"""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from typing import Iterator, Protocol, Sequence, runtime_checkable

from .models import ActionRecord, Frame, FrameMeta, InputReceipt


class ReplayError(Exception):
    """离线回放基类异常。"""


class ReplayIntegrityError(ReplayError):
    """录制帧缺失、损坏、哈希不匹配或分辨率不一致。"""


class ReplayExhaustedError(ReplayError, StopIteration):
    """录像已播放到末尾。"""


@runtime_checkable
class DeviceProtocol(Protocol):
    """设备层统一边界，预留后续 scrcpy / ADB 实机适配器接入。"""

    @property
    def instance_id(self) -> str: ...

    @property
    def resolution(self) -> tuple[int, int]: ...

    def next_frame(self) -> Frame: ...

    def send_action(self, action: ActionRecord) -> InputReceipt: ...

    def close(self) -> None: ...


class ReplayDevice:
    """从 manifest JSON 或 SQLite 录制会话确定性回放历史帧。"""

    def __init__(
        self,
        instance_id: str,
        resolution: tuple[int, int],
        frames: Sequence[FrameMeta],
        frames_root: Path | str,
        *,
        verify_hash: bool = True,
        verify_png: bool = True,
    ) -> None:
        if not isinstance(instance_id, str) or not instance_id.strip():
            raise ReplayError("instance_id 必须为非空字符串。")
        if (
            len(resolution) != 2
            or type(resolution[0]) is not int
            or type(resolution[1]) is not int
            or resolution[0] <= 0
            or resolution[1] <= 0
        ):
            raise ReplayError("resolution 必须为正整数二元组 (width, height)。")
        self._instance_id = instance_id
        self._resolution = (resolution[0], resolution[1])
        self._frames_root = Path(frames_root).resolve()
        self._verify_hash = verify_hash
        self._verify_png = verify_png
        self._closed = False
        self._cursor = 0
        self._last_timestamp_ms = 0
        self._recorded_actions: list[ActionRecord] = []

        ordered = sorted(frames, key=lambda item: (item.frame_seq, item.timestamp_ms))
        seen_seq: set[int] = set()
        for meta in ordered:
            if meta.frame_seq in seen_seq:
                raise ReplayIntegrityError(f"录制索引存在重复 frame_seq={meta.frame_seq}。")
            seen_seq.add(meta.frame_seq)
            if meta.image_path is None:
                raise ReplayIntegrityError(f"帧 {meta.frame_seq} 缺少 image_path。")
            if meta.resolution != self._resolution:
                raise ReplayIntegrityError(
                    f"帧 {meta.frame_seq} 分辨率 {meta.resolution} 与会话分辨率 {self._resolution} 不一致。"
                )
        self._frames: tuple[FrameMeta, ...] = tuple(ordered)

    @classmethod
    def from_manifest(
        cls,
        manifest_path: Path | str,
        frames_root: Path | str | None = None,
        *,
        verify_hash: bool = True,
        verify_png: bool = True,
    ) -> ReplayDevice:
        """从 manifest JSON 文件加载回放会话。"""
        path = Path(manifest_path)
        if not path.is_file():
            raise ReplayIntegrityError(f"回放索引文件不存在：{path}")
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            raise ReplayIntegrityError(f"无法解析回放索引文件：{exc}") from exc
        if not isinstance(data, dict) or not isinstance(data.get("frames"), list):
            raise ReplayIntegrityError("回放索引格式无效，缺少 frames 列表。")

        root = Path(frames_root) if frames_root is not None else path.parent
        default_instance = data.get("instance_id", "replay")
        default_width = data.get("width")
        default_height = data.get("height")

        metas: list[FrameMeta] = []
        for idx, row in enumerate(data["frames"]):
            if not isinstance(row, dict):
                raise ReplayIntegrityError(f"第 {idx} 条帧索引不是对象。")
            width = row.get("width", default_width)
            height = row.get("height", default_height)
            instance_id = row.get("instance_id", default_instance)
            try:
                meta = FrameMeta(
                    instance_id=instance_id,
                    width=width,
                    height=height,
                    timestamp_ms=row["timestamp_ms"],
                    frame_seq=row["frame_seq"],
                    image_path=row.get("image_path"),
                    sha256=row.get("sha256"),
                )
            except (KeyError, ValueError, TypeError) as exc:
                raise ReplayIntegrityError(f"第 {idx} 条帧元数据无效：{exc}") from exc
            metas.append(meta)

        if not metas:
            if type(default_width) is not int or type(default_height) is not int:
                raise ReplayIntegrityError("空回放索引必须提供 width 与 height。")
            resolution = (default_width, default_height)
        else:
            resolution = (
                (default_width, default_height)
                if type(default_width) is int and type(default_height) is int
                else metas[0].resolution
            )

        return cls(
            instance_id=str(default_instance),
            resolution=resolution,
            frames=metas,
            frames_root=root,
            verify_hash=verify_hash,
            verify_png=verify_png,
        )

    @classmethod
    def from_sqlite(
        cls,
        db_path: Path | str,
        run_id: str,
        frames_root: Path | str | None = None,
        *,
        verify_hash: bool = True,
        verify_png: bool = True,
    ) -> ReplayDevice:
        """从 RunRecorder 生成的 SQLite 数据库加载指定局的帧序列。"""
        path = Path(db_path)
        if not path.is_file():
            raise ReplayIntegrityError(f"SQLite 录制库不存在：{path}")
        root = Path(frames_root) if frames_root is not None else path.parent

        wal_path = Path(f"{path}-wal")
        use_immutable = not (wal_path.is_file() and wal_path.stat().st_size > 0)
        uri_query = "?mode=ro&immutable=1" if use_immutable else "?mode=ro"
        conn = sqlite3.connect(path.resolve().as_uri() + uri_query, uri=True)
        try:
            cur = conn.cursor()
            run_row = cur.execute("SELECT run_id FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            if run_row is None:
                raise ReplayIntegrityError(f"录制库中未找到局编号：{run_id}")
            rows = cur.execute(
                """
                SELECT instance_id, width, height, timestamp_ms, frame_seq, image_path, sha256
                FROM frames
                WHERE run_id = ?
                ORDER BY frame_seq ASC
                """,
                (run_id,),
            ).fetchall()
        except sqlite3.Error as exc:
            raise ReplayIntegrityError(f"读取录制库失败：{exc}") from exc
        finally:
            conn.close()

        if not rows:
            raise ReplayIntegrityError(f"局 {run_id} 没有任何录制帧。")

        metas = [
            FrameMeta(
                instance_id=row[0],
                width=row[1],
                height=row[2],
                timestamp_ms=row[3],
                frame_seq=row[4],
                image_path=row[5],
                sha256=row[6],
            )
            for row in rows
        ]
        return cls(
            instance_id=metas[0].instance_id,
            resolution=metas[0].resolution,
            frames=metas,
            frames_root=root,
            verify_hash=verify_hash,
            verify_png=verify_png,
        )

    from_recorder_db = from_sqlite

    @property
    def instance_id(self) -> str:
        return self._instance_id

    @property
    def resolution(self) -> tuple[int, int]:
        return self._resolution

    @property
    def position(self) -> int:
        return self._cursor

    @property
    def recorded_actions(self) -> tuple[ActionRecord, ...]:
        return tuple(self._recorded_actions)

    def __len__(self) -> int:
        return len(self._frames)

    def has_next(self) -> bool:
        return not self._closed and self._cursor < len(self._frames)

    def peek_meta(self) -> FrameMeta | None:
        if self._closed or self._cursor >= len(self._frames):
            return None
        return self._frames[self._cursor]

    def reset(self) -> None:
        """重置回放游标与动作记录，确保同段录像可重复确定性回放。"""
        self._ensure_open()
        self._cursor = 0
        self._last_timestamp_ms = 0
        self._recorded_actions.clear()

    def seek(self, index: int) -> None:
        self._ensure_open()
        if type(index) is not int or not (0 <= index <= len(self._frames)):
            raise IndexError(f"回放索引越界：{index}")
        self._cursor = index
        self._last_timestamp_ms = self._frames[index - 1].timestamp_ms if index > 0 else 0

    def _resolve_image_path(self, raw_path: str) -> Path:
        candidate = Path(raw_path)
        resolved = candidate.resolve() if candidate.is_absolute() else (self._frames_root / candidate).resolve()
        if not candidate.is_absolute():
            try:
                resolved.relative_to(self._frames_root)
            except ValueError as exc:
                raise ReplayIntegrityError(f"帧路径越出回放根目录：{raw_path}") from exc
        return resolved

    def _load_frame(self, meta: FrameMeta) -> Frame:
        assert meta.image_path is not None
        img_path = self._resolve_image_path(meta.image_path)
        if not img_path.is_file():
            raise ReplayIntegrityError(f"帧 {meta.frame_seq} 图像文件缺失：{img_path}")
        try:
            data = img_path.read_bytes()
        except OSError as exc:
            raise ReplayIntegrityError(f"读取帧 {meta.frame_seq} 失败：{exc}") from exc
        if not data:
            raise ReplayIntegrityError(f"帧 {meta.frame_seq} 图像文件为空：{img_path}")

        frame = Frame(meta=meta, image_bytes=data)
        if self._verify_hash and meta.sha256 is not None:
            if frame.sha256 != meta.sha256.lower():
                raise ReplayIntegrityError(
                    f"帧 {meta.frame_seq} SHA-256 校验失败：预期 {meta.sha256}，实际 {frame.sha256}。"
                )
        if self._verify_png:
            try:
                frame.verify_integrity(check_png=True)
            except ValueError as exc:
                raise ReplayIntegrityError(str(exc)) from exc
        return frame

    def next_frame(self) -> Frame:
        self._ensure_open()
        if self._cursor >= len(self._frames):
            raise ReplayExhaustedError("录像帧已全部回放完毕。")
        meta = self._frames[self._cursor]
        frame = self._load_frame(meta)
        self._cursor += 1
        self._last_timestamp_ms = meta.timestamp_ms
        return frame

    def iter_frames(self) -> Iterator[Frame]:
        while self.has_next():
            yield self.next_frame()

    def send_action(self, action: ActionRecord) -> InputReceipt:
        """离线回放时不触碰任何设备，仅记录动作并返回确定性回执。"""
        self._ensure_open()
        if not isinstance(action, ActionRecord):
            raise TypeError("action 必须为 ActionRecord 实例。")
        self._recorded_actions.append(action)
        return InputReceipt(
            action_id=action.action_id,
            accepted=True,
            sent_at_ms=self._last_timestamp_ms,
            detail="offline-replay",
        )

    def close(self) -> None:
        self._closed = True

    def _ensure_open(self) -> None:
        if self._closed:
            raise ReplayError("ReplayDevice 已关闭。")

    def __enter__(self) -> ReplayDevice:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
