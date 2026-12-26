"""Tiered replay verification helpers for offline RO6 historical recordings.

Environment variable ``RO6_TEST_TIER``:
- ``fast`` (default): validates 100% of ``manifest.json`` bytes/SHA-256, frame count,
  resolution, unique ``frame_seq`` values, and on-disk existence/non-empty size of EVERY
  referenced frame file, then executes a deterministic double-pass ``ReplayDevice``
  (``verify_hash=True, verify_png=True``) over a stratified sample (first, last, optional
  keyframe indices, evenly strided interior frames; default ``<= 24`` frames per recording).
- ``full``: runs the exact same manifest checks PLUS deterministic double-pass
  ``ReplayDevice`` verification over 100% of every frame in the recording.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any, Mapping, Sequence

from blackflow.replay import ReplayDevice, ReplayExhaustedError, ReplayIntegrityError

RO6_TEST_TIER_ENV = "RO6_TEST_TIER"
DEFAULT_TEST_TIER = "fast"
VALID_TEST_TIERS: tuple[str, ...] = ("fast", "full")
DEFAULT_FAST_MAX_FRAMES = 24
VALID_DIGEST_MODES: tuple[str, ...] = ("seq_sha256", "seq_meta_sha256", "image_bytes")
_HEX_CHARS = frozenset("0123456789abcdefABCDEF")


@dataclass(frozen=True)
class ReplayTierResult:
    """Structured result from a tiered double-pass manifest replay check."""

    tier: str
    manifest_path: Path
    manifest_sha256: str
    resolution: tuple[int, int]
    total_frames: int
    replayed_frames: int
    selected_indices: tuple[int, ...]
    all_frame_seqs: tuple[int, ...]
    manifest_files_verified: int
    pass1_digest: str
    pass2_digest: str
    pass1_seqs: tuple[int, ...]
    pass2_seqs: tuple[int, ...]
    pass1_hashes: tuple[str, ...]
    pass2_hashes: tuple[str, ...]


def get_ro6_test_tier(env_value: str | None = None) -> str:
    """Resolve and strictly validate ``RO6_TEST_TIER`` (default ``'fast'``)."""
    raw = os.environ.get(RO6_TEST_TIER_ENV) if env_value is None else env_value
    if raw is None or not raw.strip():
        return DEFAULT_TEST_TIER
    normalized = raw.strip().lower()
    if normalized not in VALID_TEST_TIERS:
        raise ValueError(
            f"Invalid {RO6_TEST_TIER_ENV}={raw!r}; expected one of {VALID_TEST_TIERS}."
        )
    return normalized


def select_stratified_frame_indices(
    total_frames: int,
    *,
    tier: str,
    max_fast_frames: int = DEFAULT_FAST_MAX_FRAMES,
    keyframe_indices: Sequence[int] = (),
) -> tuple[int, ...]:
    """Deterministically select replay frame indices for ``fast`` or ``full`` tier."""
    if type(total_frames) is not int or total_frames < 0:
        raise ValueError(f"total_frames must be a non-negative int, got {total_frames!r}.")
    if tier not in VALID_TEST_TIERS:
        raise ValueError(f"Invalid tier={tier!r}; expected one of {VALID_TEST_TIERS}.")
    if type(max_fast_frames) is not int or max_fast_frames < 2:
        raise ValueError(f"max_fast_frames must be an int >= 2, got {max_fast_frames!r}.")

    if total_frames == 0:
        if keyframe_indices:
            raise ValueError(f"keyframe_indices non-empty for 0-frame recording: {keyframe_indices!r}")
        return ()

    for idx in keyframe_indices:
        if type(idx) is not int or not (0 <= idx < total_frames):
            raise ValueError(
                f"keyframe index {idx!r} out of range for total_frames={total_frames}."
            )

    if tier == "full" or total_frames <= max_fast_frames:
        return tuple(range(total_frames))

    chosen: set[int] = {0, total_frames - 1}
    for idx in sorted(set(keyframe_indices)):
        if len(chosen) >= max_fast_frames:
            break
        chosen.add(idx)

    if len(chosen) < max_fast_frames:
        # Evenly strided anchors spanning [0, total_frames - 1]
        for slot in range(max_fast_frames):
            if len(chosen) >= max_fast_frames:
                break
            candidate = round(slot * (total_frames - 1) / (max_fast_frames - 1))
            chosen.add(int(candidate))

    if len(chosen) < max_fast_frames:
        # Deterministic gap fill if rounding collided with pre-selected keyframes
        for candidate in range(total_frames):
            if len(chosen) >= max_fast_frames:
                break
            chosen.add(candidate)

    return tuple(sorted(chosen))


def _is_hex64(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in _HEX_CHARS for ch in value)
    )


def verify_manifest_files_exist(
    manifest_data: Mapping[str, Any],
    frames_root: Path,
    *,
    expected_resolution: tuple[int, int] | None = None,
) -> tuple[tuple[int, int], tuple[int, ...]]:
    """Verify 100% of manifest frame metadata and on-disk file existence/non-empty size."""
    if not isinstance(manifest_data, Mapping) or not isinstance(manifest_data.get("frames"), list):
        raise ReplayIntegrityError("回放索引格式无效，缺少 frames 列表。")

    frames = manifest_data["frames"]
    default_width = manifest_data.get("width")
    default_height = manifest_data.get("height")
    has_default_res = type(default_width) is int and type(default_height) is int

    if expected_resolution is not None and has_default_res:
        if (default_width, default_height) != expected_resolution:
            raise ReplayIntegrityError(
                f"Manifest resolution {(default_width, default_height)} != expected {expected_resolution}."
            )

    root_abs = os.path.normcase(os.path.realpath(str(frames_root)))
    seen_seqs: set[int] = set()
    ordered_rows: list[tuple[int, int]] = []
    manifest_res: tuple[int, int] | None = (
        (default_width, default_height) if has_default_res else None
    )

    for idx, row in enumerate(frames):
        if not isinstance(row, Mapping):
            raise ReplayIntegrityError(f"第 {idx} 条帧索引不是对象。")
        seq = row.get("frame_seq")
        ts_ms = row.get("timestamp_ms")
        if type(seq) is not int or type(ts_ms) is not int:
            raise ReplayIntegrityError(f"第 {idx} 条帧缺少整数 frame_seq/timestamp_ms。")
        if seq in seen_seqs:
            raise ReplayIntegrityError(f"录制索引存在重复 frame_seq={seq}。")
        seen_seqs.add(seq)
        ordered_rows.append((seq, ts_ms))

        width = row.get("width", default_width)
        height = row.get("height", default_height)
        if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
            raise ReplayIntegrityError(f"帧 {seq} 分辨率无效：({width!r}, {height!r})。")
        if manifest_res is None:
            manifest_res = (width, height)
        elif (width, height) != manifest_res:
            raise ReplayIntegrityError(
                f"帧 {seq} 分辨率 {(width, height)} 与会话分辨率 {manifest_res} 不一致。"
            )
        if expected_resolution is not None and (width, height) != expected_resolution:
            raise ReplayIntegrityError(
                f"帧 {seq} 分辨率 {(width, height)} 与预期 {expected_resolution} 不一致。"
            )

        sha = row.get("sha256")
        if sha is not None and not _is_hex64(sha):
            raise ReplayIntegrityError(f"帧 {seq} 的 sha256 字段格式无效：{sha!r}。")

        raw_image_path = row.get("image_path")
        if not isinstance(raw_image_path, str) or not raw_image_path.strip():
            raise ReplayIntegrityError(f"帧 {seq} 缺少 image_path。")

        if os.path.isabs(raw_image_path):
            candidate = os.path.realpath(raw_image_path)
        else:
            candidate = os.path.realpath(os.path.join(str(frames_root), raw_image_path))
        candidate_nc = os.path.normcase(candidate)
        try:
            common = os.path.commonpath([root_abs, candidate_nc])
        except ValueError as exc:
            raise ReplayIntegrityError(f"帧路径越出回放根目录：{raw_image_path}") from exc
        if common != root_abs:
            raise ReplayIntegrityError(f"帧路径越出回放根目录：{raw_image_path}")

        try:
            st = os.stat(candidate)
        except OSError as exc:
            raise ReplayIntegrityError(f"帧 {seq} 图像文件缺失：{candidate}") from exc
        if not stat.S_ISREG(st.st_mode) or st.st_size <= 0:
            raise ReplayIntegrityError(f"帧 {seq} 图像文件无效或为空：{candidate}")

    if manifest_res is None:
        raise ReplayIntegrityError("空回放索引必须提供 width 与 height。")

    ordered_rows.sort(key=lambda item: (item[0], item[1]))
    all_seqs = tuple(seq for seq, _ts in ordered_rows)
    return manifest_res, all_seqs


def _run_single_replay_pass(
    manifest_path: Path,
    *,
    frames_root: Path,
    selected_indices: tuple[int, ...],
    replay_all_sequentially: bool,
    digest_mode: str,
    expected_resolution: tuple[int, int] | None,
    verify_hash: bool,
    verify_png: bool,
) -> tuple[str, tuple[int, ...], tuple[str, ...]]:
    with ReplayDevice.from_manifest(
        manifest_path,
        frames_root=frames_root,
        verify_hash=verify_hash,
        verify_png=verify_png,
    ) as dev:
        digest = hashlib.sha256()
        seqs: list[int] = []
        hashes: list[str] = []

        if replay_all_sequentially:
            while True:
                try:
                    frame = dev.next_frame()
                except ReplayExhaustedError:
                    break
                if expected_resolution is not None and frame.meta.resolution != expected_resolution:
                    raise ReplayIntegrityError(
                        f"帧 {frame.meta.frame_seq} 分辨率 {frame.meta.resolution} != {expected_resolution}"
                    )
                seqs.append(frame.meta.frame_seq)
                hashes.append(frame.sha256)
                if digest_mode == "seq_sha256":
                    digest.update(f"{frame.meta.frame_seq}:{frame.sha256}:".encode("utf-8"))
                elif digest_mode == "seq_meta_sha256":
                    digest.update(f"{frame.meta.frame_seq}:{frame.meta.sha256}:".encode("utf-8"))
                else:
                    digest.update(frame.image_bytes)
        else:
            for idx in selected_indices:
                dev.seek(idx)
                frame = dev.next_frame()
                if expected_resolution is not None and frame.meta.resolution != expected_resolution:
                    raise ReplayIntegrityError(
                        f"帧 {frame.meta.frame_seq} 分辨率 {frame.meta.resolution} != {expected_resolution}"
                    )
                seqs.append(frame.meta.frame_seq)
                hashes.append(frame.sha256)
                if digest_mode == "seq_sha256":
                    digest.update(f"{frame.meta.frame_seq}:{frame.sha256}:".encode("utf-8"))
                elif digest_mode == "seq_meta_sha256":
                    digest.update(f"{frame.meta.frame_seq}:{frame.meta.sha256}:".encode("utf-8"))
                else:
                    digest.update(frame.image_bytes)

        return digest.hexdigest(), tuple(seqs), tuple(hashes)


def run_tiered_manifest_double_replay(
    manifest_path: Path | str,
    *,
    frames_root: Path | str | None = None,
    tier: str | None = None,
    max_fast_frames: int = DEFAULT_FAST_MAX_FRAMES,
    expected_frame_count: int | None = None,
    expected_manifest_sha256: str | None = None,
    expected_resolution: tuple[int, int] | None = (1600, 900),
    digest_mode: str = "seq_sha256",
    keyframe_indices: Sequence[int] = (),
    verify_hash: bool = True,
    verify_png: bool = True,
) -> ReplayTierResult:
    """Execute tiered manifest integrity + deterministic double-pass ReplayDevice check."""
    if digest_mode not in VALID_DIGEST_MODES:
        raise ValueError(
            f"Invalid digest_mode={digest_mode!r}; expected one of {VALID_DIGEST_MODES}."
        )
    resolved_tier = get_ro6_test_tier(tier)
    path = Path(manifest_path)
    if not path.is_file():
        raise ReplayIntegrityError(f"回放索引文件不存在：{path}")

    raw_bytes = path.read_bytes()
    manifest_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    if expected_manifest_sha256 is not None:
        if manifest_sha256 != expected_manifest_sha256.lower():
            raise ReplayIntegrityError(
                f"Manifest SHA-256 mismatch for {path}: "
                f"expected {expected_manifest_sha256.lower()}, got {manifest_sha256}."
            )

    try:
        manifest_data = json.loads(raw_bytes.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ReplayIntegrityError(f"无法解析回放索引文件：{exc}") from exc

    root = Path(frames_root) if frames_root is not None else path.parent
    manifest_res, all_seqs = verify_manifest_files_exist(
        manifest_data,
        root,
        expected_resolution=expected_resolution,
    )
    total_frames = len(all_seqs)
    if expected_frame_count is not None and total_frames != expected_frame_count:
        raise ReplayIntegrityError(
            f"Manifest frame count mismatch for {path}: expected {expected_frame_count}, got {total_frames}."
        )

    selected_indices = select_stratified_frame_indices(
        total_frames,
        tier=resolved_tier,
        max_fast_frames=max_fast_frames,
        keyframe_indices=keyframe_indices,
    )
    replay_all_sequentially = resolved_tier == "full" or len(selected_indices) == total_frames

    d1, s1, h1 = _run_single_replay_pass(
        path,
        frames_root=root,
        selected_indices=selected_indices,
        replay_all_sequentially=replay_all_sequentially,
        digest_mode=digest_mode,
        expected_resolution=expected_resolution,
        verify_hash=verify_hash,
        verify_png=verify_png,
    )
    d2, s2, h2 = _run_single_replay_pass(
        path,
        frames_root=root,
        selected_indices=selected_indices,
        replay_all_sequentially=replay_all_sequentially,
        digest_mode=digest_mode,
        expected_resolution=expected_resolution,
        verify_hash=verify_hash,
        verify_png=verify_png,
    )

    if d1 != d2 or s1 != s2 or h1 != h2:
        raise ReplayIntegrityError(
            f"Non-deterministic double replay detected for {path} (tier={resolved_tier})."
        )

    return ReplayTierResult(
        tier=resolved_tier,
        manifest_path=path,
        manifest_sha256=manifest_sha256,
        resolution=manifest_res,
        total_frames=total_frames,
        replayed_frames=len(selected_indices),
        selected_indices=selected_indices,
        all_frame_seqs=all_seqs,
        manifest_files_verified=total_frames,
        pass1_digest=d1,
        pass2_digest=d2,
        pass1_seqs=s1,
        pass2_seqs=s2,
        pass1_hashes=h1,
        pass2_hashes=h2,
    )
