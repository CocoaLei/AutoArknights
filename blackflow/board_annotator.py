from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
import io
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from .calibration import (
    AnchorPoint,
    BoardCalibration,
    CalibrationError,
    CheckpointEvaluation,
    DEFAULT_MAX_ERROR_TILES,
    HomographyMapper,
    ResolutionMismatchError,
    evaluate_checkpoints,
)
from .drafts import (
    AtlasCatalog,
    DraftValidationError,
    PlacementEntry,
    StageDraft,
    StageSpec,
    load_draft,
)
from .models import validate_png_bytes
from enum import Enum

LAYOUT_RESOLUTION = (1600, 900)


def is_cv_available() -> bool:
    try:
        import_module("cv2")
        import_module("numpy")
    except ImportError:
        return False
    return True


class Direction(str, Enum):
    """Operator facing directions (matching Arknights tile gestures)."""

    UP = "UP"
    DOWN = "DOWN"
    LEFT = "LEFT"
    RIGHT = "RIGHT"
    NONE = "NONE"

    @classmethod
    def from_chinese(cls, text: str) -> "Direction":
        mapping = {
            "上": cls.UP,
            "↑": cls.UP,
            "UP": cls.UP,
            "下": cls.DOWN,
            "↓": cls.DOWN,
            "DOWN": cls.DOWN,
            "左": cls.LEFT,
            "←": cls.LEFT,
            "LEFT": cls.LEFT,
            "右": cls.RIGHT,
            "→": cls.RIGHT,
            "RIGHT": cls.RIGHT,
            "无": cls.NONE,
            "NONE": cls.NONE,
        }
        key = text.strip().upper() if text.isascii() else text.strip()
        if key not in mapping:
            raise ValueError(f"Unsupported direction: {text!r}")
        return mapping[key]



BLUE_BOX_TILE_KEYS: frozenset[str] = frozenset({"end"})
RED_BOX_TILE_KEYS: frozenset[str] = frozenset({"start", "flystart", "ftstart"})

_PIL_CACHE: tuple[Any, Any] | None = None
_PIL_CHECKED: bool = False


class BoardAnnotationError(CalibrationError):
    """Raised when inputs for board calibration overlay rendering are invalid."""


def is_pil_available() -> bool:
    """Return True iff Pillow (`PIL.Image` and `PIL.ImageDraw`) is importable."""
    global _PIL_CACHE, _PIL_CHECKED
    if _PIL_CHECKED:
        return _PIL_CACHE is not None
    _PIL_CHECKED = True
    try:
        pil_image = import_module("PIL.Image")
        pil_draw = import_module("PIL.ImageDraw")
    except Exception:
        _PIL_CACHE = None
        return False
    _PIL_CACHE = (pil_image, pil_draw)
    return True


def _get_pil() -> tuple[Any, Any] | None:
    if not is_pil_available():
        return None
    return _PIL_CACHE


def _parse_direction(raw_dir: str) -> Direction:
    return Direction.from_chinese(raw_dir)


def _direction_grid_vector(direction: Direction, length_tiles: float = 0.42) -> tuple[float, float]:
    if direction is Direction.UP:
        return (0.0, -length_tiles)
    if direction is Direction.DOWN:
        return (0.0, length_tiles)
    if direction is Direction.LEFT:
        return (-length_tiles, 0.0)
    if direction is Direction.RIGHT:
        return (length_tiles, 0.0)
    return (0.0, 0.0)


@dataclass(frozen=True)
class TileOverlayGeometry:
    """Projected screen-space polygon and metadata for a single Atlas board tile."""

    x: int
    y: int
    tile_key: str
    allow: str
    kind: str  # "blue_box" | "red_box" | "melee" | "ranged" | "all" | "non_deployable"
    center_px: tuple[float, float]
    corners_px: tuple[tuple[float, float], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "x": self.x,
            "y": self.y,
            "tile_key": self.tile_key,
            "allow": self.allow,
            "kind": self.kind,
            "center_px": [round(self.center_px[0], 2), round(self.center_px[1], 2)],
            "corners_px": [[round(px, 2), round(py, 2)] for px, py in self.corners_px],
        }


@dataclass(frozen=True)
class PlacementOverlayGeometry:
    """Projected screen-space anchor and facing arrow for a draft placement."""

    x: int
    y: int
    direction: str
    direction_code: str
    role: str
    allow: str | None
    center_px: tuple[float, float]
    arrow_end_px: tuple[float, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "x": self.x,
            "y": self.y,
            "direction": self.direction,
            "direction_code": self.direction_code,
            "role": self.role,
            "allow": self.allow,
            "center_px": [round(self.center_px[0], 2), round(self.center_px[1], 2)],
            "arrow_end_px": [round(self.arrow_end_px[0], 2), round(self.arrow_end_px[1], 2)],
        }


@dataclass(frozen=True)
class BoardAnnotationReport:
    """Structured result from `render_board_calibration_overlay` (always JSON-serializable)."""

    stage_id: str
    stage_name: str
    grid_size: tuple[int, int]
    resolution: tuple[int, int]
    view: str
    layer: str
    evaluation: CheckpointEvaluation
    tiles: tuple[TileOverlayGeometry, ...]
    blue_boxes: tuple[tuple[int, int], ...]
    red_boxes: tuple[tuple[int, int], ...]
    placements: tuple[PlacementOverlayGeometry, ...]
    draft_status: str | None
    rendered_png: bool
    renderer: str  # "cv2" | "pil" | "none"
    output_png_path: str | None = None
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_id": self.stage_id,
            "stage_name": self.stage_name,
            "grid_size": [self.grid_size[0], self.grid_size[1]],
            "resolution": [self.resolution[0], self.resolution[1]],
            "view": self.view,
            "layer": self.layer,
            "passed": self.evaluation.passed,
            "evaluation": self.evaluation.to_dict(),
            "tile_count": len(self.tiles),
            "blue_boxes": [list(pt) for pt in self.blue_boxes],
            "red_boxes": [list(pt) for pt in self.red_boxes],
            "placements": [p.to_dict() for p in self.placements],
            "draft_status": self.draft_status,
            "rendered_png": self.rendered_png,
            "renderer": self.renderer,
            "output_png_path": self.output_png_path,
            "note": self.note,
            "tiles": [t.to_dict() for t in self.tiles],
        }


def _extract_checkpoints_from_raw_view(view_payload: Mapping[str, Any], layer: str) -> list[AnchorPoint]:
    target: Mapping[str, Any] | None = None
    if layer in view_payload and isinstance(view_payload[layer], Mapping):
        target = view_payload[layer]
    elif "default" in view_payload and isinstance(view_payload["default"], Mapping):
        target = view_payload["default"]
    elif "checkpoints" in view_payload or "evaluation" in view_payload:
        target = view_payload

    if target is None:
        return []

    raw_cps = target.get("checkpoints")
    if isinstance(raw_cps, list) and raw_cps:
        return [AnchorPoint.coerce(item) for item in raw_cps]

    eval_obj = target.get("evaluation")
    if isinstance(eval_obj, Mapping) and isinstance(eval_obj.get("per_point"), list):
        pts: list[AnchorPoint] = []
        for item in eval_obj["per_point"]:
            if not isinstance(item, Mapping):
                continue
            grid = item.get("grid")
            screen = item.get("expected_screen") or item.get("screen")
            if grid is not None and screen is not None:
                pts.append(
                    AnchorPoint(
                        grid=(float(grid[0]), float(grid[1])),
                        screen=(float(screen[0]), float(screen[1])),
                        label=str(item.get("label", "")),
                    )
                )
        return pts
    return []


def load_calibration_and_checkpoints(
    calibration_source: BoardCalibration,
    *,
    view: str = "normal",
    layer: str = "default",
    expected_resolution: tuple[int, int] | None = LAYOUT_RESOLUTION,
    checkpoints: Sequence[AnchorPoint | tuple[tuple[float, float], tuple[float, float]] | Mapping[str, Any]]
    | Path
    | str
    | None = None,
) -> tuple[BoardCalibration, list[AnchorPoint]]:
    """Load `BoardCalibration` and resolve checkpoints."""
    embedded_cps: list[AnchorPoint] = []

    if isinstance(calibration_source, BoardCalibration):
        cal = calibration_source
        if expected_resolution is not None:
            cal.validate_resolution(expected_resolution[0], expected_resolution[1])
        cal_dict = cal.to_dict()
        views_map = cal_dict.get("views", {})
        if isinstance(views_map, Mapping) and isinstance(views_map.get(view), Mapping):
            embedded_cps = _extract_checkpoints_from_raw_view(views_map[view], layer)
    else:
        raise BoardAnnotationError("Expected a fitted BoardCalibration.")

    resolved_cps: list[AnchorPoint] = []
    if checkpoints is not None:
        if isinstance(checkpoints, (Path, str)):
            cp_path = Path(checkpoints)
            if not cp_path.is_file():
                raise BoardAnnotationError(f"检查点文件不存在：{cp_path}")
            try:
                cp_raw = json.loads(cp_path.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError) as exc:
                raise BoardAnnotationError(f"无法解析检查点 JSON {cp_path}：{exc}") from exc
            if isinstance(cp_raw, Mapping):
                cp_items = cp_raw.get("checkpoints")
                if not isinstance(cp_items, list):
                    raise BoardAnnotationError("检查点 JSON 对象缺少 checkpoints 数组。")
            elif isinstance(cp_raw, list):
                cp_items = cp_raw
            else:
                raise BoardAnnotationError("检查点 JSON 必须为数组或含 checkpoints 字段的对象。")
            resolved_cps = [AnchorPoint.coerce(item) for item in cp_items]
        else:
            resolved_cps = [AnchorPoint.coerce(item) for item in checkpoints]
    else:
        resolved_cps = embedded_cps

    return cal, resolved_cps


def _classify_tile_kind(tile_key: str, allow: str) -> str:
    if tile_key in BLUE_BOX_TILE_KEYS:
        return "blue_box"
    if tile_key in RED_BOX_TILE_KEYS:
        return "red_box"
    if allow == "MELEE":
        return "melee"
    if allow == "RANGED":
        return "ranged"
    if allow == "ALL":
        return "all"
    return "non_deployable"


def _project_board_geometry(
    spec: StageSpec,
    mapper: HomographyMapper,
    draft: StageDraft | None,
) -> tuple[
    tuple[TileOverlayGeometry, ...],
    tuple[tuple[int, int], ...],
    tuple[tuple[int, int], ...],
    tuple[PlacementOverlayGeometry, ...],
]:
    tiles_out: list[TileOverlayGeometry] = []
    blue_boxes: list[tuple[int, int]] = []
    red_boxes: list[tuple[int, int]] = []

    for y in range(spec.height):
        for x in range(spec.width):
            tile_key, allow = spec.tile_at(x, y)
            kind = _classify_tile_kind(tile_key, allow)
            if kind == "blue_box":
                blue_boxes.append((x, y))
            elif kind == "red_box":
                red_boxes.append((x, y))
            center_px = mapper.grid_to_screen(float(x), float(y))
            corners_px = (
                mapper.grid_to_screen(x - 0.5, y - 0.5),
                mapper.grid_to_screen(x + 0.5, y - 0.5),
                mapper.grid_to_screen(x + 0.5, y + 0.5),
                mapper.grid_to_screen(x - 0.5, y + 0.5),
            )
            tiles_out.append(
                TileOverlayGeometry(
                    x=x,
                    y=y,
                    tile_key=tile_key,
                    allow=allow,
                    kind=kind,
                    center_px=center_px,
                    corners_px=corners_px,
                )
            )

    placements_out: list[PlacementOverlayGeometry] = []
    if draft is not None:
        for entry in draft.placements:
            direction = _parse_direction(entry.dir)
            center_px = mapper.grid_to_screen(float(entry.x), float(entry.y))
            dx, dy = _direction_grid_vector(direction, length_tiles=0.42)
            arrow_end_px = mapper.grid_to_screen(entry.x + dx, entry.y + dy)
            placements_out.append(
                PlacementOverlayGeometry(
                    x=entry.x,
                    y=entry.y,
                    direction=entry.dir,
                    direction_code=direction.value,
                    role=entry.role,
                    allow=entry.allow,
                    center_px=center_px,
                    arrow_end_px=arrow_end_px,
                )
            )

    return (
        tuple(tiles_out),
        tuple(blue_boxes),
        tuple(red_boxes),
        tuple(placements_out),
    )


def _render_with_cv2(
    png_bytes: bytes,
    *,
    spec: StageSpec,
    mapper: HomographyMapper,
    tiles: Sequence[TileOverlayGeometry],
    placements: Sequence[PlacementOverlayGeometry],
    evaluation: CheckpointEvaluation,
    view: str,
    layer: str,
    draft_status: str | None,
) -> bytes:
    cv2 = import_module("cv2")
    np = import_module("numpy")

    buf = np.frombuffer(png_bytes, dtype=np.uint8)
    base = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if base is None:
        raise BoardAnnotationError("OpenCV 无法解码输入 PNG 图像。")
    overlay = base.copy()

    # Fill colors in BGR
    fill_bgr = {
        "blue_box": (235, 130, 30),
        "red_box": (45, 50, 235),
        "melee": (80, 185, 75),
        "ranged": (40, 165, 240),
        "all": (210, 200, 45),
        "non_deployable": (55, 55, 65),
    }

    for tile in tiles:
        pts = np.array(
            [[int(round(px)), int(round(py))] for px, py in tile.corners_px],
            dtype=np.int32,
        )
        color = fill_bgr.get(tile.kind, (70, 70, 70))
        if tile.kind != "non_deployable":
            cv2.fillPoly(overlay, [pts], color)

    canvas = cv2.addWeighted(overlay, 0.32, base, 0.68, 0.0)

    # Crisp perspective grid lines
    for gx in range(spec.width + 1):
        line_pts = [
            mapper.grid_to_screen(gx - 0.5, gy - 0.5) for gy in range(spec.height + 1)
        ]
        arr = np.array([[int(round(px)), int(round(py))] for px, py in line_pts], dtype=np.int32)
        cv2.polylines(canvas, [arr], False, (220, 230, 240), 1, cv2.LINE_AA)
    for gy in range(spec.height + 1):
        line_pts = [
            mapper.grid_to_screen(gx - 0.5, gy - 0.5) for gx in range(spec.width + 1)
        ]
        arr = np.array([[int(round(px)), int(round(py))] for px, py in line_pts], dtype=np.int32)
        cv2.polylines(canvas, [arr], False, (220, 230, 240), 1, cv2.LINE_AA)

    # Tile labels + special door borders
    font = cv2.FONT_HERSHEY_SIMPLEX
    for tile in tiles:
        cx, cy = int(round(tile.center_px[0])), int(round(tile.center_px[1]))
        if tile.kind in ("blue_box", "red_box"):
            pts = np.array(
                [[int(round(px)), int(round(py))] for px, py in tile.corners_px],
                dtype=np.int32,
            )
            border_c = (255, 160, 40) if tile.kind == "blue_box" else (50, 60, 255)
            cv2.polylines(canvas, [pts], True, border_c, 2, cv2.LINE_AA)
            tag = "BLUE" if tile.kind == "blue_box" else "RED"
            cv2.putText(canvas, tag, (cx - 18, cy - 10), font, 0.42, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(canvas, tag, (cx - 18, cy - 10), font, 0.42, border_c, 1, cv2.LINE_AA)
        coord_lbl = f"{tile.x},{tile.y}"
        cv2.putText(canvas, coord_lbl, (cx - 14, cy + 5), font, 0.38, (15, 15, 15), 2, cv2.LINE_AA)
        cv2.putText(canvas, coord_lbl, (cx - 14, cy + 5), font, 0.38, (245, 245, 245), 1, cv2.LINE_AA)

    # Draft placement markers & direction arrows
    for idx, pl in enumerate(placements, start=1):
        cx, cy = int(round(pl.center_px[0])), int(round(pl.center_px[1]))
        ex, ey = int(round(pl.arrow_end_px[0])), int(round(pl.arrow_end_px[1]))
        cv2.circle(canvas, (cx, cy), 14, (0, 235, 255), 2, cv2.LINE_AA)
        if pl.direction_code != Direction.NONE.value and (ex != cx or ey != cy):
            cv2.arrowedLine(canvas, (cx, cy), (ex, ey), (0, 235, 255), 3, cv2.LINE_AA, tipLength=0.35)
        pl_lbl = f"P{idx}:{pl.direction_code[0]}"
        cv2.putText(canvas, pl_lbl, (cx - 18, cy - 18), font, 0.44, (10, 10, 10), 3, cv2.LINE_AA)
        cv2.putText(canvas, pl_lbl, (cx - 18, cy - 18), font, 0.44, (0, 245, 255), 1, cv2.LINE_AA)

    # Checkpoint expected vs projected markers + error annotation
    for idx, cp in enumerate(evaluation.per_point):
        ex, ey = int(round(cp.expected_screen[0])), int(round(cp.expected_screen[1]))
        px, py = int(round(cp.projected_screen[0])), int(round(cp.projected_screen[1]))
        ok_cp = cp.error_tiles <= evaluation.threshold_tiles
        cp_color = (90, 240, 110) if ok_cp else (60, 60, 255)
        cv2.drawMarker(canvas, (ex, ey), (255, 255, 255), cv2.MARKER_CROSS, 12, 2, cv2.LINE_AA)
        cv2.circle(canvas, (px, py), 5, cp_color, -1, cv2.LINE_AA)
        cv2.line(canvas, (ex, ey), (px, py), cp_color, 2, cv2.LINE_AA)
        cp_lbl = f"{cp.label or f'CP{idx}'}:{cp.error_tiles:.3f}t({cp.error_px:.1f}px)"
        cv2.putText(canvas, cp_lbl, (ex + 8, ey - 6), font, 0.40, (15, 15, 15), 2, cv2.LINE_AA)
        cv2.putText(canvas, cp_lbl, (ex + 8, ey - 6), font, 0.40, cp_color, 1, cv2.LINE_AA)

    # Top HUD bar
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 34), (20, 24, 32), -1)
    status_str = "PASS" if evaluation.passed else "FAIL"
    draft_tag = f" | draft={draft_status}({len(placements)})" if draft_status is not None else ""
    header = (
        f"BlackFlow Overlay | stage={spec.stage_id} ({spec.width}x{spec.height}) | "
        f"view={view}/{layer} | max_err={evaluation.max_error_tiles:.4f}t <= "
        f"{evaluation.threshold_tiles:.2f}t [{status_str}]{draft_tag}"
    )
    hdr_color = (110, 245, 130) if evaluation.passed else (80, 80, 255)
    cv2.putText(canvas, header, (12, 23), font, 0.55, hdr_color, 1, cv2.LINE_AA)

    ok, encoded = cv2.imencode(".png", canvas, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise BoardAnnotationError("OpenCV 编码叠加 PNG 失败。")
    return encoded.tobytes()


def _render_with_pil(
    png_bytes: bytes,
    *,
    spec: StageSpec,
    mapper: HomographyMapper,
    tiles: Sequence[TileOverlayGeometry],
    placements: Sequence[PlacementOverlayGeometry],
    evaluation: CheckpointEvaluation,
    view: str,
    layer: str,
    draft_status: str | None,
) -> bytes:
    pil_mods = _get_pil()
    assert pil_mods is not None
    pil_image, pil_draw = pil_mods

    with pil_image.open(io.BytesIO(png_bytes)) as opened:
        base = opened.convert("RGBA")

    overlay = pil_image.new("RGBA", base.size, (0, 0, 0, 0))
    draw_ov = pil_draw.Draw(overlay)

    fill_rgba = {
        "blue_box": (30, 130, 235, 95),
        "red_box": (235, 50, 45, 95),
        "melee": (75, 185, 80, 72),
        "ranged": (240, 165, 40, 72),
        "all": (45, 200, 210, 72),
    }

    for tile in tiles:
        rgba = fill_rgba.get(tile.kind)
        if rgba is not None:
            poly = [(round(px), round(py)) for px, py in tile.corners_px]
            draw_ov.polygon(poly, fill=rgba)

    canvas = pil_image.alpha_composite(base, overlay)
    draw = pil_draw.Draw(canvas)

    # Perspective grid lines
    for gx in range(spec.width + 1):
        pts = [mapper.grid_to_screen(gx - 0.5, gy - 0.5) for gy in range(spec.height + 1)]
        draw.line([(round(px), round(py)) for px, py in pts], fill=(220, 230, 240, 220), width=1)
    for gy in range(spec.height + 1):
        pts = [mapper.grid_to_screen(gx - 0.5, gy - 0.5) for gx in range(spec.width + 1)]
        draw.line([(round(px), round(py)) for px, py in pts], fill=(220, 230, 240, 220), width=1)

    for tile in tiles:
        cx, cy = round(tile.center_px[0]), round(tile.center_px[1])
        if tile.kind in ("blue_box", "red_box"):
            poly = [(round(px), round(py)) for px, py in tile.corners_px]
            border_c = (40, 160, 255, 255) if tile.kind == "blue_box" else (255, 60, 50, 255)
            draw.polygon(poly, outline=border_c, width=2)
            tag = "BLUE" if tile.kind == "blue_box" else "RED"
            draw.text((cx - 14, cy - 16), tag, fill=border_c)
        draw.text((cx - 10, cy - 4), f"{tile.x},{tile.y}", fill=(245, 245, 245, 255))

    for idx, pl in enumerate(placements, start=1):
        cx, cy = round(pl.center_px[0]), round(pl.center_px[1])
        ex, ey = round(pl.arrow_end_px[0]), round(pl.arrow_end_px[1])
        r = 13
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(255, 235, 0, 255), width=2)
        if pl.direction_code != Direction.NONE.value and (ex != cx or ey != cy):
            draw.line((cx, cy, ex, ey), fill=(255, 235, 0, 255), width=3)
            # Arrowhead triangle
            angle = math.atan2(ey - cy, ex - cx)
            head_len = 10.0
            a1 = angle + math.radians(150)
            a2 = angle - math.radians(150)
            head = [
                (ex, ey),
                (round(ex + head_len * math.cos(a1)), round(ey + head_len * math.sin(a1))),
                (round(ex + head_len * math.cos(a2)), round(ey + head_len * math.sin(a2))),
            ]
            draw.polygon(head, fill=(255, 235, 0, 255))
        draw.text((cx - 14, cy - 26), f"P{idx}:{pl.direction_code[0]}", fill=(255, 245, 0, 255))

    for idx, cp in enumerate(evaluation.per_point):
        ex, ey = round(cp.expected_screen[0]), round(cp.expected_screen[1])
        px, py = round(cp.projected_screen[0]), round(cp.projected_screen[1])
        ok_cp = cp.error_tiles <= evaluation.threshold_tiles
        cp_c = (110, 240, 90, 255) if ok_cp else (255, 60, 60, 255)
        draw.line((ex - 6, ey, ex + 6, ey), fill=(255, 255, 255, 255), width=2)
        draw.line((ex, ey - 6, ex, ey + 6), fill=(255, 255, 255, 255), width=2)
        draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=cp_c)
        draw.line((ex, ey, px, py), fill=cp_c, width=2)
        cp_lbl = f"{cp.label or f'CP{idx}'}:{cp.error_tiles:.3f}t({cp.error_px:.1f}px)"
        draw.text((ex + 8, ey - 10), cp_lbl, fill=cp_c)

    draw.rectangle((0, 0, canvas.width, 30), fill=(20, 24, 32, 235))
    status_str = "PASS" if evaluation.passed else "FAIL"
    draft_tag = f" | draft={draft_status}({len(placements)})" if draft_status is not None else ""
    header = (
        f"BlackFlow Overlay | stage={spec.stage_id} ({spec.width}x{spec.height}) | "
        f"view={view}/{layer} | max_err={evaluation.max_error_tiles:.4f}t <= "
        f"{evaluation.threshold_tiles:.2f}t [{status_str}]{draft_tag}"
    )
    hdr_c = (130, 245, 110, 255) if evaluation.passed else (255, 80, 80, 255)
    draw.text((10, 9), header, fill=hdr_c)

    out_buf = io.BytesIO()
    canvas.convert("RGB").save(out_buf, format="PNG")
    return out_buf.getvalue()


def render_board_calibration_overlay(
    *,
    image_source: Path | str | bytes,
    stage_id: str,
    atlas_path: Path | str,
    calibration: BoardCalibration,
    out_path: Path | str | None = None,
    draft: StageDraft | Path | str | None = None,
    checkpoints: Sequence[AnchorPoint | tuple[tuple[float, float], tuple[float, float]] | Mapping[str, Any]]
    | Path
    | str
    | None = None,
    view: str = "normal",
    layer: str = "default",
    expected_resolution: tuple[int, int] = LAYOUT_RESOLUTION,
    max_error_tiles: float = DEFAULT_MAX_ERROR_TILES,
    renderer: str = "auto",
) -> BoardAnnotationReport:
    """Validate resolution & `<=0.15` tile error gate, then render a calibration overlay PNG.

    If optional `cv2`/`PIL` libraries are absent (or `renderer='none'`), returns the full
    structured `BoardAnnotationReport` without raising an error (`rendered_png=False`).
    """
    if renderer not in {"auto", "cv2", "pil", "none"}:
        raise BoardAnnotationError(
            f"renderer 必须为 'auto'、'cv2'、'pil' 或 'none'，收到 {renderer!r}。"
        )

    # 1. Read and validate input PNG resolution strictly
    if isinstance(image_source, (Path, str)):
        img_path = Path(image_source)
        if not img_path.is_file():
            raise BoardAnnotationError(f"输入图像文件不存在：{img_path}")
        png_bytes = img_path.read_bytes()
    elif isinstance(image_source, (bytes, bytearray, memoryview)):
        png_bytes = bytes(image_source)
    else:
        raise BoardAnnotationError(f"不支持的图像输入类型：{type(image_source).__name__}")

    img_w, img_h = validate_png_bytes(png_bytes)
    if (img_w, img_h) != expected_resolution:
        raise ResolutionMismatchError(
            f"输入图像分辨率为 {img_w}x{img_h}，与要求的 {expected_resolution[0]}x{expected_resolution[1]} 不一致。"
        )

    # 2. Load read-only Atlas stage spec
    catalog = AtlasCatalog.from_html(atlas_path)
    try:
        spec = catalog.get_stage(stage_id)
    except KeyError as exc:
        raise BoardAnnotationError(f"图册中不存在关卡 {stage_id!r}。") from exc

    # 3. Load calibration & checkpoints; validate resolution and stage_id consistency
    cal, resolved_cps = load_calibration_and_checkpoints(
        calibration,
        view=view,
        layer=layer,
        expected_resolution=expected_resolution,
        checkpoints=checkpoints,
    )
    cal.validate_resolution(img_w, img_h)
    if cal.stage_id != stage_id:
        raise BoardAnnotationError(
            f"标定关卡 stage_id={cal.stage_id!r} 与目标关卡 {stage_id!r} 不一致。"
        )
    if not resolved_cps:
        raise CalibrationError(
            f"视图 {view}/{layer} 缺少独立检查点，无法执行 <= {max_error_tiles} 格宽验收门槛。"
        )

    mapper = cal.get_homography(view, layer=layer, expected_resolution=(img_w, img_h))
    evaluation = evaluate_checkpoints(mapper, resolved_cps, max_error_tiles=max_error_tiles)
    if not evaluation.passed:
        raise CalibrationError(
            f"棋盘标定检查点最大误差 {evaluation.max_error_tiles:.4f} 格超过阈值 "
            f"{evaluation.threshold_tiles:.4f} 格，拒绝输出叠加图，请重新标定。"
        )

    # 4. Load optional draft (non-strict so unverified drafts can be inspected visually)
    resolved_draft: StageDraft | None = None
    if draft is not None:
        if isinstance(draft, StageDraft):
            resolved_draft = draft
        elif isinstance(draft, (Path, str)):
            resolved_draft = load_draft(draft, catalog=catalog, strict=False)
        else:
            raise DraftValidationError(f"不支持的 draft 类型：{type(draft).__name__}")
        if resolved_draft.stage_id != stage_id:
            raise DraftValidationError(
                f"草案关卡 id={resolved_draft.stage_id!r} 与目标关卡 {stage_id!r} 不一致。"
            )

    # 5. Project full tile & placement geometry
    tiles, blue_boxes, red_boxes, placements = _project_board_geometry(
        spec, mapper, resolved_draft
    )

    # 6. Select renderer gracefully
    chosen_renderer = "none"
    note = ""
    if renderer == "auto":
        if is_cv_available():
            chosen_renderer = "cv2"
        elif is_pil_available():
            chosen_renderer = "pil"
        else:
            chosen_renderer = "none"
            note = "当前 Python 环境未安装可选渲染依赖（cv2 / Pillow），已输出纯结构化 JSON 标定投影报告。"
    elif renderer == "cv2":
        if is_cv_available():
            chosen_renderer = "cv2"
        else:
            chosen_renderer = "none"
            note = "未安装 cv2，已降级为纯结构化 JSON 报告。"
    elif renderer == "pil":
        if is_pil_available():
            chosen_renderer = "pil"
        else:
            chosen_renderer = "none"
            note = "未安装 Pillow，已降级为纯结构化 JSON 报告。"
    else:
        chosen_renderer = "none"
        note = "按调用方要求跳过 PNG 栅格化，输出纯结构化 JSON 报告。"

    rendered_png = False
    written_out_path: str | None = None
    if chosen_renderer in ("cv2", "pil"):
        if chosen_renderer == "cv2":
            out_bytes = _render_with_cv2(
                png_bytes,
                spec=spec,
                mapper=mapper,
                tiles=tiles,
                placements=placements,
                evaluation=evaluation,
                view=view,
                layer=layer,
                draft_status=resolved_draft.status if resolved_draft is not None else None,
            )
        else:
            out_bytes = _render_with_pil(
                png_bytes,
                spec=spec,
                mapper=mapper,
                tiles=tiles,
                placements=placements,
                evaluation=evaluation,
                view=view,
                layer=layer,
                draft_status=resolved_draft.status if resolved_draft is not None else None,
            )
        out_w, out_h = validate_png_bytes(out_bytes)
        if (out_w, out_h) != (img_w, img_h):
            raise BoardAnnotationError(
                f"渲染输出 PNG 尺寸异常：期望 {img_w}x{img_h}，实际 {out_w}x{out_h}。"
            )
        if out_path is not None:
            dest = Path(out_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(out_bytes)
            written_out_path = str(dest)
        rendered_png = True

    return BoardAnnotationReport(
        stage_id=spec.stage_id,
        stage_name=spec.name,
        grid_size=(spec.width, spec.height),
        resolution=(img_w, img_h),
        view=view,
        layer=layer,
        evaluation=evaluation,
        tiles=tiles,
        blue_boxes=blue_boxes,
        red_boxes=red_boxes,
        placements=placements,
        draft_status=resolved_draft.status if resolved_draft is not None else None,
        rendered_png=rendered_png,
        renderer=chosen_renderer,
        output_png_path=written_out_path,
        note=note,
    )
