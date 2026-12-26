"""纯标准库 2D 透视单应标定（DLT + 列主元高斯消元）与检查点误差评估。"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math
from typing import Any, Mapping, Sequence

DEFAULT_MAX_ERROR_TILES = 0.15
DEFAULT_RANGED_Y_OFFSET_PX = -26.0
# Row-tiered z-offset for raised `wall/RANGED` high-ground blocks (1600x900 perspective):
# y <= 2 -> -12.0 px, y in (3, 4) -> -18.0 px, y >= 5 -> -26.0 px.
# Ground `road/MELEE` tiles ALWAYS use 0.0 px.
DEFAULT_RANGED_ROW_Z_OFFSETS: tuple[tuple[float, float], ...] = (
    (2.0, -12.0),
    (4.0, -18.0),
    (math.inf, -26.0),
)
ELEVATED_TILE_KINDS = frozenset({"RANGED", "WALL", "HIGH_GROUND", "HIGHGROUND"})
VALID_VIEWS = frozenset({"normal", "selected"})
VALID_LAYERS = frozenset({"default", "ground", "high_ground", "melee", "ranged"})
def is_elevated_ranged_tile(tile_kind: str | None) -> bool:
    """Return True if `tile_kind` denotes a raised `wall/RANGED` high-ground tile."""
    if not tile_kind or not isinstance(tile_kind, str):
        return False
    tokens = tile_kind.strip().upper().replace("/", " ").replace("-", "_").split()
    return any(tok in ELEVATED_TILE_KINDS for tok in tokens)


def compute_tile_z_offset(
    gy: float,
    tile_kind: str | None,
    *,
    row_z_offsets: Sequence[tuple[float, float]] = DEFAULT_RANGED_ROW_Z_OFFSETS,
    ranged_y_offset_px: float | None = None,
) -> float:
    """Compute vertical screen z-offset (px) for tile row `gy` and terrain `tile_kind`.

    - Ground `road/MELEE` (non-elevated) tiles ALWAYS return `0.0` (never shifted upward).
    - Raised `wall/RANGED` high-ground tiles use `ranged_y_offset_px` when explicitly given,
      otherwise apply configurable row-tiered offsets (default: `y <= 2 -> -12.0`,
      `2 < y <= 4 -> -18.0`, `y >= 5 -> -26.0`).
    """
    if not is_elevated_ranged_tile(tile_kind):
        return 0.0
    if ranged_y_offset_px is not None:
        if type(ranged_y_offset_px) is bool or not isinstance(ranged_y_offset_px, (int, float)) or not math.isfinite(ranged_y_offset_px):
            raise ValueError("ranged_y_offset_px 必须为有限数值。")
        return float(ranged_y_offset_px)
    if not row_z_offsets:
        return DEFAULT_RANGED_Y_OFFSET_PX
    y_val = float(gy)
    if not math.isfinite(y_val):
        raise ValueError("gy 必须为有限数值。")
    ordered = sorted(((float(bound), float(off)) for bound, off in row_z_offsets), key=lambda item: item[0])
    for max_y, offset_px in ordered:
        if y_val <= max_y + 1e-9:
            return offset_px
    return ordered[-1][1]


class CalibrationError(ValueError):
    """标定参数或求解失败。"""


class ResolutionMismatchError(CalibrationError):
    """当前画面分辨率与已保存标定不匹配，禁止复用旧标定。"""


class CalibrationStageMismatchError(CalibrationError):
    """目标关卡（中文关名或 stage_id）与标定文件 stage_name/stage_id 不一致，严禁跨关套用标定。"""


Point2D = tuple[float, float]
Matrix3x3 = tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]


@dataclass(frozen=True)
class AnchorPoint:
    """一对棋盘格坐标 (gx, gy) 与屏幕像素坐标 (px, py) 的对应点。"""

    grid: Point2D
    screen: Point2D
    label: str = ""

    def __post_init__(self) -> None:
        gx, gy = self.grid
        px, py = self.screen
        for val in (gx, gy, px, py):
            if type(val) is bool or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError("坐标必须为有限数值。")

    @classmethod
    def coerce(cls, item: AnchorPoint | tuple[Point2D, Point2D] | dict[str, Any]) -> AnchorPoint:
        if isinstance(item, AnchorPoint):
            return item
        if isinstance(item, dict):
            g = item["grid"]
            s = item["screen"] if "screen" in item else item["pixel"]
            return cls(
                grid=(float(g[0]), float(g[1])),
                screen=(float(s[0]), float(s[1])),
                label=str(item.get("label", item.get("name", ""))),
            )
        if isinstance(item, (tuple, list)) and len(item) == 2:
            g, s = item
            return cls(grid=(float(g[0]), float(g[1])), screen=(float(s[0]), float(s[1])))
        raise TypeError("锚点/检查点必须为 AnchorPoint、(grid, screen) 二元组或字典。")

    def to_dict(self) -> dict[str, Any]:
        return {
            "grid": [float(self.grid[0]), float(self.grid[1])],
            "screen": [float(self.screen[0]), float(self.screen[1])],
            "label": self.label,
        }


@dataclass(frozen=True)
class CheckpointError:
    """单个独立检查点的重投影误差明细。"""

    grid: Point2D
    expected_screen: Point2D
    projected_screen: Point2D
    backprojected_grid: Point2D
    error_tiles: float
    error_px: float
    label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "grid": list(self.grid),
            "expected_screen": list(self.expected_screen),
            "projected_screen": list(self.projected_screen),
            "backprojected_grid": list(self.backprojected_grid),
            "error_tiles": self.error_tiles,
            "error_px": self.error_px,
            "label": self.label,
        }


@dataclass(frozen=True)
class CheckpointEvaluation:
    """独立检查点整体误差评估结论。"""

    passed: bool
    max_error_tiles: float
    mean_error_tiles: float
    max_error_px: float
    threshold_tiles: float
    per_point: tuple[CheckpointError, ...]

    @property
    def needs_recalibration(self) -> bool:
        return not self.passed

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "needs_recalibration": self.needs_recalibration,
            "max_error_tiles": self.max_error_tiles,
            "mean_error_tiles": self.mean_error_tiles,
            "max_error_px": self.max_error_px,
            "threshold_tiles": self.threshold_tiles,
            "per_point": [p.to_dict() for p in self.per_point],
        }


def _triangle_area2(a: Point2D, b: Point2D, c: Point2D) -> float:
    return abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def _has_general_position_quad(points: Sequence[Point2D], eps: float = 1e-7) -> bool:
    """检查是否存在至少 4 个满足任意三点不共线的点。"""
    n = len(points)
    if n < 4:
        return False
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    span = max(max(xs) - min(xs), max(ys) - min(ys), 1.0)
    area_tol = eps * span * span

    if n <= 12:
        for quad in combinations(points, 4):
            if all(_triangle_area2(a, b, c) > area_tol for a, b, c in combinations(quad, 3)):
                return True
        return False

    # 大样本：先检查整体非共线，后续由列主元消元检查奇异性。
    p0 = points[0]
    p1 = max(points[1:], key=lambda p: math.hypot(p[0] - p0[0], p[1] - p0[1]))
    if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) <= eps * span:
        return False
    return any(_triangle_area2(p0, p1, p) > area_tol for p in points)


def _normalize_points(points: Sequence[Point2D]) -> tuple[list[Point2D], Matrix3x3, Matrix3x3]:
    """Hartley 坐标归一化，改善 DLT 线性方程条件数。"""
    n = len(points)
    cx = sum(p[0] for p in points) / n
    cy = sum(p[1] for p in points) / n
    mean_dist = sum(math.hypot(p[0] - cx, p[1] - cy) for p in points) / n
    if mean_dist < 1e-12:
        raise CalibrationError("锚点退化重合，无法归一化。")
    scale = math.sqrt(2.0) / mean_dist
    normed = [((p[0] - cx) * scale, (p[1] - cy) * scale) for p in points]
    t = (
        (scale, 0.0, -scale * cx),
        (0.0, scale, -scale * cy),
        (0.0, 0.0, 1.0),
    )
    t_inv = (
        (1.0 / scale, 0.0, cx),
        (0.0, 1.0 / scale, cy),
        (0.0, 0.0, 1.0),
    )
    return normed, t, t_inv


def _matmul3(a: Matrix3x3, b: Matrix3x3) -> Matrix3x3:
    return tuple(
        tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
        for i in range(3)
    )  # type: ignore[return-value]


def _det3(m: Matrix3x3) -> float:
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def _invert3(m: Matrix3x3) -> Matrix3x3:
    det = _det3(m)
    if abs(det) < 1e-12:
        raise CalibrationError("单应矩阵奇异或接近奇异，不可逆。")
    inv_det = 1.0 / det
    c00 = (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * inv_det
    c01 = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]) * inv_det
    c02 = (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv_det
    c10 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]) * inv_det
    c11 = (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv_det
    c12 = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]) * inv_det
    c20 = (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inv_det
    c21 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]) * inv_det
    c22 = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv_det
    return (
        (c00, c01, c02),
        (c10, c11, c12),
        (c20, c21, c22),
    )


def solve_linear_system(a: Sequence[Sequence[float]], b: Sequence[float], *, eps: float = 1e-10) -> list[float]:
    """列主元高斯消元法求解线性方程组 Ax = b，奇异时抛出 CalibrationError(ValueError)。"""
    n = len(a)
    if n == 0 or len(b) != n or any(len(row) != n for row in a):
        raise CalibrationError("线性方程组维度无效。")

    aug = [list(map(float, a[i])) + [float(b[i])] for i in range(n)]
    scale = max((abs(v) for row in aug for v in row[:n]), default=0.0)
    if scale == 0.0:
        raise CalibrationError("系数矩阵为零矩阵，奇异不可解。")
    pivot_tol = eps * scale

    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        pivot_val = aug[pivot_row][col]
        if abs(pivot_val) <= pivot_tol:
            raise CalibrationError("系数矩阵奇异或锚点共线，无法求解单应矩阵。")
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]

        pivot = aug[col][col]
        for r in range(col + 1, n):
            factor = aug[r][col] / pivot
            if factor == 0.0:
                continue
            aug[r][col] = 0.0
            for c in range(col + 1, n + 1):
                aug[r][c] -= factor * aug[col][c]

    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        rhs = aug[r][n] - sum(aug[r][c] * x[c] for c in range(r + 1, n))
        x[r] = rhs / aug[r][r]
    return x


class HomographyMapper:
    """2D 透视单应矩阵映射器（棋盘格坐标 <-> 屏幕像素坐标）。"""

    def __init__(self, matrix: Matrix3x3, anchors: Sequence[AnchorPoint] = ()) -> None:
        if len(matrix) != 3 or any(len(row) != 3 for row in matrix):
            raise CalibrationError("单应矩阵必须为 3x3。")
        norm_mat: Matrix3x3 = tuple(tuple(float(v) for v in row) for row in matrix)  # type: ignore[assignment]
        if not all(math.isfinite(v) for row in norm_mat for v in row):
            raise CalibrationError("单应矩阵元素必须为有限浮点数。")
        self._h = norm_mat
        self._h_inv = _invert3(norm_mat)
        self._anchors = tuple(anchors)

    @property
    def matrix(self) -> Matrix3x3:
        return self._h

    @property
    def inverse_matrix(self) -> Matrix3x3:
        return self._h_inv

    @property
    def anchors(self) -> tuple[AnchorPoint, ...]:
        return self._anchors

    @classmethod
    def fit(cls, anchors: Sequence[AnchorPoint | tuple[Point2D, Point2D] | dict[str, Any]]) -> HomographyMapper:
        """基于 >=4 个不共线锚点，用 DLT + 列主元高斯消元求解 2D 透视单应矩阵。"""
        pts = [AnchorPoint.coerce(item) for item in anchors]
        if len(pts) < 4:
            raise CalibrationError(f"至少需要 4 个不共线锚点，当前仅提供 {len(pts)} 个。")

        src_pts = [p.grid for p in pts]
        dst_pts = [p.screen for p in pts]

        if not _has_general_position_quad(src_pts):
            raise CalibrationError("棋盘格锚点共线或退化，无法确定唯一单应变换。")
        if not _has_general_position_quad(dst_pts):
            raise CalibrationError("屏幕锚点共线或退化，无法确定唯一单应变换。")

        src_norm, t_src, _ = _normalize_points(src_pts)
        dst_norm, _, t_dst_inv = _normalize_points(dst_pts)

        rows_a: list[list[float]] = []
        vec_b: list[float] = []
        for (x, y), (u, v) in zip(src_norm, dst_norm):
            rows_a.append([x, y, 1.0, 0.0, 0.0, 0.0, -x * u, -y * u])
            vec_b.append(u)
            rows_a.append([0.0, 0.0, 0.0, x, y, 1.0, -x * v, -y * v])
            vec_b.append(v)

        if len(rows_a) == 8:
            h_vec = solve_linear_system(rows_a, vec_b)
        else:
            # 过定情况使用正规方程 (A^T A) h = A^T b，结合列主元高斯消元求解。
            ata = [[0.0] * 8 for _ in range(8)]
            atb = [0.0] * 8
            for row, rhs in zip(rows_a, vec_b):
                for i in range(8):
                    ri = row[i]
                    atb[i] += ri * rhs
                    for j in range(i, 8):
                        ata[i][j] += ri * row[j]
            for i in range(8):
                for j in range(i):
                    ata[i][j] = ata[j][i]
            h_vec = solve_linear_system(ata, atb)

        h_norm: Matrix3x3 = (
            (h_vec[0], h_vec[1], h_vec[2]),
            (h_vec[3], h_vec[4], h_vec[5]),
            (h_vec[6], h_vec[7], 1.0),
        )
        h_raw = _matmul3(_matmul3(t_dst_inv, h_norm), t_src)
        scale = h_raw[2][2]
        if abs(scale) > 1e-12:
            h_final: Matrix3x3 = tuple(
                tuple(v / scale for v in row) for row in h_raw
            )  # type: ignore[assignment]
        else:
            h_final = h_raw

        return cls(h_final, anchors=pts)

    @staticmethod
    def _apply(m: Matrix3x3, x: float, y: float) -> Point2D:
        w = m[2][0] * x + m[2][1] * y + m[2][2]
        if abs(w) < 1e-12:
            raise CalibrationError("点位于单应变换无穷远线上，无法投影。")
        u = (m[0][0] * x + m[0][1] * y + m[0][2]) / w
        v = (m[1][0] * x + m[1][1] * y + m[1][2]) / w
        return (u, v)

    def grid_to_screen(
        self,
        gx: float,
        gy: float,
        *,
        tile_kind: str | None = None,
        ranged_y_offset_px: float | None = None,
        row_z_offsets: Sequence[tuple[float, float]] = DEFAULT_RANGED_ROW_Z_OFFSETS,
    ) -> Point2D:
        px, py = self._apply(self._h, float(gx), float(gy))
        py += compute_tile_z_offset(
            gy,
            tile_kind,
            row_z_offsets=row_z_offsets,
            ranged_y_offset_px=ranged_y_offset_px,
        )
        return (px, py)

    def grid_to_screen_elevated(
        self,
        gx: float,
        gy: float,
        *,
        tile_kind: str = "RANGED",
        ranged_y_offset_px: float | None = None,
        row_z_offsets: Sequence[tuple[float, float]] = DEFAULT_RANGED_ROW_Z_OFFSETS,
    ) -> Point2D:
        """Project tile `(gx, gy)` with row-tiered elevation z-offset for `wall/RANGED` blocks (0.0 for `road/MELEE`)."""
        return self.grid_to_screen(
            gx,
            gy,
            tile_kind=tile_kind,
            ranged_y_offset_px=ranged_y_offset_px,
            row_z_offsets=row_z_offsets,
        )

    def screen_to_grid(
        self,
        px: float,
        py: float,
        *,
        tile_kind: str | None = None,
        ranged_y_offset_px: float | None = None,
        row_z_offsets: Sequence[tuple[float, float]] = DEFAULT_RANGED_ROW_Z_OFFSETS,
    ) -> Point2D:
        if not is_elevated_ranged_tile(tile_kind):
            return self._apply(self._h_inv, float(px), float(py))
        if ranged_y_offset_px is not None:
            eff_py = float(py) - float(ranged_y_offset_px)
            return self._apply(self._h_inv, float(px), eff_py)

        # Row-tiered exact inversion: test each distinct tier offset for self-consistency
        seen_offs: list[float] = []
        for _, off in row_z_offsets:
            f_off = float(off)
            if f_off not in seen_offs:
                seen_offs.append(f_off)
        consistent: list[tuple[float, Point2D]] = []
        for cand_off in seen_offs:
            gx_c, gy_c = self._apply(self._h_inv, float(px), float(py) - cand_off)
            if compute_tile_z_offset(gy_c, tile_kind, row_z_offsets=row_z_offsets) == cand_off:
                # Prefer candidate closest to an integer grid row when boundary overlaps
                dist_int = abs(gy_c - round(gy_c))
                consistent.append((dist_int, (gx_c, gy_c)))
        if consistent:
            consistent.sort(key=lambda item: item[0])
            return consistent[0][1]

        # Fallback two-pass fixed-point estimate
        _, gy0 = self._apply(self._h_inv, float(px), float(py))
        off0 = compute_tile_z_offset(gy0, tile_kind, row_z_offsets=row_z_offsets)
        return self._apply(self._h_inv, float(px), float(py) - off0)

    def evaluate_checkpoints(
        self,
        checkpoints: Sequence[AnchorPoint | tuple[Point2D, Point2D] | dict[str, Any]],
        *,
        max_error_tiles: float = DEFAULT_MAX_ERROR_TILES,
    ) -> CheckpointEvaluation:
        """评估独立检查点误差，默认强制要求最大投影误差 <= 0.15 格宽。"""
        if type(max_error_tiles) is bool or not isinstance(max_error_tiles, (int, float)) or max_error_tiles <= 0:
            raise ValueError("max_error_tiles 必须为正数。")
        pts = [AnchorPoint.coerce(item) for item in checkpoints]
        if not pts:
            raise ValueError("至少需要 1 个独立检查点。")

        details: list[CheckpointError] = []
        for pt in pts:
            proj_px = self.grid_to_screen(*pt.grid)
            back_grid = self.screen_to_grid(*pt.screen)
            err_px = math.hypot(proj_px[0] - pt.screen[0], proj_px[1] - pt.screen[1])
            err_tiles = math.hypot(back_grid[0] - pt.grid[0], back_grid[1] - pt.grid[1])
            details.append(
                CheckpointError(
                    grid=pt.grid,
                    expected_screen=pt.screen,
                    projected_screen=proj_px,
                    backprojected_grid=back_grid,
                    error_tiles=err_tiles,
                    error_px=err_px,
                    label=pt.label,
                )
            )

        max_err_tiles = max(item.error_tiles for item in details)
        mean_err_tiles = sum(item.error_tiles for item in details) / len(details)
        max_err_px = max(item.error_px for item in details)
        return CheckpointEvaluation(
            passed=max_err_tiles <= float(max_error_tiles),
            max_error_tiles=max_err_tiles,
            mean_error_tiles=mean_err_tiles,
            max_error_px=max_err_px,
            threshold_tiles=float(max_error_tiles),
            per_point=tuple(details),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "matrix": [list(row) for row in self._h],
            "anchors": [a.to_dict() for a in self._anchors],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HomographyMapper:
        mat = data["matrix"]
        anchors = [AnchorPoint.coerce(item) for item in data.get("anchors", ())]
        return cls(
            tuple(tuple(float(v) for v in row) for row in mat),  # type: ignore[arg-type]
            anchors=anchors,
        )


def evaluate_checkpoints(
    mapper: HomographyMapper,
    checkpoints: Sequence[AnchorPoint | tuple[Point2D, Point2D] | dict[str, Any]],
    *,
    max_error_tiles: float = DEFAULT_MAX_ERROR_TILES,
) -> CheckpointEvaluation:
    """模块级独立检查点误差评估入口。"""
    return mapper.evaluate_checkpoints(checkpoints, max_error_tiles=max_error_tiles)


class BoardCalibration:
    """绑定分辨率的关卡棋盘标定集合，支持普通/选中视图及地面/高台分离标定。"""

    def __init__(
        self,
        stage_id: str,
        width: int,
        height: int,
        *,
        stage_name: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if not isinstance(stage_id, str) or not stage_id.strip():
            raise ValueError("stage_id 必须为非空字符串。")
        if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
            raise ValueError("width 和 height 必须为正整数。")
        self.stage_id = stage_id
        self.width = width
        self.height = height
        self._mappers: dict[tuple[str, str], HomographyMapper] = {}
        self._evaluations: dict[tuple[str, str], dict[str, Any]] = {}
        self._checkpoints: dict[tuple[str, str], tuple[AnchorPoint, ...]] = {}
        self.metadata: dict[str, Any] = dict(metadata) if metadata is not None else {}
        if stage_name is not None and isinstance(stage_name, str) and stage_name.strip():
            self.metadata["stage_name"] = stage_name.strip()

    @property
    def resolution(self) -> tuple[int, int]:
        return (self.width, self.height)

    @property
    def stage_name(self) -> str | None:
        raw = self.metadata.get("stage_name")
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
        return None

    @staticmethod
    def _validate_view_layer(view: str, layer: str) -> tuple[str, str]:
        if view not in VALID_VIEWS:
            raise ValueError(f"view 必须为 {sorted(VALID_VIEWS)} 之一，当前为 {view!r}。")
        if layer not in VALID_LAYERS:
            raise ValueError(f"layer 必须为 {sorted(VALID_LAYERS)} 之一，当前为 {layer!r}。")
        return view, layer

    def validate_resolution(self, width: int, height: int) -> None:
        if (width, height) != (self.width, self.height):
            raise ResolutionMismatchError(
                f"分辨率变化，拒绝复用旧标定：标定绑定 {self.width}x{self.height}，"
                f"当前画面为 {width}x{height}。请重新标定。"
            )

    def set_homography(
        self,
        view: str,
        mapper: HomographyMapper,
        *,
        layer: str = "default",
        evaluation: CheckpointEvaluation | None = None,
        checkpoints: Sequence[AnchorPoint] | None = None,
    ) -> None:
        key = self._validate_view_layer(view, layer)
        if not isinstance(mapper, HomographyMapper):
            raise TypeError("mapper 必须为 HomographyMapper 实例。")
        self._mappers[key] = mapper
        if evaluation is not None:
            self._evaluations[key] = evaluation.to_dict()
        if checkpoints is not None:
            self._checkpoints[key] = tuple(AnchorPoint.coerce(pt) for pt in checkpoints)

    def get_checkpoints(
        self,
        view: str,
        *,
        layer: str = "default",
    ) -> tuple[AnchorPoint, ...]:
        """Return stored independent checkpoints for `(view, layer)`, deriving from evaluation if present."""
        key = self._validate_view_layer(view, layer)
        if key in self._checkpoints:
            return self._checkpoints[key]
        eval_obj = self._evaluations.get(key)
        if isinstance(eval_obj, dict) and isinstance(eval_obj.get("per_point"), list):
            pts: list[AnchorPoint] = []
            for item in eval_obj["per_point"]:
                if not isinstance(item, dict):
                    continue
                grid = item.get("grid")
                screen = item.get("expected_screen") or item.get("screen") or item.get("pixel")
                if grid is not None and screen is not None:
                    pts.append(
                        AnchorPoint(
                            grid=(float(grid[0]), float(grid[1])),
                            screen=(float(screen[0]), float(screen[1])),
                            label=str(item.get("label", item.get("name", ""))),
                        )
                    )
            return tuple(pts)
        return ()

    def get_evaluation(
        self,
        view: str,
        *,
        layer: str = "default",
    ) -> dict[str, Any] | None:
        key = self._validate_view_layer(view, layer)
        ev = self._evaluations.get(key)
        return dict(ev) if isinstance(ev, dict) else None

    def fit_view(
        self,
        view: str,
        anchors: Sequence[AnchorPoint | tuple[Point2D, Point2D] | dict[str, Any]],
        *,
        checkpoints: Sequence[AnchorPoint | tuple[Point2D, Point2D] | dict[str, Any]] | None = None,
        layer: str = "default",
        max_error_tiles: float = DEFAULT_MAX_ERROR_TILES,
        require_pass: bool = False,
    ) -> tuple[HomographyMapper, CheckpointEvaluation | None]:
        """拟合指定视图与图层的单应矩阵，可选立即做独立检查点验收。"""
        self._validate_view_layer(view, layer)
        mapper = HomographyMapper.fit(anchors)
        evaluation: CheckpointEvaluation | None = None
        if checkpoints is not None:
            evaluation = mapper.evaluate_checkpoints(checkpoints, max_error_tiles=max_error_tiles)
            if require_pass and not evaluation.passed:
                raise CalibrationError(
                    f"检查点最大误差 {evaluation.max_error_tiles:.4f} 格超过阈值 "
                    f"{evaluation.threshold_tiles:.4f} 格，须重新标定。"
                )
        self.set_homography(
            view,
            mapper,
            layer=layer,
            evaluation=evaluation,
            checkpoints=[AnchorPoint.coerce(c) for c in checkpoints] if checkpoints is not None else None,
        )
        return mapper, evaluation

    def get_homography(
        self,
        view: str,
        *,
        layer: str = "default",
        expected_resolution: tuple[int, int] | None = None,
        fallback_default: bool = True,
    ) -> HomographyMapper:
        self._validate_view_layer(view, layer)
        if expected_resolution is not None:
            self.validate_resolution(expected_resolution[0], expected_resolution[1])
        if (view, layer) in self._mappers:
            return self._mappers[(view, layer)]
        if fallback_default and layer != "default" and (view, "default") in self._mappers:
            return self._mappers[(view, "default")]
        raise KeyError(f"未找到视图 view={view!r}, layer={layer!r} 的标定。")

    def grid_to_screen(
        self,
        gx: float,
        gy: float,
        *,
        view: str = "normal",
        layer: str = "default",
        expected_resolution: tuple[int, int] | None = None,
        tile_kind: str | None = None,
        ranged_y_offset_px: float | None = None,
        row_z_offsets: Sequence[tuple[float, float]] = DEFAULT_RANGED_ROW_Z_OFFSETS,
    ) -> Point2D:
        mapper = self.get_homography(view, layer=layer, expected_resolution=expected_resolution)
        # Only apply elevation z-offset when using ground-plane ("default") homography
        apply_kind = tile_kind if layer in {"default", "ground", "melee"} else None
        return mapper.grid_to_screen(
            gx,
            gy,
            tile_kind=apply_kind,
            ranged_y_offset_px=ranged_y_offset_px,
            row_z_offsets=row_z_offsets,
        )

    def grid_to_screen_elevated(
        self,
        gx: float,
        gy: float,
        *,
        view: str = "normal",
        tile_kind: str = "RANGED",
        ranged_y_offset_px: float | None = None,
        row_z_offsets: Sequence[tuple[float, float]] = DEFAULT_RANGED_ROW_Z_OFFSETS,
        expected_resolution: tuple[int, int] | None = None,
    ) -> Point2D:
        """Project tile `(gx, gy)` onto its raised `wall/RANGED` top-face (row-tiered z-offset; 0.0 for `road/MELEE`)."""
        return self.grid_to_screen(
            gx,
            gy,
            view=view,
            layer="default",
            expected_resolution=expected_resolution,
            tile_kind=tile_kind,
            ranged_y_offset_px=ranged_y_offset_px,
            row_z_offsets=row_z_offsets,
        )

    def screen_to_grid(
        self,
        px: float,
        py: float,
        *,
        view: str = "normal",
        layer: str = "default",
        expected_resolution: tuple[int, int] | None = None,
        tile_kind: str | None = None,
        ranged_y_offset_px: float | None = None,
        row_z_offsets: Sequence[tuple[float, float]] = DEFAULT_RANGED_ROW_Z_OFFSETS,
    ) -> Point2D:
        mapper = self.get_homography(view, layer=layer, expected_resolution=expected_resolution)
        apply_kind = tile_kind if layer in {"default", "ground", "melee"} else None
        return mapper.screen_to_grid(
            px,
            py,
            tile_kind=apply_kind,
            ranged_y_offset_px=ranged_y_offset_px,
            row_z_offsets=row_z_offsets,
        )

    def evaluate_checkpoints(
        self,
        view: str,
        checkpoints: Sequence[AnchorPoint | tuple[Point2D, Point2D] | dict[str, Any]],
        *,
        layer: str = "default",
        max_error_tiles: float = DEFAULT_MAX_ERROR_TILES,
        expected_resolution: tuple[int, int] | None = None,
    ) -> CheckpointEvaluation:
        mapper = self.get_homography(view, layer=layer, expected_resolution=expected_resolution)
        evaluation = mapper.evaluate_checkpoints(checkpoints, max_error_tiles=max_error_tiles)
        self._evaluations[(view, layer)] = evaluation.to_dict()
        return evaluation

    def to_dict(self) -> dict[str, Any]:
        views: dict[str, dict[str, Any]] = {}
        for (view, layer), mapper in sorted(self._mappers.items()):
            entry = mapper.to_dict()
            if (view, layer) in self._evaluations:
                entry["evaluation"] = self._evaluations[(view, layer)]
            views.setdefault(view, {})[layer] = entry
        out: dict[str, Any] = {
            "stage_id": self.stage_id,
            "width": self.width,
            "height": self.height,
            "views": views,
        }
        if self.metadata:
            out["metadata"] = dict(self.metadata)
        return out
