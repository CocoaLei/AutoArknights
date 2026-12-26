"""只读解析 BlackFlow-Atlas.html 与校验 ro6-<id>-draft.json 草案格式。"""

from __future__ import annotations

from dataclasses import dataclass
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from typing import Any, Sequence


INITIAL_VERIFICATION_STAGE_IDS: tuple[str, ...] = (
    "1-1",
    "1-2",
    "1-3",
    "1-4",
    "b-1",
    "b-2",
    "b-3",
    "b-4",
)

VALID_DIRECTIONS: frozenset[str] = frozenset(
    {"上", "右", "下", "左", "无", "UP", "RIGHT", "DOWN", "LEFT", "NONE"}
)
VALID_ALLOW_KINDS: frozenset[str] = frozenset({"MELEE", "RANGED", "ALL"})
VALID_STATUSES: frozenset[str] = frozenset({"unverified", "verified"})


class DraftValidationError(ValueError):
    """部署草案格式或内容不合法。"""


class UnverifiedDraftError(DraftValidationError):
    """严格模式下拒绝将未验证草案（status='unverified'）当作实机脚本加载。"""


@dataclass(frozen=True)
class StageSpec:
    """从 BlackFlow-Atlas.html 解析出的单关地形与元信息。"""

    stage_id: str
    name: str
    source_blob: str
    width: int
    height: int
    initial_dp: int
    deploy_limit: int
    route_count: int
    grid: tuple[tuple[int, ...], ...]
    tiles: tuple[str, ...]

    def in_bounds(self, x: int, y: int) -> bool:
        return type(x) is int and type(y) is int and 0 <= x < self.width and 0 <= y < self.height

    def tile_at(self, x: int, y: int) -> tuple[str, str]:
        if not self.in_bounds(x, y):
            raise IndexError(f"坐标 ({x}, {y}) 超出关卡 {self.stage_id} 尺寸 {self.width}x{self.height}。")
        tile_idx = self.grid[y][x]
        raw = self.tiles[tile_idx]
        key, allow = raw.split("/", 1)
        return key, allow

    def is_deployable(self, x: int, y: int) -> bool:
        _, allow = self.tile_at(x, y)
        return allow != "NONE"

    def summary_dict(self) -> dict[str, Any]:
        return {
            "id": self.stage_id,
            "name": self.name,
            "width": self.width,
            "height": self.height,
            "initial_dp": self.initial_dp,
            "deploy_limit": self.deploy_limit,
            "route_count": self.route_count,
            "source_blob": self.source_blob,
        }


@dataclass(frozen=True)
class PlacementEntry:
    """草案中的单条干员站位标注。"""

    x: int
    y: int
    dir: str
    role: str
    allow: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "x": self.x,
            "y": self.y,
            "dir": self.dir,
            "role": self.role,
        }
        if self.allow is not None:
            data["allow"] = self.allow
        return data


@dataclass(frozen=True)
class StageDraft:
    """校验后的 ro6-<id>-draft.json 结构。"""

    stage: str
    stage_id: str
    status: str
    placements: tuple[PlacementEntry, ...]
    source_blob: str | None = None
    coordinates: str = "top-left x right y down; zero based"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "stage": self.stage,
            "id": self.stage_id,
        }
        if self.source_blob is not None:
            out["source_blob"] = self.source_blob
        out["coordinates"] = self.coordinates
        out["status"] = self.status
        out["placements"] = [p.to_dict() for p in self.placements]
        return out


class _AtlasScriptExtractor(HTMLParser):
    """只读提取 <script id="src" type="application/json"> 内容。"""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self._in_src = False
        self._chunks: list[str] = []
        self.found = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "script":
            return
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if attr_map.get("id") == "src" and "json" in attr_map.get("type", "").lower():
            self._in_src = True
            self.found = True

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "script" and self._in_src:
            self._in_src = False

    def handle_data(self, data: str) -> None:
        if self._in_src:
            self._chunks.append(data)

    def json_text(self) -> str:
        return "".join(self._chunks).strip()


class AtlasCatalog:
    """从 BlackFlow-Atlas.html 只读加载的关卡目录。"""

    def __init__(
        self,
        stages: Sequence[StageSpec],
        tiles: Sequence[str],
        candidate_anchors: dict[str, list[tuple[int, int, str, str]]] | None = None,
    ) -> None:
        self.tiles: tuple[str, ...] = tuple(tiles)
        self._ordered: tuple[StageSpec, ...] = tuple(stages)
        self.stages: dict[str, StageSpec] = {spec.stage_id: spec for spec in self._ordered}
        self._candidate_anchors: dict[str, list[tuple[int, int, str, str]]] = (
            dict(candidate_anchors) if candidate_anchors else {}
        )

    @classmethod
    def from_html(cls, html_path: Path | str) -> AtlasCatalog:
        path = Path(html_path)
        text = path.read_text(encoding="utf-8")
        parser = _AtlasScriptExtractor()
        parser.feed(text)
        parser.close()
        if not parser.found:
            raise DraftValidationError(f"在 {path} 中未找到 <script id=\"src\" type=\"application/json\">。")
        try:
            raw = json.loads(parser.json_text())
        except ValueError as exc:
            raise DraftValidationError(f"无法解析图册内联 JSON：{exc}") from exc

        if not isinstance(raw, dict) or not isinstance(raw.get("tiles"), list) or not isinstance(raw.get("ms"), list):
            raise DraftValidationError("图册内联 JSON 缺少 tiles 或 ms 字段。")

        tiles = tuple(str(t) for t in raw["tiles"])
        specs: list[StageSpec] = []
        for item in raw["ms"]:
            grid_raw = item["g"]
            height = len(grid_raw)
            width = len(grid_raw[0]) if height else 0
            if height <= 0 or width <= 0 or any(len(row) != width for row in grid_raw):
                raise DraftValidationError(f"关卡 {item.get('id')} 地形矩阵尺寸异常。")
            specs.append(
                StageSpec(
                    stage_id=str(item["id"]),
                    name=str(item["name"]),
                    source_blob=str(item["sha"]),
                    width=width,
                    height=height,
                    initial_dp=int(item["dp"]),
                    deploy_limit=int(item["limit"]),
                    route_count=len(item["rs"]),
                    grid=tuple(tuple(int(v) for v in row) for row in grid_raw),
                    tiles=tiles,
                )
            )

        candidate_anchors: dict[str, list[tuple[int, int, str, str]]] = {}
        anchor_match = re.search(r"const\s+anchors\s*=\s*(\{.*?\});", text)
        if anchor_match:
            try:
                parsed_anchors = json.loads(anchor_match.group(1))
                if isinstance(parsed_anchors, dict):
                    for sid, entries in parsed_anchors.items():
                        candidate_anchors[str(sid)] = [
                            (int(x), int(y), str(d), str(role)) for x, y, d, role in entries
                        ]
            except (ValueError, TypeError):
                candidate_anchors = {}

        return cls(stages=specs, tiles=tiles, candidate_anchors=candidate_anchors)

    def list_stages(self) -> list[StageSpec]:
        return list(self._ordered)

    def get_stage(self, stage_id: str) -> StageSpec:
        if stage_id not in self.stages:
            raise KeyError(f"图册中不存在关卡 ID：{stage_id!r}")
        return self.stages[stage_id]

    def initial_verification_stages(self) -> list[StageSpec]:
        """返回设计文档第 5 节指定的 8 张首批验证图。"""
        return [self.get_stage(sid) for sid in INITIAL_VERIFICATION_STAGE_IDS]

    def candidate_draft(self, stage_id: str) -> StageDraft:
        """为存在候选站位的关卡构造 status='unverified' 的未验证草案。"""
        spec = self.get_stage(stage_id)
        raw_anchors = self._candidate_anchors.get(stage_id)
        if not raw_anchors:
            raise DraftValidationError(f"关卡 {stage_id} 在图册中未预置候选站位。")
        placements = tuple(
            PlacementEntry(x=x, y=y, dir=direction, role=role, allow=spec.tile_at(x, y)[1])
            for x, y, direction, role in raw_anchors
        )
        return StageDraft(
            stage=spec.name,
            stage_id=spec.stage_id,
            status="unverified",
            placements=placements,
            source_blob=spec.source_blob,
        )


def validate_draft(
    data: dict[str, Any],
    catalog: AtlasCatalog | None = None,
    *,
    strict: bool = False,
    filename: str | None = None,
) -> StageDraft:
    """校验 ro6-<id>-draft.json 字典结构；strict=True 时拒绝未验证草案。"""
    if not isinstance(data, dict):
        raise DraftValidationError("草案根节点必须为 JSON 对象。")

    stage_id = data.get("id")
    if not isinstance(stage_id, str) or not stage_id.strip():
        raise DraftValidationError("草案缺少有效的关卡 id。")

    stage_name = data.get("stage")
    if not isinstance(stage_name, str) or not stage_name.strip():
        raise DraftValidationError("草案缺少有效的关卡名称 stage。")

    if filename is not None:
        m = re.fullmatch(r"ro6-(.+)-draft\.json", filename)
        if m and m.group(1) != stage_id:
            raise DraftValidationError(
                f"文件名 {filename} 与草案 id={stage_id!r} 不一致。"
            )

    if "status" not in data or not isinstance(data["status"], str) or not data["status"].strip():
        raise DraftValidationError("草案必须显式包含非空 status 字段。")
    status = data["status"].strip()
    if status not in VALID_STATUSES:
        raise DraftValidationError(
            f"草案 status={status!r} 非法，仅允许 {sorted(VALID_STATUSES)}。"
        )
    if strict and status == "unverified":
        raise UnverifiedDraftError(
            f"严格模式拒绝加载未验证草案（id={stage_id}, status='unverified'），请完成实机校准后再升级状态。"
        )

    spec: StageSpec | None = None
    if catalog is not None:
        if stage_id not in catalog.stages:
            raise DraftValidationError(f"未知关卡 id={stage_id!r}，不在图册 43 张关卡列表中。")
        spec = catalog.stages[stage_id]
        if stage_name != spec.name:
            raise DraftValidationError(
                f"草案关卡名 stage={stage_name!r} 与图册名称 {spec.name!r} 不一致。"
            )
        source_blob = data.get("source_blob")
        if source_blob is not None:
            if not isinstance(source_blob, str) or source_blob != spec.source_blob:
                raise DraftValidationError(
                    f"草案 source_blob={source_blob!r} 与图册快照 {spec.source_blob!r} 不一致。"
                )

    raw_placements = data.get("placements")
    if not isinstance(raw_placements, list) or len(raw_placements) == 0:
        raise DraftValidationError("草案 placements 必须为非空列表。")

    seen_coords: set[tuple[int, int]] = set()
    parsed: list[PlacementEntry] = []
    for idx, entry in enumerate(raw_placements):
        if not isinstance(entry, dict):
            raise DraftValidationError(f"placements[{idx}] 必须为对象。")
        x = entry.get("x")
        y = entry.get("y")
        if type(x) is not int or type(y) is not int:
            raise DraftValidationError(f"placements[{idx}] 坐标 x/y 必须为整数。")
        if x < 0 or y < 0:
            raise DraftValidationError(f"placements[{idx}] 坐标 ({x}, {y}) 不能为负数。")
        if (x, y) in seen_coords:
            raise DraftValidationError(f"placements[{idx}] 存在重复坐标 ({x}, {y})。")
        seen_coords.add((x, y))

        direction = entry.get("dir")
        if not isinstance(direction, str) or direction not in VALID_DIRECTIONS:
            raise DraftValidationError(
                f"placements[{idx}] 朝向 dir={direction!r} 非法，允许值：{sorted(VALID_DIRECTIONS)}。"
            )

        role = entry.get("role")
        if not isinstance(role, str) or not role.strip():
            raise DraftValidationError(f"placements[{idx}] 缺少非空 role 职责/干员说明。")

        allow = entry.get("allow")
        if allow is not None and (not isinstance(allow, str) or allow not in VALID_ALLOW_KINDS):
            raise DraftValidationError(f"placements[{idx}] 部署类型 allow={allow!r} 非法。")

        if spec is not None:
            if not spec.in_bounds(x, y):
                raise DraftValidationError(
                    f"placements[{idx}] 坐标 ({x}, {y}) 超出关卡 {stage_id} 图幅 {spec.width}x{spec.height}。"
                )
            tile_key, tile_allow = spec.tile_at(x, y)
            if tile_allow == "NONE":
                raise DraftValidationError(
                    f"placements[{idx}] 坐标 ({x}, {y}) 为不可部署地形 tile_{tile_key}。"
                )
            if allow is not None and allow != tile_allow:
                raise DraftValidationError(
                    f"placements[{idx}] 坐标 ({x}, {y}) allow={allow!r} 与图册地形 {tile_allow!r} 冲突。"
                )
            allow = tile_allow

        parsed.append(PlacementEntry(x=x, y=y, dir=direction, role=role.strip(), allow=allow))

    return StageDraft(
        stage=stage_name,
        stage_id=stage_id,
        status=status,
        placements=tuple(parsed),
        source_blob=data.get("source_blob"),
        coordinates=str(data.get("coordinates", "top-left x right y down; zero based")),
    )


def load_draft(
    path: Path | str,
    catalog: AtlasCatalog | None = None,
    *,
    strict: bool = False,
    check_filename: bool = True,
) -> StageDraft:
    """从 JSON 文件读取并校验部署草案。"""
    draft_path = Path(path)
    try:
        data = json.loads(draft_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise DraftValidationError(f"无法读取草案文件 {draft_path}：{exc}") from exc
    return validate_draft(
        data,
        catalog=catalog,
        strict=strict,
        filename=draft_path.name if check_filename else None,
    )
