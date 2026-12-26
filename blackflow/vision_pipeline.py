"""AutoArknights offline PNG codec."""
from __future__ import annotations

from dataclasses import dataclass
import struct
import zlib


_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class VisionPipelineError(Exception):
    """Base error for offline vision pipeline and PNG processing."""


class PngDecodeError(VisionPipelineError):
    """Raised when PNG bytes are malformed, truncated, fail CRC, or use an unsupported mode."""


@dataclass(frozen=True)
class Rect:
    """Pixel-space bounding box `(x, y, width, height)` with top-left origin."""

    x: int
    y: int
    width: int
    height: int

    def __post_init__(self) -> None:
        for name, val in (
            ("x", self.x),
            ("y", self.y),
            ("width", self.width),
            ("height", self.height),
        ):
            if type(val) is not int:
                raise VisionPipelineError(f"Rect.{name} 必须为整数。")
        if self.x < 0 or self.y < 0 or self.width <= 0 or self.height <= 0:
            raise VisionPipelineError(
                f"无效 ROI 矩形：x={self.x}, y={self.y}, width={self.width}, height={self.height}"
            )

    @property
    def right(self) -> int:
        return self.x + self.width

    @property
    def bottom(self) -> int:
        return self.y + self.height


@dataclass(frozen=True)
class DecodedPngImage:
    """Decoded 8-bit lossless RGBA image stored in memory."""

    width: int
    height: int
    rgba: bytes
    source_color_type: int = 6
    bit_depth: int = 8

    def __post_init__(self) -> None:
        expected = self.width * self.height * 4
        if len(self.rgba) != expected:
            raise PngDecodeError(
                f"RGBA 缓冲区长度不匹配：期望 {expected} 字节，实际 {len(self.rgba)} 字节。"
            )

    @property
    def size(self) -> tuple[int, int]:
        return (self.width, self.height)

    def get_pixel(self, x: int, y: int) -> tuple[int, int, int, int]:
        if not (0 <= x < self.width and 0 <= y < self.height):
            raise VisionPipelineError(f"像素坐标越界：({x}, {y}) 超出 {self.width}x{self.height}。")
        idx = (y * self.width + x) * 4
        return (
            self.rgba[idx],
            self.rgba[idx + 1],
            self.rgba[idx + 2],
            self.rgba[idx + 3],
        )

    def crop(self, rect: Rect) -> DecodedPngImage:
        if rect.right > self.width or rect.bottom > self.height:
            raise VisionPipelineError(
                f"ROI {rect} 超出图像边界 {self.width}x{self.height}。"
            )
        stride = self.width * 4
        row_bytes = rect.width * 4
        out = bytearray(rect.width * rect.height * 4)
        dst_pos = 0
        for row in range(rect.y, rect.bottom):
            src_start = row * stride + rect.x * 4
            out[dst_pos : dst_pos + row_bytes] = self.rgba[src_start : src_start + row_bytes]
            dst_pos += row_bytes
        return DecodedPngImage(
            width=rect.width,
            height=rect.height,
            rgba=bytes(out),
            source_color_type=self.source_color_type,
            bit_depth=self.bit_depth,
        )

    def mean_rgb(self) -> tuple[float, float, float]:
        pixels = self.width * self.height
        mv = memoryview(self.rgba)
        r_sum = sum(mv[0::4])
        g_sum = sum(mv[1::4])
        b_sum = sum(mv[2::4])
        return (r_sum / pixels, g_sum / pixels, b_sum / pixels)


def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _unfilter_scanlines(raw: bytes, width: int, height: int, bpp: int) -> bytes:
    row_len = width * bpp
    expected = height * (1 + row_len)
    if len(raw) != expected:
        raise PngDecodeError(
            f"解压后的 PNG 扫描线长度不匹配：期望 {expected}，实际 {len(raw)}。"
        )
    out = bytearray(height * row_len)
    pos = 0
    for row in range(height):
        ftype = raw[pos]
        pos += 1
        row_start = row * row_len
        prev_start = (row - 1) * row_len
        if ftype == 0:  # None
            out[row_start : row_start + row_len] = raw[pos : pos + row_len]
        elif ftype == 1:  # Sub
            for i in range(row_len):
                left = out[row_start + i - bpp] if i >= bpp else 0
                out[row_start + i] = (raw[pos + i] + left) & 0xFF
        elif ftype == 2:  # Up
            for i in range(row_len):
                up = out[prev_start + i] if row > 0 else 0
                out[row_start + i] = (raw[pos + i] + up) & 0xFF
        elif ftype == 3:  # Average
            for i in range(row_len):
                left = out[row_start + i - bpp] if i >= bpp else 0
                up = out[prev_start + i] if row > 0 else 0
                out[row_start + i] = (raw[pos + i] + ((left + up) >> 1)) & 0xFF
        elif ftype == 4:  # Paeth
            for i in range(row_len):
                left = out[row_start + i - bpp] if i >= bpp else 0
                up = out[prev_start + i] if row > 0 else 0
                up_left = out[prev_start + i - bpp] if (row > 0 and i >= bpp) else 0
                out[row_start + i] = (raw[pos + i] + _paeth_predictor(left, up, up_left)) & 0xFF
        else:
            raise PngDecodeError(f"未知 PNG 滤波器类型：{ftype}。")
        pos += row_len
    return bytes(out)


def decode_png(data: bytes) -> DecodedPngImage:
    """Decode an 8-bit non-interlaced lossless PNG byte buffer into RGBA pixels."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise PngDecodeError("PNG 输入必须为字节序列。")
    buf = bytes(data)
    if not buf.startswith(_PNG_SIGNATURE):
        raise PngDecodeError("缺少有效 PNG 文件头签名。")

    view = memoryview(buf)
    pos = 8
    width = height = bit_depth = color_type = 0
    saw_ihdr = False
    saw_iend = False
    idat_parts: list[bytes] = []
    palette: bytes | None = None
    trns: bytes | None = None

    while pos + 12 <= len(buf):
        length, kind = struct.unpack_from(">I4s", buf, pos)
        data_start = pos + 8
        data_end = data_start + length
        if data_end + 4 > len(buf):
            raise PngDecodeError("PNG 数据块长度越界或截断。")
        expected_crc = struct.unpack_from(">I", buf, data_end)[0]
        actual_crc = zlib.crc32(view[pos + 4 : data_end]) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise PngDecodeError(f"PNG 块 {kind!r} CRC 校验失败。")

        chunk_data = buf[data_start:data_end]
        if not saw_ihdr:
            if kind != b"IHDR" or length != 13:
                raise PngDecodeError("PNG 首个数据块必须为 13 字节 IHDR。")
            width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(
                ">IIBBBBB", chunk_data
            )
            if not (0 < width < 2**31 and 0 < height < 2**31):
                raise PngDecodeError("PNG 图像尺寸无效。")
            if comp != 0 or filt != 0:
                raise PngDecodeError("不支持的 PNG 压缩或滤波方法。")
            if interlace != 0:
                raise PngDecodeError("轻量解码器暂不支持隔行扫描 PNG。")
            if bit_depth != 8:
                raise PngDecodeError(f"仅支持 8 位深度 PNG，收到 {bit_depth}。")
            if color_type not in (0, 2, 3, 4, 6):
                raise PngDecodeError(f"不支持的 PNG 颜色类型：{color_type}。")
            saw_ihdr = True
        elif kind == b"IHDR":
            raise PngDecodeError("PNG 重复出现 IHDR。")
        elif kind == b"PLTE":
            if length == 0 or length % 3 != 0:
                raise PngDecodeError("PNG PLTE 调色板长度无效。")
            palette = chunk_data
        elif kind == b"tRNS":
            trns = chunk_data
        elif kind == b"IDAT":
            idat_parts.append(chunk_data)
        elif kind == b"IEND":
            if length != 0 or data_end + 4 != len(buf):
                raise PngDecodeError("PNG IEND 块格式无效或存在尾随垃圾字节。")
            saw_iend = True
            break
        pos = data_end + 4

    if not saw_ihdr or not saw_iend or not idat_parts:
        raise PngDecodeError("PNG 缺少完整的 IHDR、IDAT 或 IEND。")

    try:
        raw = zlib.decompress(b"".join(idat_parts))
    except zlib.error as exc:
        raise PngDecodeError(f"PNG IDAT 解压失败：{exc}") from exc

    bpp_map = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
    bpp = bpp_map[color_type]
    pixels_raw = _unfilter_scanlines(raw, width, height, bpp)
    total_pixels = width * height

    if color_type == 6:
        rgba = pixels_raw
    elif color_type == 2:
        out = bytearray(total_pixels * 4)
        for i in range(total_pixels):
            s = i * 3
            d = i * 4
            out[d] = pixels_raw[s]
            out[d + 1] = pixels_raw[s + 1]
            out[d + 2] = pixels_raw[s + 2]
            out[d + 3] = 255
        rgba = bytes(out)
    elif color_type == 0:
        out = bytearray(total_pixels * 4)
        for i in range(total_pixels):
            g = pixels_raw[i]
            d = i * 4
            out[d] = g
            out[d + 1] = g
            out[d + 2] = g
            out[d + 3] = 255
        rgba = bytes(out)
    elif color_type == 4:
        out = bytearray(total_pixels * 4)
        for i in range(total_pixels):
            g = pixels_raw[i * 2]
            a = pixels_raw[i * 2 + 1]
            d = i * 4
            out[d] = g
            out[d + 1] = g
            out[d + 2] = g
            out[d + 3] = a
        rgba = bytes(out)
    else:  # color_type == 3 (indexed palette)
        if palette is None:
            raise PngDecodeError("索引色 PNG 缺少 PLTE 块。")
        palette_entries = len(palette) // 3
        out = bytearray(total_pixels * 4)
        for i in range(total_pixels):
            idx = pixels_raw[i]
            if idx >= palette_entries:
                raise PngDecodeError("索引色像素超出 PLTE 调色板范围。")
            d = i * 4
            p = idx * 3
            out[d] = palette[p]
            out[d + 1] = palette[p + 1]
            out[d + 2] = palette[p + 2]
            out[d + 3] = trns[idx] if (trns is not None and idx < len(trns)) else 255
        rgba = bytes(out)

    return DecodedPngImage(
        width=width,
        height=height,
        rgba=rgba,
        source_color_type=color_type,
        bit_depth=bit_depth,
    )


def _make_png_chunk(kind: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(kind + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", crc)


def encode_png_rgba(width: int, height: int, rgba: bytes) -> bytes:
    """Encode an 8-bit RGBA buffer into standard lossless PNG bytes."""
    if width <= 0 or height <= 0:
        raise VisionPipelineError("PNG 宽高必须为正整数。")
    if len(rgba) != width * height * 4:
        raise VisionPipelineError("RGBA 字节长度与尺寸不匹配。")
    stride = width * 4
    scanlines = bytearray()
    for row in range(height):
        scanlines.append(0)  # Filter type 0 (None)
        start = row * stride
        scanlines.extend(rgba[start : start + stride])
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(scanlines), level=6)
    return (
        _PNG_SIGNATURE
        + _make_png_chunk(b"IHDR", ihdr)
        + _make_png_chunk(b"IDAT", idat)
        + _make_png_chunk(b"IEND", b"")
    )


def encode_png_rgb(width: int, height: int, rgb: bytes) -> bytes:
    """Encode an 8-bit RGB buffer into standard lossless PNG bytes."""
    if width <= 0 or height <= 0:
        raise VisionPipelineError("PNG 宽高必须为正整数。")
    if len(rgb) != width * height * 3:
        raise VisionPipelineError("RGB 字节长度与尺寸不匹配。")
    stride = width * 3
    scanlines = bytearray()
    for row in range(height):
        scanlines.append(0)
        start = row * stride
        scanlines.extend(rgb[start : start + stride])
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(scanlines), level=6)
    return (
        _PNG_SIGNATURE
        + _make_png_chunk(b"IHDR", ihdr)
        + _make_png_chunk(b"IDAT", idat)
        + _make_png_chunk(b"IEND", b"")
    )
