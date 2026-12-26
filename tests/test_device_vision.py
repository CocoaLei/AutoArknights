import struct
import unittest
import zlib

from blackflow.vision_pipeline import (
    Rect, PngDecodeError, encode_png_rgb, encode_png_rgba, decode_png,
)


def _make_canvas_rgba(
    width: int,
    height: int,
    bg: tuple[int, int, int, int] = (20, 20, 20, 255),
    blocks: list[tuple[Rect, tuple[int, int, int, int]]] | None = None,
) -> bytes:
    buf = bytearray(width * height * 4)
    for i in range(0, len(buf), 4):
        buf[i : i + 4] = bytes(bg)
    for rect, color in blocks or []:
        c_bytes = bytes(color)
        for y in range(rect.y, rect.bottom):
            row_start = y * width * 4
            for x in range(rect.x, rect.right):
                idx = row_start + x * 4
                buf[idx : idx + 4] = c_bytes
    return bytes(buf)


class TestVisionPipeline(unittest.TestCase):
    def test_png_channel_expansion_across_rows(self) -> None:
        def chunk(kind, data):
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

        for color, channels in ((0, 1), (2, 3), (4, 2)):
            with self.subTest(color=color):
                rows = [bytes(range(i, i + 3 * channels)) for i in (0, 240)]
                header = struct.pack(">IIBBBBB", 3, 2, 8, color, 0, 0, 0)
                raw = b"".join(b"\0" + row for row in rows)
                png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                       + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
                expected = bytearray()
                for row in rows:
                    for i in range(0, len(row), channels):
                        expected.extend(row[i:i + 3] if color == 2 else row[i:i + 1] * 3)
                        expected.append(row[i + 1] if color == 4 else 255)
                self.assertEqual(decode_png(png).rgba, bytes(expected))

    def test_lossless_png_roundtrip_and_filters(self) -> None:
        width, height = 16, 12
        rgba = _make_canvas_rgba(
            width,
            height,
            bg=(10, 40, 80, 255),
            blocks=[(Rect(2, 2, 6, 4), (200, 120, 30, 255))],
        )
        png_rgba = encode_png_rgba(width, height, rgba)
        decoded = decode_png(png_rgba)
        self.assertEqual(decoded.size, (width, height))
        self.assertEqual(decoded.get_pixel(0, 0), (10, 40, 80, 255))
        self.assertEqual(decoded.get_pixel(3, 3), (200, 120, 30, 255))

        # RGB encoding round-trip.
        rgb = bytearray()
        for i in range(0, len(rgba), 4):
            rgb.extend(rgba[i : i + 3])
        decoded_rgb = decode_png(encode_png_rgb(width, height, bytes(rgb)))
        self.assertEqual(decoded_rgb.get_pixel(3, 3), (200, 120, 30, 255))

        # Verify all 5 PNG filter types (None=0, Sub=1, Up=2, Avg=3, Paeth=4) decode properly.
        row_pixels = bytes([10, 20, 30, 40, 50, 60, 70, 80, 90])  # 3 RGB pixels
        # Build a 5-row RGB image using filters 0, 1, 2, 3, 4 on identical simple rows.
        scanlines = bytearray()
        # Row 0 (filter 0): [10,20,30, 40,50,60, 70,80,90]
        scanlines.append(0)
        scanlines.extend(row_pixels)
        # Row 1 (filter 1 Sub): diffs from left pixel (bpp=3) -> same row_pixels
        scanlines.append(1)
        scanlines.extend([10, 20, 30, 30, 30, 30, 30, 30, 30])
        # Row 2 (filter 2 Up): diffs from row 1 -> all zeros -> same row_pixels
        scanlines.append(2)
        scanlines.extend([0] * 9)
        # Row 3 (filter 3 Average): target all zeros? No, reconstruct exact bytes:
        # Target row 3 = [20, 40, 60, 80, 100, 120, 140, 160, 180]
        target3 = [20, 40, 60, 80, 100, 120, 140, 160, 180]
        scanlines.append(3)
        for i in range(9):
            left = target3[i - 3] if i >= 3 else 0
            up = row_pixels[i]
            scanlines.append((target3[i] - ((left + up) >> 1)) & 0xFF)
        # Row 4 (filter 4 Paeth): target same as target3
        scanlines.append(4)
        for i in range(9):
            a = target3[i - 3] if i >= 3 else 0
            b = target3[i]
            c = target3[i - 3] if i >= 3 else 0
            p = a + b - c
            pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
            pred = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
            scanlines.append((target3[i] - pred) & 0xFF)

        def chunk(kind: bytes, payload: bytes) -> bytes:
            crc = zlib.crc32(kind + payload) & 0xFFFFFFFF
            return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", crc)

        ihdr = struct.pack(">IIBBBBB", 3, 5, 8, 2, 0, 0, 0)
        filtered_png = (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(bytes(scanlines)))
            + chunk(b"IEND", b"")
        )
        dec_f = decode_png(filtered_png)
        self.assertEqual(dec_f.get_pixel(2, 0), (70, 80, 90, 255))
        self.assertEqual(dec_f.get_pixel(2, 1), (70, 80, 90, 255))
        self.assertEqual(dec_f.get_pixel(2, 2), (70, 80, 90, 255))
        self.assertEqual(dec_f.get_pixel(2, 3), (140, 160, 180, 255))
        self.assertEqual(dec_f.get_pixel(2, 4), (140, 160, 180, 255))

        # Corrupt CRC must raise PngDecodeError.
        corrupted = bytearray(png_rgba)
        corrupted[16] ^= 0xFF
        with self.assertRaises(PngDecodeError):
            decode_png(bytes(corrupted))
