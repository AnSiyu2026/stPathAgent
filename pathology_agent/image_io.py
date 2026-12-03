from __future__ import annotations

from pathlib import Path


PNG_TEXT_CHUNK_LIMIT = 256 * 1024 * 1024
PNG_TEXT_MEMORY_LIMIT = 512 * 1024 * 1024


def open_rgb_image(path: str | Path):
    try:
        from PIL import Image
    except ImportError:
        raise

    try:
        return Image.open(path).convert("RGB")
    except ValueError as exc:
        if not _is_png_text_chunk_limit_error(exc):
            raise
        _raise_png_text_limits()
        return Image.open(path).convert("RGB")


def _is_png_text_chunk_limit_error(exc: ValueError) -> bool:
    message = str(exc)
    return "PngImagePlugin.MAX_TEXT_CHUNK" in message or "Decompressed data too large" in message


def _raise_png_text_limits() -> None:
    from PIL import PngImagePlugin

    PngImagePlugin.MAX_TEXT_CHUNK = max(PngImagePlugin.MAX_TEXT_CHUNK, PNG_TEXT_CHUNK_LIMIT)
    PngImagePlugin.MAX_TEXT_MEMORY = max(PngImagePlugin.MAX_TEXT_MEMORY, PNG_TEXT_MEMORY_LIMIT)
