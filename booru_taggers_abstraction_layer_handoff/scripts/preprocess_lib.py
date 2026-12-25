# preprocess_lib.py — PIL/numpy-only preprocessing helpers for the tagger probe harness.
#
# No torch / torchvision / dghs-imgutils imports. Implements the subset of
# `imgutils.preprocess` (dghs-imgutils 0.19) used by the animetimm
# `preprocess.json` files, plus small helpers for the SmilingWolf WD v3 path.
#
# imgutils semantics mirrored here (verified against the 0.19 source):
#   pad_to_size   size = [W, H]; preserve aspect ratio, resize to fit (round),
#                 then center-paste on a background canvas.
#   resize        size = int  -> shortest side becomes `size` (aspect kept,
#                                int truncation);
#                 size = [H, W] -> exact (h, w); honours max_size + antialias.
#   center_crop   size = [H, W]; pads with black (0,0,0) if the image is smaller.
#   maybe_to_tensor / to_tensor : PIL -> np.float32 CHW in [0,1] (/255).
#   normalize     (x - mean) / std per channel on CHW arrays.
#   convert_rgb   flatten alpha on background colour (default white).
#   rescale       array * rescale_factor.
#
# Unknown ops are recorded in pipeline.unknown_ops and skipped.

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageColor

_INTERP = {
    "nearest": Image.NEAREST,
    "bilinear": Image.BILINEAR,
    "bicubic": Image.BICUBIC,
    "box": Image.BOX,
    "hamming": Image.HAMMING,
    "lanczos": Image.LANCZOS,
}


def _interp(value):
    """Map an interpolation name or PIL code to a PIL resample filter."""
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        key = value.lower()
        if key in _INTERP:
            return _INTERP[key]
    raise ValueError(f"unknown interpolation: {value!r}")


def parse_color(color, default=(255, 255, 255)):
    """Convert a colour spec (name, int, RGB/RGBA tuple) to an RGB tuple."""
    if color is None:
        return tuple(default)
    if isinstance(color, str):
        return tuple(ImageColor.getrgb(color))
    if isinstance(color, int):
        return (color, color, color)
    if isinstance(color, (list, tuple)):
        if len(color) >= 3:
            return tuple(int(c) for c in color[:3])
    raise TypeError(f"unsupported colour spec: {color!r}")


def load_rgb(path) -> Image.Image:
    """Open an image file, flatten alpha onto white, return an RGB PIL image."""
    im = Image.open(path)
    im.load()
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[-1])
        return bg
    if im.mode != "RGB":
        return im.convert("RGB")
    return im


def pad_to_square(img: Image.Image, color=(255, 255, 255)) -> Image.Image:
    """Center-pad an image to a square canvas of max(w, h) with `color`."""
    w, h = img.size
    m = max(w, h)
    if w == h:
        return img
    if img.mode == "RGBA":
        fill = parse_color(color) + (255,)
    else:
        fill = parse_color(color)
    canvas = Image.new(img.mode, (m, m), fill)
    canvas.paste(img, ((m - w) // 2, (m - h) // 2))
    return canvas


def letterbox_to_size(img: Image.Image, size_hw, interpolation="bilinear", color=(255, 255, 255)) -> Image.Image:
    """imgutils `pad_to_size`: keep aspect ratio, resize to fit, center-pad.

    :param size_hw: target (H, W) (int -> square). NOTE: the preprocess.json
        `size` field is [W, H] (imgutils convention); parse_preprocess_json()
        converts it before calling this function.
    """
    if isinstance(size_hw, int):
        size_hw = (size_hw, size_hw)
    target_h, target_w = int(size_hw[0]), int(size_hw[1])
    w, h = img.size
    ratio = min(target_w / w, target_h / h)
    new_w, new_h = round(w * ratio), round(h * ratio)
    resized = img.resize((new_w, new_h), _interp(interpolation))
    if img.mode == "RGBA":
        fill = parse_color(color) + (255,)
    else:
        fill = parse_color(color)
    canvas = Image.new(img.mode, (target_w, target_h), fill)
    canvas.paste(resized, ((target_w - new_w) // 2, (target_h - new_h) // 2))
    return canvas


def center_crop(img: Image.Image, size_hw, pad_color=(0, 0, 0)) -> Image.Image:
    """imgutils `center_crop`: crop to (H, W); pad with black if smaller."""
    if isinstance(size_hw, int):
        crop_h = crop_w = int(size_hw)
    else:
        crop_h, crop_w = int(size_hw[0]), int(size_hw[1])
    w, h = img.size
    if w < crop_w or h < crop_h:
        new_w, new_h = max(w, crop_w), max(h, crop_h)
        canvas = Image.new(img.mode, (new_w, new_h), pad_color)
        canvas.paste(img, ((new_w - w) // 2, (new_h - h) // 2))
        img = canvas
        w, h = img.size
    left = (w - crop_w) // 2
    top = (h - crop_h) // 2
    return img.crop((left, top, left + crop_w, top + crop_h))


def pil_to_chw01(img: Image.Image) -> np.ndarray:
    """PIL image -> np.float32 CHW in [0, 1] (imgutils to_tensor semantics)."""
    arr = np.asarray(img)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    arr = arr.astype(np.float32) / 255.0
    return np.ascontiguousarray(arr.transpose(2, 0, 1))


def rgb_to_bgr(arr: np.ndarray) -> np.ndarray:
    """Reverse the channel axis (last axis for HWC; pass CHW -> use arr[::-1])."""
    return np.ascontiguousarray(arr[..., ::-1])


def to_nchw(arr: np.ndarray) -> np.ndarray:
    """HWC -> CHW."""
    return np.ascontiguousarray(np.transpose(arr, (2, 0, 1)))


def to_nhwc(arr: np.ndarray) -> np.ndarray:
    """CHW -> HWC."""
    return np.ascontiguousarray(np.transpose(arr, (1, 2, 0)))


def wd_v3_preprocess(img: Image.Image, size: int = 448, channel_order: str = "BGR",
                     scale: str = "[0,255]") -> np.ndarray:
    """SmilingWolf WD v3 ONNX preprocessing (from the wd-tagger space code).

    RGBA composite on white -> pad to square white -> resize to (size, size)
    bicubic -> BGR -> float32 [0,255] -> NHWC.
    """
    if isinstance(img, (str, Path)):
        img = load_rgb(img)
    if img.mode != "RGB":
        # composite alpha on white if needed
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            im = img.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[-1])
            img = bg
        else:
            img = img.convert("RGB")
    img = pad_to_square(img, (255, 255, 255))
    if img.size != (size, size):
        img = img.resize((size, size), Image.BICUBIC)
    arr = np.asarray(img, dtype=np.float32)
    if channel_order.upper() == "BGR":
        arr = arr[:, :, ::-1]
    if scale == "[0,1]":
        arr = arr / 255.0
    return np.ascontiguousarray(arr)


# ---------------------------------------------------------------------------
# preprocess.json (imgutils) ops
# ---------------------------------------------------------------------------


def _op_pad_to_size(img: Image.Image, op: dict) -> Image.Image:
    size = op.get("size", 512)
    if isinstance(size, (list, tuple)):
        # imgutils: size = [W, H]
        size_hw = (int(size[1]), int(size[0]))
    else:
        size_hw = int(size)
    return letterbox_to_size(
        img, size_hw,
        interpolation=op.get("interpolation", "bilinear"),
        color=op.get("background_color", "white"),
    )


def _op_resize(img: Image.Image, op: dict) -> Image.Image:
    size = op.get("size")
    max_size = op.get("max_size")
    antialias = op.get("antialias", True)
    interp = _interp(op.get("interpolation", "bilinear"))
    w, h = img.size
    if isinstance(size, (list, tuple)):
        # imgutils PillowResize: list is [H, W] -> resize to (w=size[1], h=size[0])
        if len(size) == 1:
            size = int(size[0])
        else:
            ow, oh = int(size[1]), int(size[0])
            return _do_resize(img, ow, oh, interp, antialias)
    size = int(size)
    if w < h:
        ow, oh = size, int(size * h / w)
    else:
        oh, ow = size, int(size * w / h)
    if max_size is not None and max(oh, ow) > max_size:
        if oh > ow:
            ow, oh = int(max_size * ow / oh), int(max_size)
        else:
            oh, ow = int(max_size * oh / ow), int(max_size)
    return _do_resize(img, ow, oh, interp, antialias)


def _do_resize(img, ow, oh, interp, antialias):
    if ow == img.width and oh == img.height:
        return img
    if interp in (Image.BILINEAR, Image.BICUBIC):
        return img.resize((ow, oh), interp, reducing_gap=None if antialias else 1.0)
    return img.resize((ow, oh), interp)


def _op_center_crop(img: Image.Image, op: dict) -> Image.Image:
    size = op.get("size")
    if isinstance(size, (list, tuple)):
        size_hw = (int(size[0]), int(size[1]))  # imgutils: [H, W]
    else:
        size_hw = int(size)
    return center_crop(img, size_hw)


def _op_to_tensor(x):
    if isinstance(x, np.ndarray):
        return x
    return pil_to_chw01(x)


def _op_normalize(arr: np.ndarray, op: dict) -> np.ndarray:
    mean = np.asarray(op.get("mean", [0.0]), dtype=np.float32)
    std = np.asarray(op.get("std", [1.0]), dtype=np.float32)
    if mean.ndim == 0:
        mean = mean.reshape(1)
    if std.ndim == 0:
        std = std.reshape(1)
    if mean.size == 1 and arr.shape[0] > 1:
        mean = np.repeat(mean, arr.shape[0])
    if std.size == 1 and arr.shape[0] > 1:
        std = np.repeat(std, arr.shape[0])
    return ((arr - mean.reshape(-1, 1, 1)) / std.reshape(-1, 1, 1)).astype(np.float32)


def _op_convert_rgb(x, op: dict):
    if isinstance(x, Image.Image):
        bg = op.get("force_background", "white")
        if x.mode in ("RGBA", "LA") or (x.mode == "P" and "transparency" in x.info):
            im = x.convert("RGBA")
            canvas = Image.new("RGB", im.size, parse_color(bg))
            canvas.paste(im, mask=im.split()[-1])
            return canvas
        return x.convert("RGB")
    return x


def _op_rescale(arr, op: dict) -> np.ndarray:
    return (np.asarray(arr, dtype=np.float32) * float(op.get("rescale_factor", 1 / 255))).astype(np.float32)


_KNOWN_OPS = {"pad_to_size", "resize", "center_crop", "maybe_to_tensor", "to_tensor",
              "normalize", "convert_rgb", "rescale"}


class PreprocessPipeline:
    """Callable: PIL image (or path) -> np.float32 CHW array."""

    def __init__(self, ops, source=None):
        self.source = source
        self.all_ops = list(ops)
        self.unknown_ops = []
        self.ops = []
        for op in ops:
            t = (op or {}).get("type")
            if t in _KNOWN_OPS:
                self.ops.append(op)
            else:
                self.unknown_ops.append(op)
        self.meta = self._describe()

    def __call__(self, image):
        if isinstance(image, (str, Path)):
            image = load_rgb(image)
        x = image
        for op in self.ops:
            t = op.get("type")
            if t == "pad_to_size":
                x = _op_pad_to_size(x, op)
            elif t == "resize":
                x = _op_resize(x, op)
            elif t == "center_crop":
                x = _op_center_crop(x, op)
            elif t in ("to_tensor", "maybe_to_tensor"):
                x = _op_to_tensor(x)
            elif t == "normalize":
                x = _op_normalize(x, op)
            elif t == "convert_rgb":
                x = _op_convert_rgb(x, op)
            elif t == "rescale":
                x = _op_rescale(x, op)
        return x

    def _describe(self) -> dict:
        types = [op.get("type") for op in self.ops]
        pad_op = next((op for op in self.ops if op.get("type") == "pad_to_size"), None)
        resize_op = next((op for op in reversed(self.ops) if op.get("type") == "resize"), None)
        crop_op = next((op for op in reversed(self.ops) if op.get("type") == "center_crop"), None)
        norm_op = next((op for op in self.ops if op.get("type") == "normalize"), None)

        if pad_op is not None:
            resize_mode = "letterbox_pad_to_size"
        elif resize_op is not None:
            resize_mode = "stretch"
        else:
            resize_mode = "none"

        target_size = None
        if crop_op is not None:
            s = crop_op.get("size")
            target_size = [int(s), int(s)] if isinstance(s, int) else [int(s[0]), int(s[1])]
        elif resize_op is not None:
            s = resize_op.get("size")
            if isinstance(s, int):
                target_size = [s, s]
            elif isinstance(s, (list, tuple)) and len(s) == 2:
                target_size = [int(s[0]), int(s[1])]
        elif pad_op is not None:
            s = pad_op.get("size")
            if isinstance(s, int):
                target_size = [s, s]
            elif isinstance(s, (list, tuple)) and len(s) == 2:
                target_size = [int(s[1]), int(s[0])]  # [W,H] -> [H,W]

        notes = []
        if pad_op is not None:
            notes.append(
                "pad_to_size(%s, interp=%s, bg=%s) -> letterbox (aspect kept)" % (
                    pad_op.get("size"), pad_op.get("interpolation", "bilinear"),
                    pad_op.get("background_color", "white")))
        if resize_op is not None:
            notes.append("resize(size=%s, interp=%s, max_size=%s, antialias=%s)" % (
                resize_op.get("size"), resize_op.get("interpolation", "bilinear"),
                resize_op.get("max_size"), resize_op.get("antialias", True)))
        if crop_op is not None:
            notes.append("center_crop(%s)" % (crop_op.get("size"),))
        if "maybe_to_tensor" in types or "to_tensor" in types:
            notes.append("to_tensor: /255 -> float32 CHW")
        if norm_op is not None:
            notes.append("normalize(mean=%s, std=%s)" % (norm_op.get("mean"), norm_op.get("std")))
        if self.unknown_ops:
            notes.append("UNKNOWN ops skipped: %s" % [op.get("type") for op in self.unknown_ops])

        return {
            "resize_mode": resize_mode,
            "target_size": target_size,
            "interpolation": (resize_op.get("interpolation") if resize_op is not None else None),
            "pad_color": (str(pad_op.get("background_color", "white")) if pad_op is not None else None),
            "alpha": "composite_on_white",
            "channel_order": "RGB",
            "scale": ("[0,1]" if ("maybe_to_tensor" in types or "to_tensor" in types) else None),
            "mean": (norm_op.get("mean") if norm_op is not None else []),
            "std": (norm_op.get("std") if norm_op is not None else []),
            "notes": "; ".join(notes),
            "ops": types,
            "unknown_ops": [op.get("type") for op in self.unknown_ops],
        }


def parse_preprocess_json(json_dict, key: str = "test"):
    """Build a callable pipeline from an imgutils preprocess.json dict (or op list).

    Accepts either the full dict (uses json_dict[key], default 'test') or a list
    of ops. Returns a PreprocessPipeline (callable: PIL -> CHW float32).
    """
    if isinstance(json_dict, dict):
        ops = json_dict.get(key)
        if ops is None:
            for alt in ("test", "val", "pre"):
                if alt in json_dict:
                    ops = json_dict[alt]
                    break
    else:
        ops = json_dict
    if not isinstance(ops, list):
        raise ValueError("parse_preprocess_json: could not find an op list")
    return PreprocessPipeline(ops, source=key)


if __name__ == "__main__":
    # tiny smoke test
    import json
    import sys

    p = sys.argv[1] if len(sys.argv) > 1 else "fixtures/images/01_portrait.png"
    im = load_rgb(p)
    print("load_rgb:", im.size, im.mode)
    sq = pad_to_square(im)
    print("pad_to_square:", sq.size)
    lb = letterbox_to_size(sq, (448, 448), "bicubic", "white")
    print("letterbox_to_size:", lb.size)
    print("pil_to_chw01:", pil_to_chw01(lb).shape, pil_to_chw01(lb).dtype)
    print("wd_v3_preprocess:", wd_v3_preprocess(im).shape)
