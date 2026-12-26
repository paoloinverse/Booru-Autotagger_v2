"""Image → tensor preprocessing: the seven measured recipes in PIL + numpy.

Every recipe comes from the model's spec card (``spec.preprocess``); nothing is
inferred from a graph's input shape (SPEC §1.2 *Preprocessing and layout*,
Appendix A lists the four contradictions of the legacy procedure that this
module deliberately does not reproduce).

The contract
------------
``Preprocessor.__call__(image)`` returns a raw ``float32`` HWC array
``(H, W, 3)`` in pixel units ``[0, 255]`` — the image after the alpha policy
and the geometry (pad / resize / crop).  Channel order, scale, mean/std and the
NCHW/NHWC transpose are the :class:`~booru_dataset_tagger.core.layout.LayoutAdapter`'s
job, so the two concerns stay independent.

The five resize modes (seven measured recipes)
----------------------------------------------
``letterbox_pad_to_size``      animetimm (6) — the repo's ``preprocess.json`` via
                               :class:`PreprocessJsonAdapter` (pad_to_size →
                               resize → center_crop, per-file parameters)
``pad_to_square_white``        WD v3 (5), danbooru, cl-tagger, ashen (8)
``letterbox_aspect_preserve``  camie-tagger-v2 — aspect resize, pad (124,116,104)
``stretch``                    cl-tagger-v2 — direct 384×384 stretch
``resize_then_center_pad``     pixai-tagger-v1 — aspect resize then zero pad

Alpha is per recipe, not global: 15 recipes composite RGBA onto white; camie
and cl-tagger-v2 call ``convert('RGB')`` and drop the alpha channel (repo
behaviour, reproduced as-is).

Image loading is Unicode-safe: the file is read as bytes and decoded from an
in-memory buffer, so non-ASCII paths work in any locale (the PIL equivalent of
the legacy ``np.fromfile`` + ``cv2.imdecode`` trick).
"""

from __future__ import annotations

import ast
import io
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageColor

from .model_specs import ModelSpec

ALPHA_COMPOSITE_ON_WHITE = "composite_on_white"
ALPHA_DROP = "drop"

RESIZE_MODES = (
    "letterbox_pad_to_size",
    "pad_to_square_white",
    "letterbox_aspect_preserve",
    "stretch",
    "resize_then_center_pad",
)

WHITE = (255, 255, 255)

_INTERPOLATION: dict[str, int] = {
    "nearest": Image.NEAREST,
    "bilinear": Image.BILINEAR,
    "bicubic": Image.BICUBIC,
    "box": Image.BOX,
    "hamming": Image.HAMMING,
    "lanczos": Image.LANCZOS,
}

# imgutils preprocess.json ops (the subset the animetimm recipes use, plus the
# remaining known ops of the handoff's reference implementation).
_KNOWN_OPS = frozenset(
    {
        "pad_to_size",
        "resize",
        "center_crop",
        "maybe_to_tensor",
        "to_tensor",
        "normalize",
        "convert_rgb",
        "rescale",
    }
)


# ---------------------------------------------------------------------------
# Loading, alpha, small parsers
# ---------------------------------------------------------------------------


def load_image(path: str | Path) -> Image.Image:
    """Open an image through a byte-safe read (Unicode paths work in any locale)."""
    data = Path(path).read_bytes()
    image = Image.open(io.BytesIO(data))
    image.load()
    return image


def composite_on_white(image: Image.Image) -> Image.Image:
    """Flatten transparency onto white — 15 of the 17 recipes."""
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, WHITE)
        background.paste(rgba, mask=rgba.split()[-1])
        return background
    if image.mode != "RGB":
        return image.convert("RGB")
    return image


def drop_alpha(image: Image.Image) -> Image.Image:
    """``convert('RGB')``: the alpha channel is dropped, not composited (camie, cl-tagger-v2)."""
    return image.convert("RGB")


def apply_alpha_policy(image: Image.Image, policy: str) -> Image.Image:
    """Apply ``composite_on_white`` or ``drop`` to a PIL image."""
    if policy == ALPHA_DROP:
        return drop_alpha(image)
    if policy == ALPHA_COMPOSITE_ON_WHITE:
        return composite_on_white(image)
    raise ValueError(f"unknown alpha policy: {policy!r}")


def alpha_policy_from_spec(spec: ModelSpec) -> str:
    """Read the card's ``preprocess.alpha`` text as one of the two policies.

    The cards describe the policy in prose (``composite_on_white``,
    ``dropped (PIL convert('RGB') on RGBA/P; ...)``, pixai's
    ``... alpha_composite onto a white (255,255,255) canvas ...``); only the
    two behaviours exist.
    """
    text = spec.preprocess.alpha.strip().lower()
    if text.startswith(ALPHA_COMPOSITE_ON_WHITE):
        return ALPHA_COMPOSITE_ON_WHITE
    if text.startswith("dropped") or text.startswith(ALPHA_DROP):
        return ALPHA_DROP
    if "alpha_composite" in text and "white" in text:
        return ALPHA_COMPOSITE_ON_WHITE
    raise ValueError(f"{spec.slug}: unrecognised preprocess.alpha {spec.preprocess.alpha!r}")


def parse_interpolation(text: str) -> int:
    """Map an interpolation name (``bicubic``, ``lanczos`` …) to a PIL filter.

    The cards sometimes add a note after the name (pixai: ``bilinear
    (torchvision.transforms.functional.resize default)``); the leading word is
    the filter.
    """
    key = text.strip().lower().split()[0].strip("(),")
    try:
        return _INTERPOLATION[key]
    except KeyError:
        raise ValueError(f"unknown interpolation: {text!r}") from None


def parse_pad_color(text: str | None, default: tuple[int, int, int] = WHITE) -> tuple[int, int, int]:
    """Parse a card / preprocess.json pad colour into an RGB tuple.

    Handles ``white``, ``(124, 116, 104)`` and ``0 (black; ...)``.
    """
    if text is None:
        return tuple(default)
    value = str(text).strip()
    if not value:
        return tuple(default)
    if value.startswith("("):
        end = value.find(")")
        if end != -1:
            try:
                parsed = ast.literal_eval(value[: end + 1])
            except (SyntaxError, ValueError):
                parsed = None
            if isinstance(parsed, (tuple, list)) and len(parsed) >= 3:
                return (int(parsed[0]), int(parsed[1]), int(parsed[2]))
    head = value.split("(", 1)[0].strip()
    if head:
        try:
            rgb = ImageColor.getrgb(head)
        except ValueError:
            rgb = None
        if rgb is not None and len(rgb) >= 3:
            return (int(rgb[0]), int(rgb[1]), int(rgb[2]))
        try:
            level = int(head)
        except ValueError:
            level = None
        if level is not None:
            level = max(0, min(255, level))
            return (level, level, level)
    raise ValueError(f"unrecognised pad colour: {text!r}")


def normalise_resize_mode(text: str) -> str:
    """Map the card's ``preprocess.resize_mode`` text to one of the five modes."""
    key = str(text).strip().lower()
    if key in RESIZE_MODES:
        return key
    if key.startswith("aspect-preserving resize then center pad"):
        return "resize_then_center_pad"
    raise ValueError(f"unknown resize mode: {text!r}")


# ---------------------------------------------------------------------------
# Geometry helpers (PIL only)
# ---------------------------------------------------------------------------


def pad_to_square(image: Image.Image, color: tuple[int, int, int] = WHITE) -> Image.Image:
    """Centre-pad an RGB image to a square of ``max(w, h)`` with *color*."""
    width, height = image.size
    if width == height:
        return image
    side = max(width, height)
    canvas = Image.new("RGB", (side, side), color)
    canvas.paste(image, ((side - width) // 2, (side - height) // 2))
    return canvas


def letterbox_to_size(
    image: Image.Image,
    size_hw: tuple[int, int] | int,
    interpolation: int,
    color: tuple[int, int, int] = WHITE,
) -> Image.Image:
    """imgutils ``pad_to_size``: keep aspect ratio, resize to fit (round), centre pad."""
    if isinstance(size_hw, int):
        size_hw = (size_hw, size_hw)
    target_h, target_w = int(size_hw[0]), int(size_hw[1])
    width, height = image.size
    ratio = min(target_w / width, target_h / height)
    new_w, new_h = round(width * ratio), round(height * ratio)
    resized = image.resize((new_w, new_h), interpolation)
    canvas = Image.new("RGB", (target_w, target_h), color)
    canvas.paste(resized, ((target_w - new_w) // 2, (target_h - new_h) // 2))
    return canvas


def camie_letterbox(
    image: Image.Image,
    target_hw: tuple[int, int],
    interpolation: int,
    color: tuple[int, int, int],
) -> Image.Image:
    """camie-tagger-v2 ``preprocess_image()``: aspect resize (int truncation), centre pad."""
    target_h, target_w = int(target_hw[0]), int(target_hw[1])
    width, height = image.size
    aspect = width / height
    if aspect > 1:
        new_w = target_w
        new_h = max(1, int(new_w / aspect))
    else:
        new_h = target_h
        new_w = max(1, int(new_h * aspect))
    resized = image.resize((new_w, new_h), interpolation)
    canvas = Image.new("RGB", (target_w, target_h), color)
    canvas.paste(resized, ((target_w - new_w) // 2, (target_h - new_h) // 2))
    return canvas


def resize_then_center_pad(
    image: Image.Image,
    target_hw: tuple[int, int],
    interpolation: int,
    color: tuple[int, int, int] = (0, 0, 0),
) -> Image.Image:
    """pixai ``rescale_pad``: aspect resize to fit (int truncation), then centred pad.

    ``left = pw // 2``, ``top = ph // 2`` — the extra pixel (when the padding is
    odd) goes to the right/bottom, exactly as the repo's ``rescale_pad``.
    """
    target_h, target_w = int(target_hw[0]), int(target_hw[1])
    width, height = image.size
    if width == target_w and height == target_h:
        return image
    ratio = min(target_w / width, target_h / height)
    new_h = max(1, int(height * ratio))
    new_w = max(1, int(width * ratio))
    resized = image.resize((new_w, new_h), interpolation)
    pad_h = target_h - new_h
    pad_w = target_w - new_w
    left = pad_w // 2
    top = pad_h // 2
    canvas = Image.new("RGB", (target_w, target_h), color)
    canvas.paste(resized, (left, top))
    return canvas


def center_crop(
    image: Image.Image,
    size_hw: tuple[int, int] | int,
    pad_color: tuple[int, int, int] = (0, 0, 0),
) -> Image.Image:
    """imgutils ``center_crop``: crop to (H, W); pad with black if the image is smaller."""
    if isinstance(size_hw, int):
        crop_h = crop_w = int(size_hw)
    else:
        crop_h, crop_w = int(size_hw[0]), int(size_hw[1])
    width, height = image.size
    if width < crop_w or height < crop_h:
        new_w, new_h = max(width, crop_w), max(height, crop_h)
        canvas = Image.new("RGB", (new_w, new_h), pad_color)
        canvas.paste(image, ((new_w - width) // 2, (new_h - height) // 2))
        image = canvas
        width, height = image.size
    left = (width - crop_w) // 2
    top = (height - crop_h) // 2
    return image.crop((left, top, left + crop_w, top + crop_h))


def _to_hwc_array(image: Image.Image) -> np.ndarray:
    """PIL RGB image → ``float32`` HWC array in ``[0, 255]``."""
    return np.asarray(image, dtype=np.float32)


def _aa_linear_weights(in_size: int, out_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Weights of torchvision's antialias bilinear resize (computed in float32).

    Mirrors PyTorch's ``compute_indices_weights_aa`` for ``kernel_width = 1``
    (triangle filter, support scaled by ``filter_scale = max(scale, 1)``,
    ``align_corners=False``): for each output index the source centre is
    ``scale * (i + 0.5) - 0.5`` (clamped at 0) and the taps are weighted by
    ``max(0, 1 - |j - centre| / filter_scale)``, normalised to sum to 1.
    """
    scale = np.float32(in_size) / np.float32(out_size)
    filter_scale = np.float32(scale if scale > 1 else 1.0)
    centers = scale * (np.arange(out_size, dtype=np.float32) + np.float32(0.5)) - np.float32(0.5)
    centers = np.maximum(centers, np.float32(0.0))
    xmin = np.maximum(0, np.ceil(centers - filter_scale)).astype(np.int64)
    xmax = np.minimum(in_size, np.floor(centers + filter_scale) + 1).astype(np.int64)
    kmax = int((xmax - xmin).max())
    idx = xmin[:, None] + np.arange(kmax, dtype=np.int64)[None, :]
    valid = idx < xmax[:, None]
    idx = np.clip(idx, 0, in_size - 1)
    x = idx.astype(np.float32) - centers[:, None]
    weights = np.float32(1.0) - np.abs(x) / filter_scale
    weights = np.where(valid, np.maximum(weights, np.float32(0.0)), np.float32(0.0))
    weights = weights / weights.sum(axis=1, keepdims=True)
    return idx, weights.astype(np.float32)


def resize_bilinear_antialias(array: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
    """Torchvision-compatible antialias bilinear resize of an HWC float32 array.

    The pixai repo resizes the ``[0, 1]`` tensor with
    ``torchvision.transforms.functional.resize`` (bilinear, ``antialias=True``).
    This is the same separable triangle filter computed in float32, so the
    pixels match the repo's ``RescalePadProcessor`` without importing torch.
    """
    target_h, target_w = int(size_hw[0]), int(size_hw[1])
    height, width = array.shape[0], array.shape[1]
    result = np.asarray(array, dtype=np.float32)
    if target_w != width:
        idx, weights = _aa_linear_weights(width, target_w)
        result = np.einsum("ik,hikc->hic", weights, result[:, idx, :], optimize=True)
    if target_h != height:
        idx, weights = _aa_linear_weights(height, target_h)
        result = np.einsum("ik,ikwc->iwc", weights, result[idx, :, :], optimize=True)
    return np.ascontiguousarray(result, dtype=np.float32)


# ---------------------------------------------------------------------------
# Preprocessors — one per resize mode
# ---------------------------------------------------------------------------


class BasePreprocessor:
    """Alpha policy + the raw ``float32`` HWC output contract."""

    def __init__(self, target_size: Sequence[int], alpha: str = ALPHA_COMPOSITE_ON_WHITE) -> None:
        self.target_size = (int(target_size[0]), int(target_size[1]))
        self.alpha = alpha

    def _prepare(self, image: Image.Image | str | Path) -> Image.Image:
        if isinstance(image, (str, Path)):
            image = load_image(image)
        return apply_alpha_policy(image, self.alpha)

    def __call__(self, image: Image.Image) -> np.ndarray:  # pragma: no cover - overridden
        raise NotImplementedError


class PadToSquarePreprocessor(BasePreprocessor):
    """WD v3, danbooru, cl-tagger, ashen: white square pad → resize to target."""

    def __init__(
        self,
        target_size: Sequence[int],
        interpolation: int = Image.BICUBIC,
        pad_color: tuple[int, int, int] = WHITE,
        alpha: str = ALPHA_COMPOSITE_ON_WHITE,
    ) -> None:
        super().__init__(target_size, alpha)
        self.interpolation = interpolation
        self.pad_color = pad_color

    def __call__(self, image: Image.Image) -> np.ndarray:
        prepared = self._prepare(image)
        squared = pad_to_square(prepared, self.pad_color)
        target_w, target_h = self.target_size[1], self.target_size[0]
        if squared.size != (target_w, target_h):
            squared = squared.resize((target_w, target_h), self.interpolation)
        return _to_hwc_array(squared)


class LetterboxPreprocessor(BasePreprocessor):
    """camie-tagger-v2: aspect-preserving resize (LANCZOS) + centre pad."""

    def __init__(
        self,
        target_size: Sequence[int],
        interpolation: int = Image.LANCZOS,
        pad_color: tuple[int, int, int] = (124, 116, 104),
        alpha: str = ALPHA_COMPOSITE_ON_WHITE,
    ) -> None:
        super().__init__(target_size, alpha)
        self.interpolation = interpolation
        self.pad_color = pad_color

    def __call__(self, image: Image.Image) -> np.ndarray:
        prepared = self._prepare(image)
        padded = camie_letterbox(prepared, self.target_size, self.interpolation, self.pad_color)
        return _to_hwc_array(padded)


class StretchPreprocessor(BasePreprocessor):
    """cl-tagger-v2: direct stretch to the target size (no pad, no aspect)."""

    def __init__(
        self,
        target_size: Sequence[int],
        interpolation: int = Image.BICUBIC,
        alpha: str = ALPHA_COMPOSITE_ON_WHITE,
    ) -> None:
        super().__init__(target_size, alpha)
        self.interpolation = interpolation

    def __call__(self, image: Image.Image) -> np.ndarray:
        prepared = self._prepare(image)
        target_w, target_h = self.target_size[1], self.target_size[0]
        if prepared.size != (target_w, target_h):
            prepared = prepared.resize((target_w, target_h), self.interpolation)
        return _to_hwc_array(prepared)


class ResizeThenCenterPadPreprocessor(BasePreprocessor):
    """pixai-tagger-v1: aspect-preserving resize then centred zero pad (no stretch).

    The card's interpolation is torchvision's bilinear default, so the resize
    uses the torchvision-compatible antialias bilinear filter
    (:func:`resize_bilinear_antialias`); any other filter falls back to PIL.
    The pad value is 0 (black) in the raw ``[0, 255]`` domain, matching the
    repo's zero pad after ``to_tensor``.
    """

    def __init__(
        self,
        target_size: Sequence[int],
        interpolation: int = Image.BILINEAR,
        pad_color: tuple[int, int, int] = (0, 0, 0),
        alpha: str = ALPHA_COMPOSITE_ON_WHITE,
    ) -> None:
        super().__init__(target_size, alpha)
        self.interpolation = interpolation
        self.pad_color = pad_color

    def __call__(self, image: Image.Image) -> np.ndarray:
        prepared = self._prepare(image)
        if self.interpolation != Image.BILINEAR:
            padded = resize_then_center_pad(
                prepared, self.target_size, self.interpolation, self.pad_color
            )
            return _to_hwc_array(padded)

        target_h, target_w = self.target_size
        array = _to_hwc_array(prepared)
        height, width = array.shape[0], array.shape[1]
        if (width, height) == (target_w, target_h):
            return array
        ratio = min(target_w / width, target_h / height)
        new_h = max(1, int(height * ratio))
        new_w = max(1, int(width * ratio))
        resized = resize_bilinear_antialias(array, (new_h, new_w))
        canvas = np.full((target_h, target_w, 3), self.pad_color, dtype=np.float32)
        top = (target_h - new_h) // 2
        left = (target_w - new_w) // 2
        canvas[top : top + new_h, left : left + new_w] = resized
        return canvas


# ---------------------------------------------------------------------------
# preprocess.json (imgutils ops) — the animetimm letterbox recipe
# ---------------------------------------------------------------------------


def _op_interp(op: Mapping[str, Any]) -> int:
    return parse_interpolation(str(op.get("interpolation", "bilinear")))


def _op_pad_to_size(image: Image.Image, op: Mapping[str, Any]) -> Image.Image:
    size = op.get("size", 512)
    if isinstance(size, (list, tuple)):
        size_hw = (int(size[1]), int(size[0]))  # imgutils: size = [W, H]
    else:
        size_hw = int(size)
    return letterbox_to_size(
        image,
        size_hw,
        interpolation=_op_interp(op),
        color=parse_pad_color(op.get("background_color", "white")),
    )


def _op_resize(image: Image.Image, op: Mapping[str, Any]) -> Image.Image:
    size = op.get("size")
    max_size = op.get("max_size")
    antialias = bool(op.get("antialias", True))
    interpolation = _op_interp(op)
    width, height = image.size

    def do_resize(target_w: int, target_h: int) -> Image.Image:
        if target_w == width and target_h == height:
            return image
        if interpolation in (Image.BILINEAR, Image.BICUBIC):
            return image.resize((target_w, target_h), interpolation, reducing_gap=None if antialias else 1.0)
        return image.resize((target_w, target_h), interpolation)

    if isinstance(size, (list, tuple)):
        if len(size) == 1:
            size = int(size[0])
        else:
            return do_resize(int(size[1]), int(size[0]))  # imgutils list is [H, W]
    size = int(size)
    if width < height:
        out_w, out_h = size, int(size * height / width)
    else:
        out_h, out_w = size, int(size * width / height)
    if max_size is not None and max(out_h, out_w) > max_size:
        if out_h > out_w:
            out_w, out_h = int(max_size * out_w / out_h), int(max_size)
        else:
            out_h, out_w = int(max_size * out_h / out_w), int(max_size)
    return do_resize(out_w, out_h)


def _op_center_crop(image: Image.Image, op: Mapping[str, Any]) -> Image.Image:
    size = op.get("size")
    if isinstance(size, (list, tuple)):
        size_hw = (int(size[0]), int(size[1]))  # imgutils: [H, W]
    else:
        size_hw = int(size)
    return center_crop(image, size_hw)


def _op_convert_rgb(image: Image.Image, op: Mapping[str, Any]) -> Image.Image:
    background = parse_pad_color(op.get("force_background", "white"))
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        canvas = Image.new("RGB", rgba.size, background)
        canvas.paste(rgba, mask=rgba.split()[-1])
        return canvas
    return image.convert("RGB")


def _ops_from_json(data: Any, key: str = "test") -> list[dict[str, Any]]:
    """Extract the op list from a preprocess.json dict (key ``test``) or a bare list."""
    if isinstance(data, Mapping):
        ops = data.get(key)
        if ops is None:
            for alternative in ("test", "val", "pre"):
                if isinstance(data.get(alternative), list):
                    ops = data[alternative]
                    break
        if not isinstance(ops, list):
            raise ValueError(f"preprocess.json: no op list under {key!r} (or test/val/pre)")
        return list(ops)
    if isinstance(data, list):
        return list(data)
    raise ValueError(f"preprocess.json: expected an object or a list of ops, got {type(data).__name__}")


class PreprocessJsonAdapter(BasePreprocessor):
    """The animetimm recipe: parse and apply the repo's ``preprocess.json``.

    The file is the source of truth for the letterbox recipe: ``pad_to_size``
    (letterbox on white, e.g. 512 or 640), ``resize`` (shortest side, bicubic,
    antialias), ``center_crop`` (the target size), then ``maybe_to_tensor`` and
    ``normalize``.  The geometric ops are applied here; ``normalize``'s
    mean/std are parsed into :attr:`mean`/:attr:`std` and applied by the
    layout adapter (the spec card carries the same numbers — checked on
    construction when a spec is given).

    Unknown ops are recorded in :attr:`unknown_ops` and skipped (like the
    handoff's reference implementation).  A ``rescale`` op (not used by any of
    the 17 models) is applied to the float array.
    """

    def __init__(
        self,
        ops: Sequence[Mapping[str, Any]],
        *,
        spec: ModelSpec | None = None,
        alpha: str | None = None,
        source: str | None = None,
    ) -> None:
        ops_list = [dict(op) for op in ops if isinstance(op, Mapping)]
        self.source = source
        self.all_ops = list(ops_list)
        self.unknown_ops: list[str] = [
            str(op.get("type")) for op in ops_list if op.get("type") not in _KNOWN_OPS
        ]
        self.ops: list[dict[str, Any]] = [
            op for op in ops_list if op.get("type") in _KNOWN_OPS
        ]
        self.op_types = [str(op.get("type")) for op in self.ops]

        pad_op = next((op for op in self.ops if op.get("type") == "pad_to_size"), None)
        resize_op = next((op for op in reversed(self.ops) if op.get("type") == "resize"), None)
        crop_op = next((op for op in reversed(self.ops) if op.get("type") == "center_crop"), None)
        norm_op = next((op for op in self.ops if op.get("type") == "normalize"), None)
        self.pad_color = (
            str(pad_op.get("background_color", "white")) if pad_op is not None else None
        )
        self.interpolation = (
            str(resize_op.get("interpolation")) if resize_op is not None else None
        )
        self.mean = tuple(float(v) for v in (norm_op.get("mean") or [])) if norm_op else ()
        self.std = tuple(float(v) for v in (norm_op.get("std") or [])) if norm_op else ()

        target = self._derive_target_size(crop_op, resize_op, pad_op)
        if target is None:
            raise ValueError("preprocess.json: cannot determine the target size from the ops")
        self.alpha = alpha if alpha is not None else (
            alpha_policy_from_spec(spec) if spec is not None else ALPHA_COMPOSITE_ON_WHITE
        )
        super().__init__(target, self.alpha)

        if spec is not None:
            self._check_against_spec(spec)

    # ------------------------------------------------------------- constructors
    @classmethod
    def from_dict(
        cls,
        data: Any,
        *,
        spec: ModelSpec | None = None,
        key: str = "test",
        source: str | None = None,
    ) -> "PreprocessJsonAdapter":
        return cls(_ops_from_json(data, key=key), spec=spec, source=source)

    @classmethod
    def from_file(
        cls, path: str | Path, *, spec: ModelSpec | None = None, key: str = "test"
    ) -> "PreprocessJsonAdapter":
        import json

        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"preprocess.json not found: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(data, spec=spec, key=key, source=str(path))

    # ---------------------------------------------------------------- metadata
    @staticmethod
    def _derive_target_size(crop_op, resize_op, pad_op) -> tuple[int, int] | None:
        if crop_op is not None:
            size = crop_op.get("size")
            if isinstance(size, (list, tuple)):
                return (int(size[0]), int(size[1]))
            if size is not None:
                return (int(size), int(size))
        if resize_op is not None:
            size = resize_op.get("size")
            if isinstance(size, int):
                return (size, size)
            if isinstance(size, (list, tuple)) and len(size) == 2:
                return (int(size[0]), int(size[1]))
            if isinstance(size, (list, tuple)) and len(size) == 1:
                return (int(size[0]), int(size[0]))
        if pad_op is not None:
            size = pad_op.get("size")
            if isinstance(size, int):
                return (size, size)
            if isinstance(size, (list, tuple)) and len(size) == 2:
                return (int(size[1]), int(size[0]))  # imgutils [W, H] -> (H, W)
        return None

    def _check_against_spec(self, spec: ModelSpec) -> None:
        expected = tuple(int(v) for v in spec.preprocess.target_size)
        if self.target_size != expected:
            raise ValueError(
                f"{spec.slug}: preprocess.json target size {self.target_size} != spec card {expected}"
            )
        card_mean = tuple(float(v) for v in spec.preprocess.mean)
        card_std = tuple(float(v) for v in spec.preprocess.std)
        if self.mean or self.std:
            if not (
                np.allclose(self.mean, card_mean, atol=1e-6)
                and np.allclose(self.std, card_std, atol=1e-6)
            ):
                raise ValueError(
                    f"{spec.slug}: preprocess.json normalize {self.mean}/{self.std} != spec card "
                    f"{card_mean}/{card_std}"
                )
        if self.interpolation is not None and spec.preprocess.interpolation:
            if self.interpolation.strip().lower() != spec.preprocess.interpolation.strip().lower():
                raise ValueError(
                    f"{spec.slug}: preprocess.json interpolation {self.interpolation!r} != "
                    f"spec card {spec.preprocess.interpolation!r}"
                )
        if self.pad_color is not None and spec.preprocess.pad_color:
            if parse_pad_color(self.pad_color) != parse_pad_color(spec.preprocess.pad_color):
                raise ValueError(
                    f"{spec.slug}: preprocess.json pad colour {self.pad_color!r} != "
                    f"spec card {spec.preprocess.pad_color!r}"
                )

    # ------------------------------------------------------------------- apply
    def __call__(self, image: Image.Image) -> np.ndarray:
        prepared = self._prepare(image)
        array: np.ndarray | None = None
        for op in self.ops:
            kind = op.get("type")
            if kind == "pad_to_size":
                prepared = _op_pad_to_size(prepared, op)
            elif kind == "resize":
                prepared = _op_resize(prepared, op)
            elif kind == "center_crop":
                prepared = _op_center_crop(prepared, op)
            elif kind == "convert_rgb":
                prepared = _op_convert_rgb(prepared, op)
            elif kind in ("maybe_to_tensor", "to_tensor"):
                if array is None:
                    array = _to_hwc_array(prepared)
            elif kind == "normalize":
                # Applied by the LayoutAdapter (mean/std are exposed on this adapter).
                if array is None:
                    array = _to_hwc_array(prepared)
            elif kind == "rescale":
                if array is None:
                    array = _to_hwc_array(prepared)
                array = array * np.float32(op.get("rescale_factor", 1.0 / 255.0))
        if array is None:
            array = _to_hwc_array(prepared)
        return np.ascontiguousarray(array, dtype=np.float32)


# ---------------------------------------------------------------------------
# Builder: spec card → preprocessor
# ---------------------------------------------------------------------------


def build_preprocessor(spec: ModelSpec, local_dir: str | Path | None = None) -> BasePreprocessor:
    """Build the preprocessor for *spec*.

    The mode, target size, interpolation, pad colour and alpha policy all come
    from the spec card.  ``letterbox_pad_to_size`` (animetimm) additionally
    needs the repo's ``preprocess.json`` inside *local_dir*.
    """
    mode = normalise_resize_mode(spec.preprocess.resize_mode)
    alpha = alpha_policy_from_spec(spec)
    target = spec.preprocess.target_size
    interpolation = parse_interpolation(spec.preprocess.interpolation)
    pad_color = parse_pad_color(spec.preprocess.pad_color)

    if mode == "letterbox_pad_to_size":
        if local_dir is None:
            raise ValueError(
                f"{spec.slug}: the letterbox_pad_to_size recipe needs the model directory "
                "(preprocess.json)"
            )
        path = Path(local_dir) / "preprocess.json"
        return PreprocessJsonAdapter.from_file(path, spec=spec)
    if mode == "pad_to_square_white":
        return PadToSquarePreprocessor(
            target, interpolation=interpolation, pad_color=pad_color, alpha=alpha
        )
    if mode == "letterbox_aspect_preserve":
        return LetterboxPreprocessor(
            target, interpolation=interpolation, pad_color=pad_color, alpha=alpha
        )
    if mode == "stretch":
        return StretchPreprocessor(target, interpolation=interpolation, alpha=alpha)
    if mode == "resize_then_center_pad":
        return ResizeThenCenterPadPreprocessor(
            target, interpolation=interpolation, pad_color=pad_color, alpha=alpha
        )
    raise ValueError(f"{spec.slug}: unsupported resize mode {spec.preprocess.resize_mode!r}")


__all__ = [
    "ALPHA_COMPOSITE_ON_WHITE",
    "ALPHA_DROP",
    "BasePreprocessor",
    "LetterboxPreprocessor",
    "PadToSquarePreprocessor",
    "PreprocessJsonAdapter",
    "RESIZE_MODES",
    "ResizeThenCenterPadPreprocessor",
    "StretchPreprocessor",
    "alpha_policy_from_spec",
    "build_preprocessor",
    "camie_letterbox",
    "center_crop",
    "composite_on_white",
    "drop_alpha",
    "letterbox_to_size",
    "load_image",
    "normalise_resize_mode",
    "pad_to_square",
    "parse_interpolation",
    "parse_pad_color",
    "resize_bilinear_antialias",
    "resize_then_center_pad",
]
