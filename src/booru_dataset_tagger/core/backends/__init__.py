"""Model inference backends.

One class per ``loader.framework`` of the 17 spec cards:

* :class:`~booru_dataset_tagger.core.backends.onnx_backend.OnnxBackend` —
  ``onnxruntime`` (5 WD v3, danbooru, cl-tagger, camie, cl-tagger-v2)
* :class:`~booru_dataset_tagger.core.backends.timm_backend.TimmBackend` —
  ``timm`` (6 animetimm, ashen)
* :class:`~booru_dataset_tagger.core.backends.transformers_backend.TransformersTrustRemoteCodeBackend` —
  ``transformers`` ``trust_remote_code`` (pixai)

:func:`~booru_dataset_tagger.core.backends.factory.create_backend` maps a
spec card's ``loader.framework`` to the class.
"""

from .common import weights_path, weights_relative_path
from .factory import BACKEND_CLASSES, backend_class_for, create_backend, framework_for
from .onnx_backend import OnnxBackend
from .timm_backend import TimmBackend
from .transformers_backend import TransformersBackend, TransformersTrustRemoteCodeBackend

__all__ = [
    "BACKEND_CLASSES",
    "OnnxBackend",
    "TimmBackend",
    "TransformersBackend",
    "TransformersTrustRemoteCodeBackend",
    "backend_class_for",
    "create_backend",
    "framework_for",
    "weights_path",
    "weights_relative_path",
]
