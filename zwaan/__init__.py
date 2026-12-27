"""Zwaan Inference: hardware-adaptive native LLM inference engine.

Provides both:
- Direct in-process native inference (`NativeEngine`, `NativeModel`, `NativeContext`)
  over `libzwaan_native_engine.so` (zero `libllama`, pure stdlib `ctypes`).
- Zero-dependency HTTP/SSE client SDK (`ZwaanClient`) for the `zwaand` daemon.
"""

from zwaan.client import SseEvent, ZwaanClient, ZwaanClientError
from zwaan.native import (
    DeviceInfo,
    EngineCapabilities,
    ModelInfo,
    NativeContext,
    NativeEngine,
    NativeEngineError,
    NativeModel,
    PagedKvParams,
    SamplingParams,
    native_library_path,
)

__all__ = [
    "DeviceInfo",
    "EngineCapabilities",
    "ModelInfo",
    "NativeContext",
    "NativeEngine",
    "NativeEngineError",
    "NativeModel",
    "PagedKvParams",
    "SamplingParams",
    "SseEvent",
    "ZwaanClient",
    "ZwaanClientError",
    "__version__",
    "native_library_path",
]
__version__ = "0.1.0b5"
