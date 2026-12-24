"""Force onnxruntime (used by RapidOCR) to a fixed number of CPU threads.

RapidOCR on this host does not expose session options, and onnxruntime by
default creates one intra-op thread per core and pins each of them to a core
with its own sched_setaffinity call, which ignores taskset/affinity masks set
on the process.  Importing this module *before* rapidocr_onnxruntime wraps
``onnxruntime.InferenceSession`` so every session gets
``intra_op_num_threads = N`` and ``inter_op_num_threads = 1``.

    import ocr_threads; ocr_threads.limit(16)
    from rapidocr_onnxruntime import RapidOCR
"""
from __future__ import annotations

import os

_N = 16


def limit(n: int) -> None:
    global _N
    _N = max(1, int(n))
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = str(_N)
    try:  # OpenCV (used by RapidOCR preprocessing) also spawns a per-core pool
        import cv2
        cv2.setNumThreads(_N)
    except Exception:
        pass
    import onnxruntime as ort

    if getattr(ort, "_thread_limited", False):
        return
    _orig = ort.InferenceSession

    class _LimitedSession(_orig):  # type: ignore[misc,valid-type]
        def __init__(self, *args, **kwargs):
            so = kwargs.get("sess_options")
            if so is None and len(args) > 1 and isinstance(args[1], ort.SessionOptions):
                so = args[1]
            if so is None:
                so = ort.SessionOptions()
                kwargs["sess_options"] = so
            so.intra_op_num_threads = _N
            so.inter_op_num_threads = 1
            super().__init__(*args, **kwargs)

    ort.InferenceSession = _LimitedSession
    ort._thread_limited = True
