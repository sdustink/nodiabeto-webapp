"""Store numpy arrays in model.pkl as plain bytes.

The pickle then holds only built-in types, so it loads on any numpy version
(a pickled numpy array made with numpy 2 cannot be read by numpy 1).
"""
import numpy as np


def pack(array) -> dict:
    array = np.ascontiguousarray(array)
    return {"dtype": array.dtype.str, "shape": tuple(array.shape), "data": array.tobytes()}


def unpack(packed: dict) -> np.ndarray:
    return np.frombuffer(packed["data"], dtype=np.dtype(packed["dtype"])).reshape(packed["shape"]).copy()


def pack_tree(value):
    """Pack every numpy array inside a dict (one level deep)."""
    return {k: (pack(v) if isinstance(v, np.ndarray) else v) for k, v in value.items()}


def unpack_tree(value):
    return {k: (unpack(v) if isinstance(v, dict) and "dtype" in v and "data" in v else v)
            for k, v in value.items()}
