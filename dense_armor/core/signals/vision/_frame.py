"""One reader of the image of a frame, whatever holds it."""

from typing import Any


def frame_array(x: Any) -> Any:
    """The image of ``x``.

    Args:
        x: a dict with the key ``array`` or ``frame`` (``Frame.to_dict()``
            gives ``frame``), an object with the attribute ``array``, such
            as a ``Frame``, or the image itself.

    Returns:
        The image, not converted. A dict with neither key and no
        ``array`` attribute raises ``KeyError``.
    """
    if isinstance(x, dict):
        if "array" in x:
            return x["array"]
        if "frame" in x:
            return x["frame"]
        if not hasattr(x, "array"):
            return x["array"]
    if hasattr(x, "array"):
        return x.array
    return x
