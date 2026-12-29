"""Keep ECCDB identifiers intact when Xplace decodes legacy DEF bus escapes."""

import re
from collections import Counter


def route_names(physical, routed, *, clock_ids=frozenset()):
    """Match DEF bus escapes at the GR boundary without renaming database objects."""
    if not any("[" in name or "]" in name for name in physical):
        return physical
    available = Counter(name.decode() if isinstance(name, bytes) else str(name) for name in routed)
    result = {}
    for name, index in physical.items():
        # The router reads legacy DEF bus escapes as literal brackets. Do
        # not strip other escapes or guess which object a collision denotes.
        key = name
        if name not in available and "\\" in name:
            decoded = re.sub(r"(?<!\\)\\([\[\]])", r"\1", name)
            if decoded in available:
                key = decoded
            elif decoded != name and index in clock_ids:
                raise ValueError(f"Missing escaped ECCDB clock in GR route: {name!r}")
        if key in result or available[key] > 1:
            raise ValueError(f"Ambiguous ECCDB name in GR route: {key!r}")
        result[key] = index
    return result
