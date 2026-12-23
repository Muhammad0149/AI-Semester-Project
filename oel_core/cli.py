"""Shared command-line handling for instance overrides (used at the viva to change one parameter).

Examples:
  --set terrain.mud=4        change a terrain cost
  --set stop:1=5,6           move stop 1 to cell (5, 6)
  --set start=19,27          move the depot
  --set budget=6             toll budget
  --set alpha=0.2            payload drag (own twist)
  --set oneway_frac=0.3      more one-way streets
  --set no_tolls=1           switch a twist off
"""


def _val(v):
    if "," in v:
        return tuple(int(x) for x in v.split(","))
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


def parse_overrides(items):
    ov = {}
    for item in items or []:
        key, _, v = item.partition("=")
        key = key.strip()
        if key.startswith("terrain."):
            ov.setdefault("terrain", {})[key.split(".", 1)[1]] = float(v)
        elif key == "stops":
            pts = [int(x) for x in v.replace(";", ",").split(",")]
            ov["stops"] = [tuple(pts[i:i + 2]) for i in range(0, len(pts), 2)]
        else:
            ov[key] = _val(v)
    return ov
