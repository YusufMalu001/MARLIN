"""Maps xView3 scene IDs to their real acquisition time via the official
ESA_xView3_sceneName_mapping.csv.

A real xView3 scene_id is an opaque hex-like string with no embedded date
(confirmed against all 7 real scenes in this repo - see PROGRESS.md); the
mapping file's own ESA_SCENENAME column is the real Sentinel-1 product name,
which does embed a real acquisition timestamp (e.g.
"S1A_IW_GRDH_1SDV_20200718T171839_..." -> 2020-07-18T17:18:39Z).
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

_ESA_TIMESTAMP = re.compile(r"_(\d{8}T\d{6})_")


def load_scene_acquisition_times(mapping_csv: Path) -> dict[str, datetime]:
    """Returns {xview3_scene_id: real acquisition datetime (UTC)}, for every
    mapping row whose ESA scene name has a parseable timestamp."""
    df = pd.read_csv(mapping_csv)
    result: dict[str, datetime] = {}
    for _, row in df.iterrows():
        match = _ESA_TIMESTAMP.search(str(row["ESA_SCENENAME"]))
        if match is None:
            continue
        dt = datetime.strptime(match.group(1), "%Y%m%dT%H%M%S").replace(tzinfo=UTC)
        result[row["XVIEW3_SCENENAME"]] = dt
    return result
