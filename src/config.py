"""Project configuration and FIBA court coordinate geometry constants."""

from __future__ import annotations

from pathlib import Path
import numpy as np

# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = ROOT_DIR / "opendata-basketball" / "data"
AGGREGATES_DIR = RAW_DATA_DIR / "aggregates"
MATCHES_DIR = RAW_DATA_DIR / "matches"
MATCHES_JSON = RAW_DATA_DIR / "matches.json"
ALIASES_CSV = RAW_DATA_DIR / "player_id_aliases.csv"

PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"

# Unit conversion: SkillCorner raw coordinates & distances are in feet
FT_TO_M: float = 0.3048
M_TO_FT: float = 1.0 / FT_TO_M

# Tracking frame rate
FPS: int = 25
DT: float = 1.0 / FPS  # 0.04 seconds per frame

# FIBA Court Dimensions (origin at court center (0, 0), offensive hoop on negative x)
COURT_LENGTH_M: float = 28.0
COURT_WIDTH_M: float = 15.0
HALF_LENGTH_M: float = COURT_LENGTH_M / 2.0  # 14.0 m
HALF_WIDTH_M: float = COURT_WIDTH_M / 2.0    # 7.5 m

# SkillCorner sets the offensive hoop at (-40.75, 0.0) ft = (-12.4206, 0.0) m
# Official FIBA hoop center is 1.575 m from baseline -> -(14.0 - 1.575) = -12.425 m
SC_HOOP_X_FT: float = -40.75
HOOP_X_M: float = SC_HOOP_X_FT * FT_TO_M  # -12.4206 m (matches shots.distance to 0.000000)
HOOP_Y_M: float = 0.0
FIBA_HOOP_X_M: float = -(HALF_LENGTH_M - 1.575)  # -12.425 m

# FIBA markings (meters)
THREE_PT_RADIUS_M: float = 6.75
THREE_PT_CORNER_DIST_M: float = 6.60   # distance from hoop line in corner
THREE_PT_SIDE_MARGIN_M: float = 0.90   # 7.5 - 6.60 = 0.90 m from sideline
THREE_PT_CORNER_Y_M: float = HALF_WIDTH_M - THREE_PT_SIDE_MARGIN_M  # 6.60 m
# Baseline to break of 3pt arc: x where sqrt((x - hoop_x)^2 + 6.60^2) = 6.75 -> dx = sqrt(6.75^2 - 6.60^2) ≈ 1.415 m
THREE_PT_ARC_BREAK_DX_M: float = float(np.sqrt(THREE_PT_RADIUS_M**2 - THREE_PT_CORNER_Y_M**2))
THREE_PT_ARC_BREAK_X_M: float = HOOP_X_M + THREE_PT_ARC_BREAK_DX_M  # ~ -11.005 m

# FIBA Paint (key) dimensions: 5.80 m deep from baseline, 4.90 m wide
PAINT_X_MAX_M: float = -HALF_LENGTH_M + 5.80  # -8.20 m
PAINT_Y_HALF_M: float = 4.90 / 2.0            # 2.45 m
RA_RADIUS_M: float = 1.25                     # FIBA no-charge semi-circle radius

# Standard aggregate files
SHOTS_AGG_CSV = AGGREGATES_DIR / "acb_shotsaggregates_20252026.csv"
DRIVES_AGG_CSV = AGGREGATES_DIR / "acb_drivesaggregates_20252026.csv"
PICKS_AGG_CSV = AGGREGATES_DIR / "acb_picksaggregates_20252026.csv"


def ensure_dirs() -> None:
    """Create output directories if they do not exist."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


def feet_to_meters(val: float | np.ndarray) -> float | np.ndarray:
    """Convert feet to meters."""
    return val * FT_TO_M


def is_three_pointer_fiba(x_m: float | np.ndarray, y_m: float | np.ndarray) -> bool | np.ndarray:
    """Determine if a coordinate (x_m, y_m) in offensive half-court is behind the FIBA 3pt line.

    Offensive hoop is at (HOOP_X_M, 0.0). Corner 3 applies for x_m <= THREE_PT_ARC_BREAK_X_M.
    """
    x_arr = np.asarray(x_m, dtype=float)
    y_arr = np.asarray(y_m, dtype=float)
    dist = np.hypot(x_arr - HOOP_X_M, y_arr - HOOP_Y_M)
    in_corner = x_arr <= THREE_PT_ARC_BREAK_X_M
    res = np.where(in_corner, np.abs(y_arr) >= THREE_PT_CORNER_Y_M, dist >= THREE_PT_RADIUS_M)
    if np.ndim(x_m) == 0 and np.ndim(y_m) == 0:
        return bool(res)
    return res


def classify_fiba_zone(x_m: float, y_m: float) -> str:
    """Classify a normalized offensive coordinate (meters) into standard FIBA tactical zones."""
    if np.isnan(x_m) or np.isnan(y_m):
        return "unknown"
    if x_m > 0.0:
        return "backcourt"
    dist = float(np.hypot(x_m - HOOP_X_M, y_m - HOOP_Y_M))
    if dist <= RA_RADIUS_M:
        return "restricted_area"
    if x_m <= PAINT_X_MAX_M and abs(y_m) <= PAINT_Y_HALF_M:
        return "paint_non_ra"
    is_3 = is_three_pointer_fiba(x_m, y_m)
    if not is_3:
        return "mid_range"
    if x_m <= THREE_PT_ARC_BREAK_X_M:
        return "corner_3_left" if y_m > 0 else "corner_3_right"
    angle_deg = float(np.degrees(np.arctan2(y_m, x_m - HOOP_X_M)))
    if abs(angle_deg) <= 30.0:
        return "top_3"
    return "wing_3_left" if angle_deg > 30.0 else "wing_3_right"
