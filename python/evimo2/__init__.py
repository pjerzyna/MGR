"""EVIMO2 Processing Pipeline: Fuzja danych z kamer zdarzeniowych i IMU do detekcji IMO."""

from .calibration import GYRO_BIAS, LAG_CONST_S, R_IMU2CAM, calibrated_gyro
from .common import event_index_at_time, load_events, load_info
from .detector import (
    depth_for_events,
    detect_imo,
    detect_imo_iwe_peak,
    iwe_contrast_stats,
    regions_for_frame,
    residual_map,
)
from .epipolar import (
    build_polarity_time_surfaces,
    build_time_surface,
    cluster_normal_flow_cheirality,
    detect_imo_v2,
    epipolar_direction,
    estimate_foe_normal_flow,
    filter_clusters_normal_flow,
    imu_is_stationary,
)
from .geometry import UndistortLUT, nlerp, rodrigues_batch, undistort
from .kinematics import CLASSES, kinematics, world_pose, load_tracks, pose_series
from .rotcomp import (
    AdaptiveWindowConfig,
    estimate_imu_lag,
    generate_adaptive_windows,
    generate_fixed_windows,
    gt_rot_matrices,
    gt_warp,
    iwe,
    prep_window,
    rot_matrices,
    warp,
    warp_translation,
)

__version__ = "0.1.0"
__all__ = [
    "load_info",
    "load_events",
    "event_index_at_time",
    "R_IMU2CAM",
    "GYRO_BIAS",
    "LAG_CONST_S",
    "calibrated_gyro",
    "undistort",
    "UndistortLUT",
    "rodrigues_batch",
    "nlerp",
    "prep_window",
    "AdaptiveWindowConfig",
    "estimate_imu_lag",
    "generate_adaptive_windows",
    "generate_fixed_windows",
    "rot_matrices",
    "warp",
    "iwe",
    "gt_rot_matrices",
    "gt_warp",
    "warp_translation",
    "CLASSES",
    "world_pose",
    "load_tracks",
    "pose_series",
    "kinematics",
    "detect_imo",
    "detect_imo_iwe_peak",
    "iwe_contrast_stats",
    "residual_map",
    "regions_for_frame",
    "depth_for_events",
    "build_time_surface",
    "build_polarity_time_surfaces",
    "cluster_normal_flow_cheirality",
    "detect_imo_v2",
    "epipolar_direction",
    "estimate_foe_normal_flow",
    "imu_is_stationary",
    "filter_clusters_normal_flow",
]
