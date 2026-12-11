"""Pure-CPU MuJoCo Physics -> Pure-CUDA SpatialRT Rendering Bridge (ZERO EGL / ZERO Xid 109).

Extracts all visible visual geometry (MESH, BOX, SPHERE, CYLINDER, CAPSULE,
ELLIPSOID, PLANE) and material/texture albedo colors from a MuJoCo ``MjModel``,
separates static kitchen architecture from dynamic robot/articulated/object
bodies, and renders upright ``(H, W, 3)`` ``uint8`` RGB camera observations via
SpatialRT's pure-CUDA tiled rasterizer without ever loading OpenGL, EGL, Vulkan,
or OSMesa.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import tempfile
from typing import Any, Sequence

import numpy as np

from .safety import assert_pure_compute_environment

CAMERAS: tuple[str, ...] = (
    "robot0_agentview_left",
    "robot0_agentview_right",
    "robot0_eye_in_hand",
)

# Column transform from MuJoCo camera axes (+X right, +Y up, -Z forward)
# to ROS camera axes (+X forward, +Y left, +Z up):
#   R_ros = R_mj @ _MJ_TO_ROS_BASIS
#   col 0 (+X_ros = fwd)  = -col 2 (-Z_mj)
#   col 1 (+Y_ros = left) = -col 0 (-X_mj)
#   col 2 (+Z_ros = up)   = +col 1 (+Y_mj)
_MJ_TO_ROS_BASIS: np.ndarray = np.array(
    [
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)

# MuJoCo geom type integer constants (matches mujoco.mjtGeom across 2.x/3.x)
_MJGEOM_PLANE = 0
_MJGEOM_SPHERE = 2
_MJGEOM_CAPSULE = 3
_MJGEOM_ELLIPSOID = 4
_MJGEOM_CYLINDER = 5
_MJGEOM_BOX = 6
_MJGEOM_MESH = 7


def _unwrap_mj_model(model: Any) -> Any:
    return getattr(model, "_model", model)


def _unwrap_mj_data(data: Any) -> Any:
    return getattr(data, "_data", data)


def rotmat_to_quat_wxyz(rotmat: np.ndarray) -> np.ndarray:
    """Convert a 3x3 proper rotation matrix to a canonical unit quaternion (w, x, y, z)."""
    R = np.asarray(rotmat, dtype=np.float64).reshape(3, 3)
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(max(1.0 + R[0, 0] - R[1, 1] - R[2, 2], 1e-12)) * 2.0
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(max(1.0 + R[1, 1] - R[0, 0] - R[2, 2], 1e-12)) * 2.0
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(max(1.0 + R[2, 2] - R[0, 0] - R[1, 1], 1e-12)) * 2.0
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qw, qx, qy, qz], dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    q /= norm
    if q[0] < 0.0:
        q = -q
    return q


def rotmat_to_quat_xyzw(rotmat: np.ndarray) -> np.ndarray:
    """Convert a 3x3 proper rotation matrix to a canonical unit quaternion (x, y, z, w)."""
    qw, qx, qy, qz = rotmat_to_quat_wxyz(rotmat)
    return np.array([qx, qy, qz, qw], dtype=np.float64)


def quat_wxyz_to_rotmat(quat_wxyz: np.ndarray) -> np.ndarray:
    """Convert a unit quaternion (w, x, y, z) to a 3x3 float32 rotation matrix."""
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.eye(3, dtype=np.float32)
    w, x, y, z = q / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def mujoco_cam_rotmat_to_ros(cam_xmat: np.ndarray) -> np.ndarray:
    """Convert MuJoCo camera rotation matrix (+X right, +Y up, -Z fwd) to ROS (+X fwd, +Y left, +Z up)."""
    R_mj = np.asarray(cam_xmat, dtype=np.float64).reshape(3, 3)
    return R_mj @ _MJ_TO_ROS_BASIS


def mujoco_cam_to_ros(
    cam_xpos: Sequence[float] | np.ndarray,
    cam_xmat: Sequence[float] | np.ndarray,
    *,
    quat_order: str = "wxyz",
) -> tuple[np.ndarray, np.ndarray]:
    """Convert MuJoCo camera pose (cam_xpos, cam_xmat) to SpatialRT ROS (pos_m, quat).

    MuJoCo camera local axes: +X right, +Y up, -Z forward.
    ROS camera local axes:    +X forward, +Y left, +Z up.

    Args:
        cam_xpos: (3,) world camera position in meters.
        cam_xmat: (3, 3) or flat (9,) row-major MuJoCo camera rotation matrix.
        quat_order: "wxyz" (default, SpatialRT convention) or "xyzw".

    Returns:
        (pos_m, quat) as float64 numpy arrays of shapes (3,) and (4,).
    """
    pos_m = np.asarray(cam_xpos, dtype=np.float64).reshape(3).copy()
    R_ros = mujoco_cam_rotmat_to_ros(np.asarray(cam_xmat, dtype=np.float64))
    order = str(quat_order).lower()
    if order == "wxyz":
        quat = rotmat_to_quat_wxyz(R_ros)
    elif order == "xyzw":
        quat = rotmat_to_quat_xyzw(R_ros)
    else:
        raise ValueError(f"quat_order must be 'wxyz' or 'xyzw', got {quat_order!r}")
    return pos_m, quat


def fovy_to_hfov_deg(fovy_deg: float, width: int, height: int) -> float:
    """Convert MuJoCo vertical FOV (degrees) to SpatialRT horizontal FOV (degrees)."""
    fovy = float(fovy_deg) if float(fovy_deg) > 1e-3 else 45.0
    if int(width) == int(height):
        return fovy
    aspect = float(width) / max(float(height), 1.0)
    half_y = math.tan(0.5 * math.radians(fovy))
    return math.degrees(2.0 * math.atan(half_y * aspect))


def ros_cam_to_cuda_deg(pos_m: np.ndarray, rot_ros: np.ndarray) -> np.ndarray:
    """Convert ROS camera (pos_m, R_ros) to SpatialRT CUDA [cx_cm, cy_cm, cz_cm, pitch, yaw, roll].

    Handles nadir/zenith gimbal lock (e.g. downward-pointing wrist camera) cleanly so
    in-plane roll around vertical is preserved.
    """
    p = np.asarray(pos_m, dtype=np.float64).reshape(3)
    R = np.asarray(rot_ros, dtype=np.float64).reshape(3, 3)

    # Right-handed world basis vectors of the camera
    f_rh = R[:, 0]
    r_rh = -R[:, 1]
    u_rh = R[:, 2]

    # SpatialRT left-handed cm frame: (x, -y, z)
    f_lh = np.array([f_rh[0], -f_rh[1], f_rh[2]], dtype=np.float64)
    r_lh = np.array([r_rh[0], -r_rh[1], r_rh[2]], dtype=np.float64)
    u_lh = np.array([u_rh[0], -u_rh[1], u_rh[2]], dtype=np.float64)

    horiz = math.hypot(float(f_lh[0]), float(f_lh[1]))
    rad2deg = 180.0 / math.pi
    if horiz > 1e-4:
        pitch_deg = math.atan2(float(f_lh[2]), horiz) * rad2deg
        yaw_deg = math.atan2(float(f_lh[1]), float(f_lh[0])) * rad2deg
        roll_deg = math.atan2(-float(r_lh[2]), float(u_lh[2])) * rad2deg
    elif float(f_lh[2]) < 0.0:
        # Straight down (pitch = -90 deg): oc.up = (cos(y+r), sin(y+r), 0)
        pitch_deg = -90.0
        yaw_deg = 0.0
        roll_deg = math.atan2(float(u_lh[1]), float(u_lh[0])) * rad2deg
    else:
        # Straight up (pitch = +90 deg): oc.up = (-cos(r-y), sin(r-y), 0)
        pitch_deg = 90.0
        yaw_deg = 0.0
        roll_deg = math.atan2(float(u_lh[1]), -float(u_lh[0])) * rad2deg

    return np.array(
        [p[0] * 100.0, -p[1] * 100.0, p[2] * 100.0, pitch_deg, yaw_deg, roll_deg],
        dtype=np.float32,
    )


# ---------------------------------------------------------------------------
# Procedural Geom Tessellators (all 7 MuJoCo geom types)
# ---------------------------------------------------------------------------


def _subdivided_quad(
    origin: np.ndarray,
    axis_u: np.ndarray,
    axis_v: np.ndarray,
    nu: int,
    nv: int,
    uv_scale_u: float = 1.0,
    uv_scale_v: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    us = np.linspace(0.0, 1.0, nu + 1, dtype=np.float32)
    vs = np.linspace(0.0, 1.0, nv + 1, dtype=np.float32)
    uu, vv = np.meshgrid(us, vs, indexing="ij")
    verts = (
        origin.reshape(1, 3)
        + uu.reshape(-1, 1) * axis_u.reshape(1, 3)
        + vv.reshape(-1, 1) * axis_v.reshape(1, 3)
    ).astype(np.float32)
    uvs = np.stack([uu.reshape(-1) * uv_scale_u, vv.reshape(-1) * uv_scale_v], axis=1).astype(np.float32)

    stride = nv + 1
    i0 = np.arange(nu, dtype=np.int32)[:, None] * stride + np.arange(nv, dtype=np.int32)[None, :]
    i0 = i0.reshape(-1)
    i1 = i0 + stride
    i2 = i1 + 1
    i3 = i0 + 1
    tris = np.concatenate(
        [
            np.stack([i0, i1, i2], axis=1),
            np.stack([i0, i2, i3], axis=1),
        ],
        axis=0,
    ).astype(np.int32)
    return verts, tris, uvs


def _tessellate_plane(gsize: np.ndarray, *, max_cell_m: float = 0.50) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hx = float(gsize[0]) if len(gsize) > 0 and float(gsize[0]) > 1e-4 else 6.0
    hy = float(gsize[1]) if len(gsize) > 1 and float(gsize[1]) > 1e-4 else 6.0
    hx = min(hx, 12.0)
    hy = min(hy, 12.0)
    nu = max(4, min(24, int(math.ceil((2.0 * hx) / max_cell_m))))
    nv = max(4, min(24, int(math.ceil((2.0 * hy) / max_cell_m))))
    return _subdivided_quad(
        origin=np.array([-hx, -hy, 0.0], dtype=np.float32),
        axis_u=np.array([2.0 * hx, 0.0, 0.0], dtype=np.float32),
        axis_v=np.array([0.0, 2.0 * hy, 0.0], dtype=np.float32),
        nu=nu,
        nv=nv,
        uv_scale_u=max(1.0, hx),
        uv_scale_v=max(1.0, hy),
    )


def _tessellate_box(gsize: np.ndarray, *, max_cell_m: float = 0.45) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hx, hy, hz = float(gsize[0]), float(gsize[1]), float(gsize[2])
    nx = max(1, min(10, int(math.ceil((2.0 * hx) / max_cell_m))))
    ny = max(1, min(10, int(math.ceil((2.0 * hy) / max_cell_m))))
    nz = max(1, min(10, int(math.ceil((2.0 * hz) / max_cell_m))))

    faces_spec = [
        # +Z top
        (np.array([-hx, -hy, hz]), np.array([2 * hx, 0, 0]), np.array([0, 2 * hy, 0]), nx, ny),
        # -Z bottom
        (np.array([-hx, hy, -hz]), np.array([2 * hx, 0, 0]), np.array([0, -2 * hy, 0]), nx, ny),
        # +X right
        (np.array([hx, -hy, -hz]), np.array([0, 2 * hy, 0]), np.array([0, 0, 2 * hz]), ny, nz),
        # -X left
        (np.array([-hx, hy, -hz]), np.array([0, -2 * hy, 0]), np.array([0, 0, 2 * hz]), ny, nz),
        # +Y back
        (np.array([hx, hy, -hz]), np.array([-2 * hx, 0, 0]), np.array([0, 0, 2 * hz]), nx, nz),
        # -Y front
        (np.array([-hx, -hy, -hz]), np.array([2 * hx, 0, 0]), np.array([0, 0, 2 * hz]), nx, nz),
    ]
    v_parts, f_parts, uv_parts = [], [], []
    v_off = 0
    for orig, au, av, nu, nv in faces_spec:
        v, f, uv = _subdivided_quad(
            orig.astype(np.float32),
            au.astype(np.float32),
            av.astype(np.float32),
            nu,
            nv,
        )
        v_parts.append(v)
        f_parts.append(f + v_off)
        uv_parts.append(uv)
        v_off += len(v)
    return (
        np.concatenate(v_parts, axis=0),
        np.concatenate(f_parts, axis=0),
        np.concatenate(uv_parts, axis=0),
    )


def _tessellate_ellipsoid(
    rx: float,
    ry: float,
    rz: float,
    *,
    rings: int = 10,
    sectors: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    verts = [[0.0, 0.0, rz]]
    uvs = [[0.5, 1.0]]
    for r in range(1, rings):
        phi = math.pi * r / rings
        sp, cp = math.sin(phi), math.cos(phi)
        v_coord = 1.0 - float(r) / float(rings)
        for s in range(sectors):
            theta = 2.0 * math.pi * s / sectors
            verts.append([rx * sp * math.cos(theta), ry * sp * math.sin(theta), rz * cp])
            uvs.append([float(s) / float(sectors), v_coord])
    verts.append([0.0, 0.0, -rz])
    uvs.append([0.5, 0.0])

    bot = len(verts) - 1
    tris = []
    for s in range(sectors):
        ns = (s + 1) % sectors
        tris.append([0, 1 + s, 1 + ns])
    for r in range(rings - 2):
        b0 = 1 + r * sectors
        b1 = 1 + (r + 1) * sectors
        for s in range(sectors):
            ns = (s + 1) % sectors
            tris.extend([[b0 + s, b1 + s, b1 + ns], [b0 + s, b1 + ns, b0 + ns]])
    b_last = 1 + (rings - 2) * sectors
    for s in range(sectors):
        ns = (s + 1) % sectors
        tris.append([bot, b_last + ns, b_last + s])
    return (
        np.asarray(verts, dtype=np.float32),
        np.asarray(tris, dtype=np.int32),
        np.asarray(uvs, dtype=np.float32),
    )


def _tessellate_cylinder(
    radius: float,
    half_height: float,
    *,
    segs: int = 18,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ang = np.linspace(0.0, 2.0 * np.pi, segs, endpoint=False, dtype=np.float32)
    ca, sa = np.cos(ang), np.sin(ang)
    nz = max(1, min(6, int(math.ceil((2.0 * half_height) / 0.45))))
    zs = np.linspace(-half_height, half_height, nz + 1, dtype=np.float32)

    ring_verts = []
    ring_uvs = []
    for zi, zval in enumerate(zs):
        ring_verts.append(np.stack([radius * ca, radius * sa, np.full(segs, zval, dtype=np.float32)], axis=1))
        ring_uvs.append(
            np.stack(
                [
                    np.linspace(0.0, 1.0, segs, endpoint=False, dtype=np.float32),
                    np.full(segs, float(zi) / nz, dtype=np.float32),
                ],
                axis=1,
            )
        )
    verts = np.concatenate(
        ring_verts + [np.array([[0.0, 0.0, -half_height], [0.0, 0.0, half_height]], dtype=np.float32)],
        axis=0,
    )
    uvs = np.concatenate(
        ring_uvs + [np.array([[0.5, 0.0], [0.5, 1.0]], dtype=np.float32)],
        axis=0,
    )

    cb = (nz + 1) * segs
    ct = cb + 1
    top_base = nz * segs
    tris = []
    for zi in range(nz):
        b0 = zi * segs
        b1 = (zi + 1) * segs
        for i in range(segs):
            j = (i + 1) % segs
            tris.extend([[b0 + i, b0 + j, b1 + j], [b0 + i, b1 + j, b1 + i]])
    for i in range(segs):
        j = (i + 1) % segs
        tris.append([cb, j, i])
        tris.append([ct, top_base + i, top_base + j])
    return verts.astype(np.float32), np.asarray(tris, dtype=np.int32), uvs.astype(np.float32)


def _tessellate_capsule(
    radius: float,
    half_height: float,
    *,
    hemi_rings: int = 4,
    sectors: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """True capsule: cylinder of height 2*half_height capped by two hemispheres of radius."""
    verts = [[0.0, 0.0, half_height + radius]]
    uvs = [[0.5, 1.0]]

    ring_zs_rs: list[tuple[float, float, float]] = []
    # Upper hemisphere (excluding north pole, including equator at +half_height)
    for r in range(1, hemi_rings + 1):
        phi = 0.5 * math.pi * r / hemi_rings
        ring_zs_rs.append(
            (half_height + radius * math.cos(phi), radius * math.sin(phi), 1.0 - 0.25 * r / hemi_rings)
        )
    # Lower hemisphere (from equator at -half_height down to south pole exclusive)
    for r in range(0, hemi_rings):
        phi = 0.5 * math.pi + 0.5 * math.pi * r / hemi_rings
        ring_zs_rs.append(
            (-half_height + radius * math.cos(phi), radius * math.sin(phi), 0.25 - 0.25 * r / hemi_rings)
        )

    for z_val, r_val, v_coord in ring_zs_rs:
        for s in range(sectors):
            theta = 2.0 * math.pi * s / sectors
            verts.append([r_val * math.cos(theta), r_val * math.sin(theta), z_val])
            uvs.append([float(s) / float(sectors), v_coord])

    verts.append([0.0, 0.0, -half_height - radius])
    uvs.append([0.5, 0.0])

    n_rings = len(ring_zs_rs)
    bot = len(verts) - 1
    tris = []
    for s in range(sectors):
        ns = (s + 1) % sectors
        tris.append([0, 1 + s, 1 + ns])
    for r in range(n_rings - 1):
        b0 = 1 + r * sectors
        b1 = 1 + (r + 1) * sectors
        for s in range(sectors):
            ns = (s + 1) % sectors
            tris.extend([[b0 + s, b1 + s, b1 + ns], [b0 + s, b1 + ns, b0 + ns]])
    b_last = 1 + (n_rings - 1) * sectors
    for s in range(sectors):
        ns = (s + 1) % sectors
        tris.append([bot, b_last + ns, b_last + s])
    return (
        np.asarray(verts, dtype=np.float32),
        np.asarray(tris, dtype=np.int32),
        np.asarray(uvs, dtype=np.float32),
    )


def _decimate_vertex_cluster(
    verts: np.ndarray,
    faces: np.ndarray,
    v_colors: np.ndarray,
    *,
    max_tris: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast, watertight, deterministic vertex-grid clustering for oversized meshes."""
    if len(faces) <= max_tris or len(verts) < 16:
        return verts, faces, v_colors

    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    extent = np.maximum(vmax - vmin, 1e-6)
    ratio = math.sqrt(float(max_tris) / max(float(len(faces)), 1.0))
    grid_n = max(6, min(64, int(round(max(12.0, math.sqrt(len(verts)) * ratio * 1.35)))))

    for _ in range(4):
        q = np.floor((verts - vmin) / extent * float(grid_n)).astype(np.int64)
        q = np.clip(q, 0, grid_n)
        keys = q[:, 0] * ((grid_n + 1) ** 2) + q[:, 1] * (grid_n + 1) + q[:, 2]
        _, inv = np.unique(keys, return_inverse=True)
        new_n = int(inv.max()) + 1

        new_faces = inv[faces]
        keep = (
            (new_faces[:, 0] != new_faces[:, 1])
            & (new_faces[:, 1] != new_faces[:, 2])
            & (new_faces[:, 2] != new_faces[:, 0])
        )
        new_faces = new_faces[keep]
        if len(new_faces) == 0:
            grid_n = int(grid_n * 1.6) + 2
            continue

        counts = np.bincount(inv, minlength=new_n).astype(np.float32)[:, None]
        counts = np.maximum(counts, 1.0)
        new_verts = np.zeros((new_n, 3), dtype=np.float32)
        np.add.at(new_verts, inv, verts)
        new_verts /= counts

        new_cols = np.zeros((new_n, 3), dtype=np.float32)
        np.add.at(new_cols, inv, v_colors)
        new_cols /= counts

        if len(new_faces) <= int(max_tris * 1.5) or grid_n <= 6:
            if len(new_faces) > max_tris:
                e1 = new_verts[new_faces[:, 1]] - new_verts[new_faces[:, 0]]
                e2 = new_verts[new_faces[:, 2]] - new_verts[new_faces[:, 0]]
                areas = np.linalg.norm(np.cross(e1, e2), axis=1)
                top = np.argpartition(areas, -max_tris)[-max_tris:]
                new_faces = new_faces[np.sort(top)]
            return new_verts, new_faces.astype(np.int32), new_cols
        grid_n = max(6, int(grid_n * 0.72))

    return verts, faces, v_colors


# ---------------------------------------------------------------------------
# MuJoCo Material & Texture Extraction (MuJoCo 2.x & 3.2+ compatible)
# ---------------------------------------------------------------------------


def _resolve_mat_texid(mj_model: Any, mat_id: int) -> int:
    if mat_id < 0 or not hasattr(mj_model, "mat_texid"):
        return -1
    mat_texid = np.asarray(mj_model.mat_texid)
    if mat_texid.ndim == 2:
        # MuJoCo 3.2+: shape (nmat, mjNTEXROLE); role 1 is mjTEXROLE_RGB
        row = mat_texid[mat_id]
        if row.shape[0] > 1 and int(row[1]) >= 0:
            return int(row[1])
        if row.shape[0] > 0 and int(row[0]) >= 0:
            return int(row[0])
        for val in row:
            if int(val) >= 0:
                return int(val)
        return -1
    if mat_texid.ndim == 1 and mat_id < len(mat_texid):
        return int(mat_texid[mat_id])
    return -1


def _decode_texture_srgb(mj_model: Any, tex_id: int, cache: dict[int, np.ndarray | None]) -> np.ndarray | None:
    if tex_id < 0:
        return None
    if tex_id in cache:
        return cache[tex_id]

    try:
        adr = int(mj_model.tex_adr[tex_id])
        w = int(mj_model.tex_width[tex_id])
        h = int(mj_model.tex_height[tex_id])
        if w <= 0 or h <= 0:
            cache[tex_id] = None
            return None

        if hasattr(mj_model, "tex_data"):
            nch = int(mj_model.tex_nchannel[tex_id]) if hasattr(mj_model, "tex_nchannel") else 3
            raw = mj_model.tex_data
        elif hasattr(mj_model, "tex_rgb"):
            nch = 3
            raw = mj_model.tex_rgb
        else:
            cache[tex_id] = None
            return None

        need = h * w * nch
        if adr < 0 or adr + need > len(raw):
            cache[tex_id] = None
            return None

        arr = np.asarray(raw[adr : adr + need], dtype=np.uint8).reshape(h, w, nch)
        if nch >= 3:
            img = arr[:, :, :3].astype(np.float32) * (1.0 / 255.0)
        elif nch == 1:
            img = np.repeat(arr.astype(np.float32) * (1.0 / 255.0), 3, axis=2)
        else:
            img = np.concatenate(
                [arr[:, :, :2].astype(np.float32), arr[:, :, :1].astype(np.float32)],
                axis=2,
            ) * (1.0 / 255.0)
        cache[tex_id] = img
        return img
    except Exception:  # noqa: BLE001
        cache[tex_id] = None
        return None


def _sample_texture_at_uvs(
    tex_img: np.ndarray,
    uvs: np.ndarray,
    texrepeat: tuple[float, float] = (1.0, 1.0),
) -> np.ndarray:
    h, w, _ = tex_img.shape
    ru = float(texrepeat[0]) if abs(float(texrepeat[0])) > 1e-4 else 1.0
    rv = float(texrepeat[1]) if abs(float(texrepeat[1])) > 1e-4 else 1.0
    u = np.mod(uvs[:, 0] * ru, 1.0)
    v = np.mod(uvs[:, 1] * rv, 1.0)
    ix = np.clip(np.floor(u * (w - 1) + 0.5).astype(np.int32), 0, w - 1)
    iy = np.clip(np.floor((1.0 - v) * (h - 1) + 0.5).astype(np.int32), 0, h - 1)
    return tex_img[iy, ix]


def _extract_mesh_vertex_uvs(
    mj_model: Any,
    mesh_id: int,
    v_num: int,
    f_adr: int,
    f_num: int,
    faces: np.ndarray,
) -> np.ndarray | None:
    if not hasattr(mj_model, "mesh_texcoordnum") or not hasattr(mj_model, "mesh_texcoord"):
        return None
    tc_num = int(mj_model.mesh_texcoordnum[mesh_id])
    if tc_num <= 0:
        return None
    tc_adr = int(mj_model.mesh_texcoordadr[mesh_id])
    texcoords = np.asarray(mj_model.mesh_texcoord[tc_adr : tc_adr + tc_num], dtype=np.float32)
    if texcoords.ndim == 1:
        texcoords = texcoords.reshape(-1, 2)

    if hasattr(mj_model, "mesh_facetexcoord"):
        ftc = np.asarray(mj_model.mesh_facetexcoord[f_adr : f_adr + f_num], dtype=np.int32).reshape(-1, 3)
        valid = (ftc >= 0) & (ftc < tc_num)
        if np.any(valid):
            v_uv = np.zeros((v_num, 2), dtype=np.float32)
            v_cnt = np.zeros((v_num, 1), dtype=np.float32)
            flat_v = faces.reshape(-1)
            flat_t = ftc.reshape(-1)
            flat_ok = valid.reshape(-1) & (flat_v >= 0) & (flat_v < v_num)
            if np.any(flat_ok):
                np.add.at(v_uv, flat_v[flat_ok], texcoords[flat_t[flat_ok]])
                np.add.at(v_cnt, flat_v[flat_ok], 1.0)
                return v_uv / np.maximum(v_cnt, 1.0)

    if tc_num == v_num:
        return texcoords
    return None


def _compute_geom_colors_and_roughness(
    mj_model: Any,
    gi: int,
    n_verts: int,
    uvs: np.ndarray | None,
    tex_cache: dict[int, np.ndarray | None],
) -> tuple[np.ndarray, float] | None:
    """Return (linear_vertex_rgb [V, 3], roughness) or None if geom is transparent."""
    mat_id = int(mj_model.geom_matid[gi]) if hasattr(mj_model, "geom_matid") else -1
    if mat_id >= 0 and hasattr(mj_model, "mat_rgba") and mat_id < len(mj_model.mat_rgba):
        rgba = np.asarray(mj_model.mat_rgba[mat_id], dtype=np.float32)
        shininess = float(mj_model.mat_shininess[mat_id]) if hasattr(mj_model, "mat_shininess") else 0.5
        roughness = float(np.clip(0.82 - 0.52 * shininess, 0.18, 0.88))
    else:
        rgba = np.asarray(mj_model.geom_rgba[gi], dtype=np.float32)
        roughness = 0.45

    if float(rgba[3]) < 0.05:
        return None

    base_srgb = np.clip(rgba[:3], 0.0, 1.0)
    tex_id = _resolve_mat_texid(mj_model, mat_id)
    tex_img = _decode_texture_srgb(mj_model, tex_id, tex_cache)

    if tex_img is not None:
        texrepeat = (1.0, 1.0)
        if mat_id >= 0 and hasattr(mj_model, "mat_texrepeat") and mat_id < len(mj_model.mat_texrepeat):
            tr = mj_model.mat_texrepeat[mat_id]
            texrepeat = (float(tr[0]), float(tr[1]))
        if uvs is not None and len(uvs) == n_verts:
            sampled = _sample_texture_at_uvs(tex_img, uvs, texrepeat)
            v_srgb = np.clip(sampled * base_srgb.reshape(1, 3), 0.0, 1.0)
        else:
            mean_rgb = tex_img.reshape(-1, 3).mean(axis=0)
            v_srgb = np.tile(np.clip(mean_rgb * base_srgb, 0.0, 1.0), (n_verts, 1))
    else:
        v_srgb = np.tile(base_srgb, (n_verts, 1))

    # SpatialRT PBR shader expects linear RGB in v_col (then applies ACES + pow(1/2.2))
    v_lin = np.power(np.clip(v_srgb, 0.0, 1.0), 2.2).astype(np.float32)
    return v_lin, roughness


def _extract_geom_mesh_local(
    mj_model: Any,
    gi: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None] | None:
    """Extract (verts [V,3], faces [F,3], uvs [V,2]|None) in geom-local frame."""
    gtype = int(mj_model.geom_type[gi])
    gsize = np.asarray(mj_model.geom_size[gi], dtype=np.float64)

    if gtype == _MJGEOM_MESH:
        mesh_id = int(mj_model.geom_dataid[gi])
        if mesh_id < 0:
            return None
        v_adr = int(mj_model.mesh_vertadr[mesh_id])
        v_num = int(mj_model.mesh_vertnum[mesh_id])
        f_adr = int(mj_model.mesh_faceadr[mesh_id])
        f_num = int(mj_model.mesh_facenum[mesh_id])
        if v_num <= 0 or f_num <= 0:
            return None
        verts = np.asarray(mj_model.mesh_vert[v_adr : v_adr + v_num], dtype=np.float32).copy()
        faces = np.asarray(mj_model.mesh_face[f_adr : f_adr + f_num], dtype=np.int32).copy()
        uvs = _extract_mesh_vertex_uvs(mj_model, mesh_id, v_num, f_adr, f_num, faces)
        return verts, faces, uvs
    if gtype == _MJGEOM_BOX:
        return _tessellate_box(gsize)
    if gtype == _MJGEOM_SPHERE:
        r = max(float(gsize[0]), 1e-4)
        return _tessellate_ellipsoid(r, r, r)
    if gtype == _MJGEOM_ELLIPSOID:
        rx = max(float(gsize[0]), 1e-4)
        ry = max(float(gsize[1]), 1e-4)
        rz = max(float(gsize[2]), 1e-4)
        return _tessellate_ellipsoid(rx, ry, rz)
    if gtype == _MJGEOM_CYLINDER:
        return _tessellate_cylinder(max(float(gsize[0]), 1e-4), max(float(gsize[1]), 1e-4))
    if gtype == _MJGEOM_CAPSULE:
        return _tessellate_capsule(max(float(gsize[0]), 1e-4), max(float(gsize[1]), 1e-4))
    if gtype == _MJGEOM_PLANE:
        return _tessellate_plane(gsize)
    return None


def _classify_static_vs_dynamic_bodies(mj_model: Any) -> tuple[set[int], list[int]]:
    """Split MuJoCo body IDs into immovable static bodies vs articulated/dynamic bodies."""
    nbody = int(mj_model.nbody)
    parent = np.asarray(mj_model.body_parentid, dtype=np.int32)
    jntnum = np.asarray(mj_model.body_jntnum, dtype=np.int32)
    mocapid = (
        np.asarray(mj_model.body_mocapid, dtype=np.int32)
        if hasattr(mj_model, "body_mocapid")
        else np.full((nbody,), -1, dtype=np.int32)
    )

    is_dynamic = np.zeros((nbody,), dtype=bool)
    for bid in range(1, nbody):
        cur = bid
        while cur > 0:
            if jntnum[cur] > 0 or mocapid[cur] >= 0:
                is_dynamic[bid] = True
                break
            nxt = int(parent[cur])
            if nxt == cur:
                break
            cur = nxt

    static_ids = {bid for bid in range(nbody) if not is_dynamic[bid]}
    dynamic_ids = [bid for bid in range(1, nbody) if is_dynamic[bid]]
    return static_ids, dynamic_ids


def _ensure_ambient_capsule(cache_dir: str | Path | None = None) -> Path:
    """Create a tiny 1-probe far-depth indoor ambient SpatialRT capsule (<2 KB, zero raycasting)."""
    root = Path(cache_dir) if cache_dir is not None else Path(tempfile.gettempdir())
    root.mkdir(parents=True, exist_ok=True)
    cap_path = root / "spatialrt_mujoco_ambient_sky_v1.npz"
    if cap_path.is_file():
        return cap_path
    probes_pos_m = np.array([[0.0, 0.0, 1.5]], dtype=np.float32)
    probes_pos_cm = np.array([[0.0, 0.0, 150.0]], dtype=np.float32)
    # Soft warm indoor ambient ceiling/wall backdrop
    probes_rgb_u8 = np.full((1, 6, 8, 8, 3), [214, 212, 206], dtype=np.uint8)
    probes_rad_cm = np.full((1, 6, 8, 8), 5000.0, dtype=np.float32)
    tmp_path = root / f".spatialrt_mujoco_ambient_sky_v1.{os.getpid()}.tmp.npz"
    np.savez(
        tmp_path,
        probes_pos_m=probes_pos_m,
        probes_pos_cm=probes_pos_cm,
        probes_rgb_u8=probes_rgb_u8,
        probes_rad_cm=probes_rad_cm,
    )
    os.replace(tmp_path, cap_path)
    return cap_path


def extract_mujoco_scene_to_registry(
    mj_model: Any,
    mj_data: Any | None = None,
    *,
    include_visual_groups: tuple[int, ...] = (1, 2),
    alpha_threshold: float = 0.05,
    max_tris_per_mesh: int = 2000,
) -> tuple[Any, list[int], bool, dict[str, int]]:
    """Extract all visible MuJoCo geoms into a SpatialRT DynamicMeshRegistry.

    Dynamic bodies (robot links, articulated doors/drawers, manipulable objects) are
    added FIRST (indices 0 .. L_dyn - 1) so they have priority in SpatialRT's per-tile
    triangle buffer. Static world/kitchen geoms are merged into a single identity-posed
    static link appended at index L_dyn.

    Returns:
        (registry, dynamic_body_ids, has_static_link, stats)
    """
    import mujoco
    from spatialrt import DynamicMeshRegistry

    model = _unwrap_mj_model(mj_model)
    data = _unwrap_mj_data(mj_data) if mj_data is not None else None
    if data is None:
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

    ngeom = int(model.ngeom)
    groups = set(int(g) for g in include_visual_groups)

    def _collect_visible_geoms(allowed_groups: set[int]) -> list[int]:
        vis: list[int] = []
        for gi in range(ngeom):
            if int(model.geom_group[gi]) not in allowed_groups:
                continue
            mat_id = int(model.geom_matid[gi]) if hasattr(model, "geom_matid") else -1
            if mat_id >= 0 and mat_id < len(model.mat_rgba):
                alpha = float(model.mat_rgba[mat_id][3])
            else:
                alpha = float(model.geom_rgba[gi][3])
            if alpha < alpha_threshold:
                continue
            vis.append(gi)
        return vis

    visible_geoms = _collect_visible_geoms(groups)
    # Fallback for minimal MuJoCo XMLs where all geoms default to group 0
    if not visible_geoms and 0 not in groups:
        visible_geoms = _collect_visible_geoms(groups | {0})

    static_body_ids, dynamic_body_ids = _classify_static_vs_dynamic_bodies(model)
    by_body: dict[int, list[int]] = {}
    for gi in visible_geoms:
        bid = int(model.geom_bodyid[gi])
        by_body.setdefault(bid, []).append(gi)

    reg = DynamicMeshRegistry()
    tex_cache: dict[int, np.ndarray | None] = {}
    kept_dynamic_bodies: list[int] = []
    total_geoms_kept = 0

    # 1. Dynamic bodies FIRST (robot links, articulated kitchen fixtures, movable objects)
    for bid in dynamic_body_ids:
        g_list = by_body.get(bid)
        if not g_list:
            continue
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"mj_body_{bid}"
        v_parts: list[np.ndarray] = []
        f_parts: list[np.ndarray] = []
        c_parts: list[np.ndarray] = []
        r_parts: list[np.ndarray] = []
        v_off = 0

        for gi in g_list:
            extracted = _extract_geom_mesh_local(model, gi)
            if extracted is None:
                continue
            gv, gf, guv = extracted
            col_res = _compute_geom_colors_and_roughness(model, gi, len(gv), guv, tex_cache)
            if col_res is None:
                continue
            v_lin, rough = col_res
            if int(model.geom_type[gi]) == _MJGEOM_MESH and len(gf) > max_tris_per_mesh:
                gv, gf, v_lin = _decimate_vertex_cluster(gv, gf, v_lin, max_tris=max_tris_per_mesh)

            gpos = np.asarray(model.geom_pos[gi], dtype=np.float32)
            grot = quat_wxyz_to_rotmat(model.geom_quat[gi])
            gv_body = gv @ grot.T + gpos
            v_parts.append(gv_body)
            f_parts.append(gf + v_off)
            c_parts.append(v_lin)
            r_parts.append(np.full((len(gv_body),), rough, dtype=np.float32))
            v_off += len(gv_body)
            total_geoms_kept += 1

        if v_parts:
            reg.add_link_mesh(
                np.concatenate(v_parts, axis=0),
                np.concatenate(f_parts, axis=0),
                vertex_colors_rgb=np.concatenate(c_parts, axis=0),
                vertex_roughness=np.concatenate(r_parts, axis=0),
                name=bname,
            )
            kept_dynamic_bodies.append(bid)

    # 2. Static world/kitchen geoms baked into ONE world-frame link at identity pose
    sv_parts: list[np.ndarray] = []
    sf_parts: list[np.ndarray] = []
    sc_parts: list[np.ndarray] = []
    sr_parts: list[np.ndarray] = []
    sv_off = 0

    for bid in sorted(static_body_ids):
        for gi in by_body.get(bid, ()):
            extracted = _extract_geom_mesh_local(model, gi)
            if extracted is None:
                continue
            gv, gf, guv = extracted
            col_res = _compute_geom_colors_and_roughness(model, gi, len(gv), guv, tex_cache)
            if col_res is None:
                continue
            v_lin, rough = col_res
            if int(model.geom_type[gi]) == _MJGEOM_MESH and len(gf) > max_tris_per_mesh:
                gv, gf, v_lin = _decimate_vertex_cluster(gv, gf, v_lin, max_tris=max_tris_per_mesh)

            g_xpos = np.asarray(data.geom_xpos[gi], dtype=np.float32)
            g_xmat = np.asarray(data.geom_xmat[gi], dtype=np.float32).reshape(3, 3)
            gv_world = gv @ g_xmat.T + g_xpos
            sv_parts.append(gv_world)
            sf_parts.append(gf + sv_off)
            sc_parts.append(v_lin)
            sr_parts.append(np.full((len(gv_world),), rough, dtype=np.float32))
            sv_off += len(gv_world)
            total_geoms_kept += 1

    has_static_link = bool(sv_parts)
    if has_static_link:
        reg.add_link_mesh(
            np.concatenate(sv_parts, axis=0),
            np.concatenate(sf_parts, axis=0),
            vertex_colors_rgb=np.concatenate(sc_parts, axis=0),
            vertex_roughness=np.concatenate(sr_parts, axis=0),
            name="mj_static_world",
        )

    md = reg.build_dict()
    stats = {
        "visible_geoms": total_geoms_kept,
        "dynamic_bodies": len(kept_dynamic_bodies),
        "static_link": int(has_static_link),
        "num_links": int(md["num_links"]),
        "num_verts": int(md["num_verts"]),
        "num_tris": int(md["num_tris"]),
    }
    return reg, kept_dynamic_bodies, has_static_link, stats


class MuJoCoSpatialRTBridge:
    """Pure-CUDA SpatialRT renderer attached to a pure-CPU MuJoCo simulation.

    Zero OpenGL / EGL / Vulkan contexts are ever created. Supports multi-camera
    ``(H, W, 3)`` ``uint8`` upright RGB rendering at high throughput on H200/A100/H100.
    """

    def __init__(
        self,
        mj_model: Any,
        mj_data: Any | None = None,
        *,
        camera_names: Sequence[str] = CAMERAS,
        width: int = 256,
        height: int = 256,
        device: str = "cuda:0",
        include_visual_groups: tuple[int, ...] = (1, 2),
        alpha_threshold: float = 0.05,
        max_tris_per_mesh: int = 2000,
        exposure_scale: float = 1.0,
        capsule_path: str | Path | None = None,
        enforce_pure_compute: bool = True,
    ) -> None:
        if enforce_pure_compute:
            self.pure_compute_receipt = assert_pure_compute_environment()
        else:
            self.pure_compute_receipt = {"pure_compute_verified": False}

        import torch

        self._torch = torch
        self.device = torch.device(device)
        self.camera_names = tuple(str(c) for c in camera_names)
        self.width = int(width)
        self.height = int(height)
        self.include_visual_groups = tuple(int(g) for g in include_visual_groups)
        self.alpha_threshold = float(alpha_threshold)
        self.max_tris_per_mesh = int(max_tris_per_mesh)
        self.exposure_scale = float(exposure_scale)
        self.capsule_path = Path(capsule_path) if capsule_path is not None else _ensure_ambient_capsule()

        self._model_id: int | None = None
        self._cam_ids: dict[str, int] = {}
        self._cam_hfov: dict[str, float] = {}
        self._fov_groups: list[tuple[float, list[str], Any]] = []
        self._dynamic_body_ids: list[int] = []
        self._has_static_link: bool = False
        self._num_links: int = 1
        self._poses_cpu: np.ndarray = np.zeros((1, 1, 7), dtype=np.float32)
        self.scene_stats: dict[str, int] = {}

        self.sync_model(mj_model, mj_data)

    def sync_model(self, mj_model: Any, mj_data: Any | None = None, *, force: bool = False) -> dict[str, int]:
        """(Re)build GPU mesh buffers and camera sensors when MuJoCo recreates MjModel (e.g. hard_reset)."""
        import mujoco
        from spatialrt import SplitSpaceCameraCfg, SplitSpaceSensor

        model = _unwrap_mj_model(mj_model)
        if not force and self._model_id == id(model) and self._fov_groups:
            return dict(self.scene_stats)

        reg, dyn_ids, has_static, stats = extract_mujoco_scene_to_registry(
            model,
            mj_data,
            include_visual_groups=self.include_visual_groups,
            alpha_threshold=self.alpha_threshold,
            max_tris_per_mesh=self.max_tris_per_mesh,
        )
        self._dynamic_body_ids = dyn_ids
        self._has_static_link = has_static
        self._num_links = int(stats["num_links"])
        self.scene_stats = stats
        self._model_id = id(model)

        self._poses_cpu = np.zeros((1, self._num_links, 7), dtype=np.float32)
        self._poses_cpu[:, :, 3] = 1.0  # identity qw = 1

        # Resolve camera IDs and horizontal FOVs from MjModel
        self._cam_ids = {}
        self._cam_hfov = {}
        grouped: dict[float, list[str]] = {}
        for cname in self.camera_names:
            cid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cname))
            if cid < 0:
                raise KeyError(f"Camera {cname!r} not found in MuJoCo model (ncam={int(model.ncam)})")
            self._cam_ids[cname] = cid
            fovy = float(model.cam_fovy[cid]) if cid < len(model.cam_fovy) else 45.0
            hfov = round(fovy_to_hfov_deg(fovy, self.width, self.height), 3)
            self._cam_hfov[cname] = hfov
            grouped.setdefault(hfov, []).append(cname)

        # Build one SplitSpaceSensor per unique FOV sharing GPU geometry buffers (0 extra VRAM)
        self._fov_groups = []
        shared_tensors: dict[str, Any] | None = None
        for hfov, cnames in grouped.items():
            k = len(cnames)
            cfg = SplitSpaceCameraCfg(
                capsule_path=self.capsule_path,
                width=self.width,
                height=self.height,
                fov_deg=float(hfov),
                offset_pos=(0.0, 0.0, 0.0),
                offset_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                convention="ros",
                exposure_scale=self.exposure_scale,
                contact_shadow=False,
                cams_per_world=k,
            )
            sensor = SplitSpaceSensor(
                cfg=cfg,
                num_envs=k,
                device=self.device,
                dynamic_meshes=reg,
                shared_scene_tensors=shared_tensors,
            )
            if shared_tensors is None:
                shared_tensors = sensor.export_shared_tensors()
            self._fov_groups.append((hfov, cnames, sensor))

        return dict(self.scene_stats)

    def _pack_lh_poses_gpu(self, mj_data: Any):
        from spatialrt import SplitSpaceSensor

        data = _unwrap_mj_data(mj_data)
        if self._dynamic_body_ids:
            idx = self._dynamic_body_ids
            self._poses_cpu[0, : len(idx), :3] = data.xpos[idx]
            self._poses_cpu[0, : len(idx), 3:7] = data.xquat[idx]
        if self._has_static_link:
            s_idx = len(self._dynamic_body_ids)
            self._poses_cpu[0, s_idx, :3] = 0.0
            self._poses_cpu[0, s_idx, 3] = 1.0
            self._poses_cpu[0, s_idx, 4:7] = 0.0
        poses_t = self._torch.from_numpy(self._poses_cpu).to(self.device, non_blocking=False)
        return SplitSpaceSensor.convert_rh_links_to_cuda(poses_t)

    def render_cameras(
        self,
        mj_data: Any,
        camera_names: Sequence[str] | None = None,
    ) -> dict[str, np.ndarray]:
        """Render upright uint8 (H, W, 3) RGB images for all configured (or requested) cameras."""
        data = _unwrap_mj_data(mj_data)
        requested = set(camera_names) if camera_names is not None else set(self.camera_names)
        lh_poses = self._pack_lh_poses_gpu(data)

        images: dict[str, np.ndarray] = {}
        for _hfov, cnames, sensor in self._fov_groups:
            active_cnames = [c for c in cnames if c in requested]
            if not active_cnames:
                continue
            cam_deg_list = []
            for cname in active_cnames:
                cid = self._cam_ids[cname]
                pos_m = data.cam_xpos[cid]
                R_ros = mujoco_cam_rotmat_to_ros(data.cam_xmat[cid])
                cam_deg_list.append(ros_cam_to_cuda_deg(pos_m, R_ros))
            cam_deg_np = np.stack(cam_deg_list, axis=0).astype(np.float32)
            cam_deg_gpu = self._torch.from_numpy(cam_deg_np).to(self.device)
            rgb_gpu = sensor.render_raw_cuda(
                cam_deg_gpu,
                lh_poses_gpu=lh_poses,
                rgbd=False,
                cams_per_world=len(active_cnames),
            )
            rgb_np = rgb_gpu.detach().cpu().numpy()
            for idx, cname in enumerate(active_cnames):
                images[cname] = np.ascontiguousarray(rgb_np[idx], dtype=np.uint8)

        ordered = camera_names if camera_names is not None else self.camera_names
        return {c: images[c] for c in ordered if c in images}

    def render_camera(self, mj_data: Any, camera_name: str) -> np.ndarray:
        """Render a single camera view as upright uint8 (H, W, 3) RGB."""
        return self.render_cameras(mj_data, camera_names=(camera_name,))[camera_name]

    def close(self) -> None:
        self._fov_groups.clear()
        self._model_id = None


__all__ = [
    "CAMERAS",
    "MuJoCoSpatialRTBridge",
    "extract_mujoco_scene_to_registry",
    "fovy_to_hfov_deg",
    "mujoco_cam_rotmat_to_ros",
    "mujoco_cam_to_ros",
    "quat_wxyz_to_rotmat",
    "ros_cam_to_cuda_deg",
    "rotmat_to_quat_wxyz",
    "rotmat_to_quat_xyzw",
]
