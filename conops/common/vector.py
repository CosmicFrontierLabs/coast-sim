from collections.abc import Callable, Sequence
from math import sin
from typing import cast

import numpy as np
import numpy.typing as npt
from pyproj import Geod

from .numerics import (
    FULL_TURN_DEG,
    NEGLIGIBLE_NORM,
    POLE_NORM,
    ROLL_TOLERANCE_DEG,
    ROUNDOFF,
)

_SLERP_LINEAR_DOT = 0.9995
"""Quaternions whose dot product exceeds this are blended linearly, where
spherical interpolation would divide by a vanishing sine."""

_HALF_TURN_DOT = 1e-6
"""Two unit quaternions whose dot product is no larger than this in size are
half a turn apart: the rotation between them is 180 degrees either way round,
to within about a ten-thousandth of a degree. An attitude converted to and
from right ascension, declination and roll near a pole is only good to about
1e-8 here, so a tighter band would leave the choice to that error."""

_HALF_TURN_AXIS_MIN = 1e-6
"""The smallest component of a half turn's axis that decides which way round
the turn goes (see :func:`shorter_arc_sign`)."""
_NO_ROTATION_RAD = 1e-6
"""An arc shorter than this, in radians, is no rotation."""
_LINEAR_ARC_RAD = 0.01
"""An arc shorter than this, in radians, is sampled by linear interpolation."""


def radec2vec(ra: float, dec: float) -> npt.NDArray[np.float64]:
    """Convert RA/Dec angle (in radians) to a vector"""

    v1 = np.cos(dec) * np.cos(ra)
    v2 = np.cos(dec) * np.sin(ra)
    v3 = np.sin(dec)

    return np.array([v1, v2, v3], dtype=np.float64)


def _zero_roll_body_axes(
    ra: float, dec: float
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    """Return body +X/+Y/+Z in ECI at zero roll.

    Body +Z follows projected celestial north away from the poles.  The
    analytical continuation preserves the RA-based Euler convention at the
    poles, where that projection is otherwise undefined.
    """
    cra, sra = np.cos(ra), np.sin(ra)
    cdec, sdec = np.cos(dec), np.sin(dec)
    x_hat = np.array([cdec * cra, cdec * sra, sdec], dtype=np.float64)
    y_hat = np.array([-sra, cra, 0.0], dtype=np.float64)
    z_hat = np.array([-sdec * cra, -sdec * sra, cdec], dtype=np.float64)
    return x_hat, y_hat, z_hat


def scbodyvector(
    ra: float, dec: float, roll: float, eciarr: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Express an ECI vector in the spacecraft body frame.

    ``roll`` is a right-handed physical spacecraft rotation about body +X.
    The ECI-to-body direction-cosine matrix therefore applies its inverse,
    ``R_x(-roll)``.
    """

    # Precalculate, to cut by half the number of trig commands we do (optimising)
    croll = np.cos(roll)
    sroll = np.sin(roll)
    cra = np.cos(ra)
    sra = np.sin(ra)
    cdec = np.cos(-dec)
    sdec = np.sin(-dec)

    # Direction Cosine matrix (new sleeker version)
    rot1: npt.NDArray[np.float64] = np.array(
        ((1, 0, 0), (0, croll, sroll), (0, -sroll, croll))
    )
    rot2: npt.NDArray[np.float64] = np.array(
        ((cdec, 0, -sdec), (0, 1, 0), (sdec, 0, cdec))
    )
    rot3: npt.NDArray[np.float64] = np.array(((cra, sra, 0), (-sra, cra, 0), (0, 0, 1)))

    # Multiply them all up
    a: npt.NDArray[np.float64] = np.dot(rot1, rot2)
    b: npt.NDArray[np.float64] = np.dot(a, rot3)
    body: npt.NDArray[np.float64] = np.dot(b, eciarr)
    return body


def scbodyvectors(
    attitudes: npt.NDArray[np.float64], eciarr: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """:func:`scbodyvector` for many samples at once, row by row."""
    attitudes = np.asarray(attitudes, dtype=np.float64).reshape(-1, 3)
    eciarr = np.asarray(eciarr, dtype=np.float64).reshape(-1, 3)
    ra, dec, roll = attitudes[:, 0], attitudes[:, 1], attitudes[:, 2]
    croll, sroll = np.cos(roll), np.sin(roll)
    cra, sra = np.cos(ra), np.sin(ra)
    cdec, sdec = np.cos(-dec), np.sin(-dec)
    zero, one = np.zeros_like(ra), np.ones_like(ra)
    rot1 = np.stack(
        [
            np.stack([one, zero, zero], axis=1),
            np.stack([zero, croll, sroll], axis=1),
            np.stack([zero, -sroll, croll], axis=1),
        ],
        axis=1,
    )
    rot2 = np.stack(
        [
            np.stack([cdec, zero, -sdec], axis=1),
            np.stack([zero, one, zero], axis=1),
            np.stack([sdec, zero, cdec], axis=1),
        ],
        axis=1,
    )
    rot3 = np.stack(
        [
            np.stack([cra, sra, zero], axis=1),
            np.stack([-sra, cra, zero], axis=1),
            np.stack([zero, zero, one], axis=1),
        ],
        axis=1,
    )
    body: npt.NDArray[np.float64] = np.einsum(
        "nij,nj->ni", np.matmul(np.matmul(rot1, rot2), rot3), eciarr
    )
    return body


def vecnorm(v: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Normalize a vector to unit length. If the vector has zero length, returns the original vector."""
    norm = np.linalg.norm(v)
    if norm < NEGLIGIBLE_NORM:
        return v  # Return original vector if it's effectively zero-length
    return v / norm


def rotvec(n: int, a: float, v: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Rotate a vector v by angle a (radians) around axis n (1=x,2=y,3=z).
    Preserves the original sign convention (rotation uses -a)."""
    if n not in (1, 2, 3):
        raise ValueError("n must be 1, 2, or 3")

    v = np.asarray(v, dtype=float).copy()
    k = np.zeros(3)
    k[n - 1] = 1.0

    c = np.cos(a)
    s = -np.sin(a)  # match original sign convention

    result: npt.NDArray[np.float64] = (
        v * c + np.cross(k, v) * s + k * (np.dot(k, v)) * (1 - c)
    )
    return result


def separation(
    one: npt.NDArray[np.float64] | list[float],
    two: npt.NDArray[np.float64] | list[float],
) -> float:
    """Calculate the angular distance between two RA,Dec values.
    Both Ra/Dec values are given as an array of form [ra,dec] where
    RA and Dec are in radians. Form of function mimics pyephem library
    version except result is simply in radians."""

    onevec = radec2vec(one[0], one[1])
    twovec = radec2vec(two[0], two[1])

    # Flatten vectors to ensure they're 1D for dot product
    onevec = np.atleast_1d(onevec).flatten().astype(float)
    twovec = np.atleast_1d(twovec).flatten().astype(float)

    # Normalize and handle degenerate zero-length vectors
    n1 = np.linalg.norm(onevec)
    n2 = np.linalg.norm(twovec)
    if n1 < NEGLIGIBLE_NORM or n2 < NEGLIGIBLE_NORM:
        # If either vector is effectively zero-length, treat separation as zero
        return 0.0

    # Compute cosine of the angle and clip to [-1, 1] to avoid rounding errors producing NaN
    cosang = np.dot(onevec / n1, twovec / n2)
    cosang = np.clip(cosang, -1.0, 1.0)

    return float(np.arccos(cosang))


def angular_separation(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    """Calculate the angular distance between two RA,Dec values in degrees."""
    ra1_rad = np.deg2rad(ra1)
    dec1_rad = np.deg2rad(dec1)
    ra2_rad = np.deg2rad(ra2)
    dec2_rad = np.deg2rad(dec2)

    sep_rad = separation([ra1_rad, dec1_rad], [ra2_rad, dec2_rad])
    return float(np.rad2deg(sep_rad))


def sort_by_angular_separation(
    candidates: Sequence[tuple[float, float]], ref_ra: float, ref_dec: float
) -> list[tuple[float, float]]:
    """Return (ra, dec) candidates ordered by ascending angular distance from a reference point."""
    return sorted(
        candidates,
        key=lambda candidate: angular_separation(
            ref_ra, ref_dec, candidate[0], candidate[1]
        ),
    )


def great_circle(
    ra1: float, dec1: float, ra2: float, dec2: float, npts: int = 100
) -> tuple[list[float], list[float]]:
    """Return Great Circle Path between two coordinates"""
    g = Geod(ellps="sphere")

    lonlats = g.npts(ra1 - 180, dec1, ra2 - 180, dec2, npts)

    ras, decs = np.array(lonlats).transpose()

    ras += 180
    ras = np.append(ra1, ras)
    ras = np.append(ras, ra2)
    decs = np.append(dec1, decs)
    decs = np.append(decs, dec2)
    return ras.tolist(), decs.tolist()


def roll_over_angle(
    angles: npt.NDArray[np.float64] | list[float],
) -> npt.NDArray[np.float64]:
    """Make a list of angles that include a roll over (e.g. 359.9 - 0.1) into a smooth distribution.

    Uses 180° threshold to ensure interpolation always takes the shortest path
    around the circle. This is critical for slew paths that cross near the poles
    where RA can change rapidly.
    """
    return np.asarray(
        np.unwrap(np.asarray(angles, dtype=np.float64), period=360.0),
        dtype=np.float64,
    )


def vec2radec(v: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Convert a vector to Ra/Dec (in radians).

    RA is always returned in [0, 2π).
    """
    # Normalize once
    norm = np.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)

    # Dec from z component
    dec = np.arcsin(v[2] / norm)

    # RA from x,y using arctan2 (handles all quadrants correctly)
    # arctan2 returns [-π, π], so add 2π and mod to get [0, 2π)
    ra = np.arctan2(v[1], v[0]) % (2 * np.pi)

    return np.array([ra, dec])


def normal_to_boresight_offset_euler_deg(
    normal: tuple[float, float, float] | npt.NDArray[np.float64],
) -> tuple[float, float, float]:
    """Convert a body-frame normal to rust-ephem boresight-offset Euler angles.

    ``rust_ephem.Constraint.boresight_offset`` uses intrinsic Z-Y-X Euler
    rotations.  Applied to local +X, that convention produces
    ``(cos(pitch) cos(yaw), cos(pitch) sin(yaw), -sin(pitch))``.  Therefore a
    body normal's positive Z component maps to negative pitch.  Roll about the
    normal is underdetermined and fixed at zero.
    """
    x, y, z = vecnorm(np.asarray(normal, dtype=np.float64))
    yaw_deg = float(np.rad2deg(np.arctan2(y, x)))
    pitch_deg = float(np.rad2deg(np.arctan2(-z, np.hypot(x, y))))
    return 0.0, pitch_deg, yaw_deg


def _unit_vector_or_none(
    vector: tuple[float, float, float] | npt.NDArray[np.float64],
) -> npt.NDArray[np.float64] | None:
    arr = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if norm < ROUNDOFF:
        return None
    return arr / norm


def _perpendicular_reference(
    axis: npt.NDArray[np.float64],
    preferred: tuple[float, float, float] | npt.NDArray[np.float64],
) -> npt.NDArray[np.float64] | None:
    for candidate in (
        preferred,
        (0.0, 0.0, 1.0),
        (0.0, 1.0, 0.0),
        (1.0, 0.0, 0.0),
    ):
        ref = _unit_vector_or_none(candidate)
        if ref is None:
            continue
        projected = ref - float(np.dot(ref, axis)) * axis
        projected_unit = _unit_vector_or_none(projected)
        if projected_unit is not None:
            return projected_unit
    return None


def attitude_from_body_axes(
    body_x_eci: tuple[float, float, float] | npt.NDArray[np.float64],
    body_z_eci: tuple[float, float, float] | npt.NDArray[np.float64],
) -> tuple[float, float, float] | None:
    """Convert body +X/+Z inertial axes to RA, Dec, and roll in degrees."""

    x_axis = _unit_vector_or_none(body_x_eci)
    if x_axis is None:
        return None
    z_axis = _perpendicular_reference(x_axis, body_z_eci)
    if z_axis is None:
        return None

    ra_rad, dec_rad = vec2radec(x_axis)
    if np.hypot(x_axis[0], x_axis[1]) < POLE_NORM:
        ra_rad = 0.0
    _, y0, z0 = _zero_roll_body_axes(float(ra_rad), float(dec_rad))
    roll_rad = float(np.arctan2(-np.dot(z_axis, y0), np.dot(z_axis, z0)))
    roll_deg = float(np.rad2deg(roll_rad) % 360.0)
    if abs(roll_deg - FULL_TURN_DEG) < ROLL_TOLERANCE_DEG:
        roll_deg = 0.0

    return (
        float(np.rad2deg(ra_rad)),
        float(np.rad2deg(dec_rad)),
        roll_deg,
    )


def body_vector_to_eci(
    ra_deg: float,
    dec_deg: float,
    roll_deg: float,
    body_vector: tuple[float, float, float] | npt.NDArray[np.float64],
) -> npt.NDArray[np.float64] | None:
    """Return a body-frame vector expressed in ECI for an RA/Dec/roll attitude.

    This is the inverse of the ``scbodyvector`` body-frame transform.
    """

    x_hat, y0, z0 = _zero_roll_body_axes(np.deg2rad(ra_deg), np.deg2rad(dec_deg))

    roll_rad = np.deg2rad(roll_deg)
    c = np.cos(roll_rad)
    s = np.sin(roll_rad)
    y_hat = y0 * c + z0 * s
    z_hat = -y0 * s + z0 * c

    body = _unit_vector_or_none(body_vector)
    if body is None:
        return None
    result: npt.NDArray[np.float64] = np.asarray(
        body[0] * x_hat + body[1] * y_hat + body[2] * z_hat,
        dtype=np.float64,
    )
    return result


def attitude_for_body_vector_tracking(
    body_vector: tuple[float, float, float] | npt.NDArray[np.float64],
    target_eci: tuple[float, float, float] | npt.NDArray[np.float64],
    *,
    reference_body: tuple[float, float, float] | npt.NDArray[np.float64] = (
        0.0,
        0.0,
        1.0,
    ),
    reference_eci: tuple[float, float, float] | npt.NDArray[np.float64] = (
        0.0,
        0.0,
        1.0,
    ),
) -> tuple[float, float, float] | None:
    """Return RA/Dec/roll that points ``body_vector`` at ``target_eci``.

    The remaining rotation about ``target_eci`` is chosen by keeping
    ``reference_body`` as close as possible to ``reference_eci`` after both are
    projected perpendicular to the tracking axis.
    """

    body_axis = _unit_vector_or_none(body_vector)
    target_axis = _unit_vector_or_none(target_eci)
    if body_axis is None or target_axis is None:
        return None

    body_ref = _perpendicular_reference(body_axis, reference_body)
    eci_ref = _perpendicular_reference(target_axis, reference_eci)
    if body_ref is None or eci_ref is None:
        return None

    body_cross = np.cross(body_axis, body_ref)
    eci_cross = np.cross(target_axis, eci_ref)
    body_basis = np.column_stack((body_axis, body_ref, body_cross))
    eci_basis = np.column_stack((target_axis, eci_ref, eci_cross))

    body_to_eci = eci_basis @ body_basis.T
    body_x_eci = body_to_eci[:, 0]
    body_z_eci = body_to_eci[:, 2]
    return attitude_from_body_axes(body_x_eci, body_z_eci)


# ---------------------------------------------------------------------------
# Quaternion utilities
# ---------------------------------------------------------------------------
# Convention: q = [w, x, y, z] (scalar-first).
# Attitude quaternion represents the rotation from ECI to spacecraft body
# frame, matching the direction-cosine convention used in scbodyvector():
#   R = R_x(-roll) @ R_y(dec) @ R_z(-ra)   (all angles in radians)
# Hamilton vector action:
#   [0, v_body] = q ⊗ [0, v_eci] ⊗ conjugate(q)
# Body X = boresight, Body Z = "up" (defines roll).


def quaternion_to_rotation_matrix(
    q: npt.ArrayLike,
) -> npt.NDArray[np.float64]:
    """Convert a finite, nonzero quaternion [w, x, y, z] to a rotation matrix."""
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (4,) or not np.all(np.isfinite(q)):
        raise ValueError("quaternion must contain four finite values")
    scale = float(np.max(np.abs(q)))
    if scale == 0.0:
        raise ValueError("quaternion must have nonzero magnitude")
    # Scaling first avoids overflow/underflow for finite, non-unit inputs.
    q = q / scale
    q = q / np.linalg.norm(q)
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rotation_matrix_to_quaternion(
    matrix: npt.ArrayLike,
) -> npt.NDArray[np.float64]:
    """Convert a rotation matrix to the unit quaternion [w, x, y, z], with
    ``w`` non-negative, that :func:`quaternion_to_rotation_matrix` maps back
    to it."""
    m = np.asarray(matrix, dtype=np.float64)
    if m.shape != (3, 3) or not np.all(np.isfinite(m)):
        raise ValueError("rotation matrix must be a finite 3x3 matrix")
    if not np.allclose(m @ m.T, np.eye(3), atol=1e-9) or np.linalg.det(m) < 0.0:
        raise ValueError("rotation matrix must be orthonormal and right-handed")
    trace = float(np.trace(m))
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        q = [
            0.25 * s,
            (m[2, 1] - m[1, 2]) / s,
            (m[0, 2] - m[2, 0]) / s,
            (m[1, 0] - m[0, 1]) / s,
        ]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        q = [
            (m[2, 1] - m[1, 2]) / s,
            0.25 * s,
            (m[0, 1] + m[1, 0]) / s,
            (m[0, 2] + m[2, 0]) / s,
        ]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q = [
            (m[0, 2] - m[2, 0]) / s,
            (m[0, 1] + m[1, 0]) / s,
            0.25 * s,
            (m[1, 2] + m[2, 1]) / s,
        ]
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q = [
            (m[1, 0] - m[0, 1]) / s,
            (m[0, 2] + m[2, 0]) / s,
            (m[1, 2] + m[2, 1]) / s,
            0.25 * s,
        ]
    quaternion = np.asarray(q, dtype=np.float64)
    quaternion /= np.linalg.norm(quaternion)
    if quaternion[0] < 0.0:
        quaternion *= -1.0
    return quaternion


def _quat_to_rot(q: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Backward-compatible private alias for quaternion rotation conversion."""
    return quaternion_to_rotation_matrix(q)


def attitude_to_quat(
    ra_deg: float, dec_deg: float, roll_deg: float
) -> npt.NDArray[np.float64]:
    """Convert spacecraft attitude (RA, Dec, Roll) in degrees to quaternion [w, x, y, z].

    ``roll`` is a right-handed physical spacecraft rotation about body +X.
    The attitude quaternion encodes the inverse ECI-to-body rotation
    ``R = R_x(-roll) @ R_y(dec) @ R_z(-ra)``. It uses the Hamilton product
    and vector action ``q * v * conjugate(q)``.
    """
    ra = np.deg2rad(ra_deg)
    dec = np.deg2rad(dec_deg)
    roll = np.deg2rad(roll_deg)
    # Elementary rotation quaternions (axis-angle: q = [cos(θ/2), axis*sin(θ/2)])
    q_z = np.array(
        [np.cos(ra / 2), 0.0, 0.0, -np.sin(ra / 2)], dtype=np.float64
    )  # R_z(-ra)
    q_y = np.array(
        [np.cos(dec / 2), 0.0, np.sin(dec / 2), 0.0], dtype=np.float64
    )  # R_y(+dec)
    q_x = np.array(
        [np.cos(roll / 2), -np.sin(roll / 2), 0.0, 0.0], dtype=np.float64
    )  # R_x(-roll)
    # Compose: q = q_x ⊗ q_y ⊗ q_z  (rightmost applied first)
    return _quat_mul(_quat_mul(q_x, q_y), q_z)


def quaternion_attitude_distance(
    ra1: float,
    dec1: float,
    roll1: float,
    ra2: float,
    dec2: float,
    roll2: float,
) -> float:
    """Return the shortest angular distance between two attitudes in degrees.

    Identical attitudes are exactly zero apart. See :func:`quaternion_distances`,
    which this shares its arithmetic with.
    """
    q1 = attitude_to_quat(ra1, dec1, roll1)
    q2 = attitude_to_quat(ra2, dec2, roll2)
    return float(quaternion_distances(q1[None, :], q2[None, :])[0, 0])


def quaternion_attitude_delta(
    ra1: float,
    dec1: float,
    roll1: float,
    ra2: float,
    dec2: float,
    roll2: float,
) -> tuple[float, tuple[float, float, float]]:
    """Return the shortest attitude rotation angle and its initial body-frame axis.

    The returned angle is in degrees and the axis is a unit vector resolved in
    the spacecraft body frame at the start of the maneuver.  This makes the
    result suitable for applying body-axis-dependent rate and acceleration
    limits.  Identical attitudes return a zero angle and a zero vector.
    """
    q1 = attitude_to_quat(ra1, dec1, roll1)
    q2 = attitude_to_quat(ra2, dec2, roll2)
    return _quaternion_delta(q1, q2)


def _quaternion_delta(
    q1: Sequence[float] | npt.NDArray[np.float64],
    q2: Sequence[float] | npt.NDArray[np.float64],
) -> tuple[float, tuple[float, float, float]]:
    """Shortest rotation and initial body axis from already-converted quaternions."""

    # Attitude quaternions map ECI into body coordinates.  q1 * conjugate(q2)
    # therefore represents the physical body rotation from attitude 1 to 2,
    # resolved in the initial body frame.
    delta = _quat_mul(q1, q2, conjugate_b=True)
    delta /= float(np.linalg.norm(delta))

    # q and -q represent the same rotation.  Choose the representative whose
    # scalar component is non-negative so the angle follows the shortest arc,
    # and at a half turn the one every body frame agrees on.
    delta = shorter_arc_sign(q1, q2) * delta

    vector_norm = float(np.linalg.norm(delta[1:]))
    angle_deg = float(
        np.rad2deg(2.0 * np.arctan2(vector_norm, max(0.0, float(delta[0]))))
    )
    if vector_norm < ROUNDOFF:
        return 0.0, (0.0, 0.0, 0.0)

    axis = delta[1:] / vector_norm
    return angle_deg, (float(axis[0]), float(axis[1]), float(axis[2]))


def quaternion_deltas(
    q1: npt.NDArray[np.float64], q2: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """:func:`_quaternion_delta` for every pair of quaternions in two arrays.

    ``q1`` is ``(P, 4)`` and ``q2`` is ``(N, 4)``. Returns the rotation angles
    in degrees, ``(P, N)``, and the initial body-frame axes, ``(P, N, 3)``,
    with a zero angle and axis where the attitudes are identical.
    """
    a = np.asarray(q1, dtype=np.float64)[:, None, :]
    b = np.asarray(q2, dtype=np.float64)[None, :, :]
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], -b[..., 1], -b[..., 2], -b[..., 3]
    delta = np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )
    delta /= np.linalg.norm(delta, axis=-1)[..., None]
    delta = np.where(delta[..., :1] < 0.0, -delta, delta)
    half_turn = np.abs(delta[..., 0]) <= _HALF_TURN_DOT
    if half_turn.any():
        # As :func:`shorter_arc_sign` chooses, one pair at a time.
        first, second = np.broadcast_arrays(a, b)[0], np.broadcast_arrays(a, b)[1]
        for index in np.argwhere(half_turn):
            pair = tuple(index)
            sign = shorter_arc_sign(first[pair], second[pair])
            raw = _quat_mul(first[pair], second[pair], conjugate_b=True)
            delta[pair] = sign * raw / float(np.linalg.norm(raw))
    vector_norm = np.linalg.norm(delta[..., 1:], axis=-1)
    angles = np.rad2deg(2.0 * np.arctan2(vector_norm, np.maximum(0.0, delta[..., 0])))
    still = vector_norm < ROUNDOFF
    angles = np.where(still, 0.0, angles)
    axes = delta[..., 1:] / np.where(still, 1.0, vector_norm)[..., None]
    axes = np.where(still[..., None], 0.0, axes)
    return angles, axes


def quaternion_distances(
    q1: npt.NDArray[np.float64], q2: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """The shortest angular distance between every pair of unit quaternions.

    ``q1`` is ``(P, 4)`` and ``q2`` is ``(N, 4)``; the result is ``(P, N)``
    degrees. For unit quaternions a quarter of the rotation angle has
    ``|q1 - q2|`` and ``|q1 + q2|`` as the sides of its right triangle, so the
    angle is ``4 * atan2(|q1 - q2|, |q1 + q2|)`` with the shorter side on top,
    which also covers ``q2`` and ``-q2`` being the same rotation. Unlike
    ``2 * acos(|q1 . q2|)`` this does not turn rounding in a dot product that
    is within an ulp of 1 into millionths of a degree: identical quaternions
    are exactly zero apart, and a tiny difference stays tiny. The arithmetic is
    elementwise and left to right, the same for any batch shape.
    """
    a = np.asarray(q1, dtype=np.float64)[:, None, :]
    b = np.asarray(q2, dtype=np.float64)[None, :, :]
    d = a - b
    s = a + b
    apart = np.sqrt(
        d[..., 0] * d[..., 0]
        + d[..., 1] * d[..., 1]
        + d[..., 2] * d[..., 2]
        + d[..., 3] * d[..., 3]
    )
    together = np.sqrt(
        s[..., 0] * s[..., 0]
        + s[..., 1] * s[..., 1]
        + s[..., 2] * s[..., 2]
        + s[..., 3] * s[..., 3]
    )
    shorter = np.minimum(apart, together)
    longer = np.maximum(apart, together)
    return cast(npt.NDArray[np.float64], np.rad2deg(4.0 * np.arctan2(shorter, longer)))


def _quat_mul(
    a: Sequence[float] | npt.NDArray[np.float64],
    b: Sequence[float] | npt.NDArray[np.float64],
    *,
    conjugate_b: bool = False,
) -> npt.NDArray[np.float64]:
    """Quaternion product a ⊗ b, optionally using b's conjugate without a copy."""
    aw, ax, ay, az = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    bw, bx, by, bz = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    if conjugate_b:
        bx, by, bz = -bx, -by, -bz
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dtype=np.float64,
    )


def quaternion_rotate_vector(
    q: tuple[float, float, float, float] | npt.NDArray[np.float64],
    vector: tuple[float, float, float] | npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Rotate a three-vector using the repository's Hamilton convention."""
    vector_array = np.asarray(vector, dtype=np.float64)
    if vector_array.shape != (3,):
        raise ValueError("vector must contain exactly three values")
    return _quat_to_rot(np.asarray(q, dtype=np.float64)) @ vector_array


def mounting_quaternion_from_boresight(
    boresight_body: tuple[float, float, float] | npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Construct a deterministic body-from-instrument mount from a boresight.

    Instrument ``+X`` is aligned with ``boresight_body`` and mounting roll is
    fixed at zero in the intrinsic Z-Y-X convention used by rust-ephem.
    """
    if _unit_vector_or_none(boresight_body) is None:
        raise ValueError("boresight must be a unit vector")
    _, pitch_deg, yaw_deg = normal_to_boresight_offset_euler_deg(boresight_body)
    pitch = np.deg2rad(pitch_deg) / 2.0
    yaw = np.deg2rad(yaw_deg) / 2.0
    pitch_quaternion = np.array(
        [np.cos(pitch), 0.0, np.sin(pitch), 0.0], dtype=np.float64
    )
    yaw_quaternion = np.array([np.cos(yaw), 0.0, 0.0, np.sin(yaw)], dtype=np.float64)
    return _quat_mul(yaw_quaternion, pitch_quaternion)


def mounted_attitude_to_quat(
    ra_deg: float,
    dec_deg: float,
    roll_deg: float,
    body_from_instrument_quaternion_wxyz: (
        tuple[float, float, float, float] | npt.NDArray[np.float64]
    ),
) -> npt.NDArray[np.float64]:
    """Return the physical body attitude for an instrument-frame pointing.

    ``ra_deg``, ``dec_deg``, and ``roll_deg`` define the target attitude in an
    instrument frame whose boresight is ``+X``. The mounting quaternion maps
    instrument-frame vectors into the physical spacecraft body frame.
    """
    instrument_from_eci = attitude_to_quat(ra_deg, dec_deg, roll_deg)
    body_from_instrument = np.asarray(
        body_from_instrument_quaternion_wxyz, dtype=np.float64
    )
    if body_from_instrument.shape != (4,):
        raise ValueError("mounting quaternion must contain exactly four values")
    norm = float(np.linalg.norm(body_from_instrument))
    if not np.isfinite(norm) or norm < ROUNDOFF:
        raise ValueError("mounting quaternion must have finite nonzero norm")
    body_from_instrument = body_from_instrument / norm
    result = _quat_mul(body_from_instrument, instrument_from_eci)
    result /= float(np.linalg.norm(result))
    if result[0] < 0.0:
        result *= -1.0
    return result


def quat_to_attitude(q: npt.NDArray[np.float64]) -> tuple[float, float, float]:
    """Convert quaternion [w, x, y, z] to (RA, Dec, Roll) in degrees.

    Inverse of attitude_to_quat().
    """
    rot = _quat_to_rot(q)
    # Row 0 of rot is the boresight (body X) direction in ECI
    bx, by, bz = float(rot[0, 0]), float(rot[0, 1]), float(rot[0, 2])
    dec_rad = float(np.arcsin(np.clip(bz, -1.0, 1.0)))
    ra_rad = float(np.arctan2(by, bx)) % (2 * np.pi)
    if np.hypot(bx, by) < POLE_NORM:
        ra_rad = 0.0

    # Row 2 of rot is the body-Z (up) direction in ECI
    body_z_eci = np.array([float(rot[2, 0]), float(rot[2, 1]), float(rot[2, 2])])
    _, y0, z0 = _zero_roll_body_axes(ra_rad, dec_rad)
    roll_rad = float(np.arctan2(-np.dot(body_z_eci, y0), np.dot(body_z_eci, z0)))

    return (
        float(np.rad2deg(ra_rad)),
        float(np.rad2deg(dec_rad)),
        float(np.rad2deg(roll_rad)),
    )


def shorter_arc_sign(
    q1: Sequence[float] | npt.NDArray[np.float64],
    q2: Sequence[float] | npt.NDArray[np.float64],
) -> float:
    """+1 or -1: the sign to give ``q2`` so that the rotation from ``q1`` to
    it is the shorter one. ``q2`` and ``-q2`` are the same attitude, reached
    by turning opposite ways about one axis.

    Away from a half turn the sign is that of the quaternions' dot product.
    At a half turn the two ways round are equally long and the dot product
    is zero but for rounding, so its sign cannot choose: rounding differs
    with the body frame the attitudes are written in, and the same physical
    slew would turn one way in one frame and the other way in another. The
    turn is chosen there from its axis in inertial coordinates, which is the
    same in every body frame: the first of the axis's x, y and z components
    that is not small is made negative. Which sign is a convention; either
    gives a valid half turn.
    """
    dot = (
        float(q1[0]) * float(q2[0])
        + float(q1[1]) * float(q2[1])
        + float(q1[2]) * float(q2[2])
        + float(q1[3]) * float(q2[3])
    )
    if abs(dot) > _HALF_TURN_DOT:
        return 1.0 if dot > 0.0 else -1.0
    # The vector part of conjugate(q1) * q2: the rotation's axis in inertial
    # coordinates. Attitude quaternions map inertial into body coordinates,
    # so a change of body frame multiplies both on the left and cancels here.
    aw, ax, ay, az = float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])
    bw, bx, by, bz = float(q2[0]), float(q2[1]), float(q2[2]), float(q2[3])
    axis = (
        aw * bx - bw * ax - (ay * bz - az * by),
        aw * by - bw * ay - (az * bx - ax * bz),
        aw * bz - bw * az - (ax * by - ay * bx),
    )
    for component in axis:
        if abs(component) > _HALF_TURN_AXIS_MIN:
            return -1.0 if component > 0.0 else 1.0
    return 1.0


def quat_slerp(
    q1: npt.NDArray[np.float64], q2: npt.NDArray[np.float64], t: float
) -> npt.NDArray[np.float64]:
    """Spherical linear interpolation between two attitude quaternions.

    Args:
        q1: Start quaternion [w, x, y, z].
        q2: End quaternion [w, x, y, z].
        t:  Interpolation parameter in [0, 1].

    Returns:
        Interpolated unit quaternion.
    """
    q1 = q1 / np.linalg.norm(q1)
    q2 = q2 / np.linalg.norm(q2)
    # Always take the shorter arc through SO(3)
    q2 = shorter_arc_sign(q1, q2) * q2
    dot = min(max(float(np.dot(q1, q2)), 0.0), 1.0)
    # atan2 resolves tiny turns without acos cancellation. Keep exact spherical
    # interpolation: normalized linear interpolation introduces a rate error.
    theta_0 = float(np.arctan2(np.linalg.norm(q2 - dot * q1), dot))
    if theta_0 == 0.0:
        return q1
    interp: npt.NDArray[np.float64] = (
        sin((1.0 - t) * theta_0) * q1 + sin(t * theta_0) * q2
    ) / sin(theta_0)
    return interp / float(np.linalg.norm(interp))


def quat_slerp_at(
    q1: npt.NDArray[np.float64],
    q2: npt.NDArray[np.float64],
    ts: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """:func:`quat_slerp` at each of ``ts``, as an (N, 4) array."""
    q1 = q1 / np.linalg.norm(q1)
    q2 = q2 / np.linalg.norm(q2)
    q2 = shorter_arc_sign(q1, q2) * q2
    dot = min(max(float(np.dot(q1, q2)), 0.0), 1.0)
    theta_0 = float(np.arctan2(np.linalg.norm(q2 - dot * q1), dot))
    ts = np.asarray(ts, dtype=np.float64)
    if theta_0 == 0.0:
        return np.tile(q1, (len(ts), 1))
    interp = (
        np.sin((1.0 - ts) * theta_0)[:, np.newaxis] * q1
        + np.sin(ts * theta_0)[:, np.newaxis] * q2
    ) / sin(theta_0)
    result: npt.NDArray[np.float64] = interp / np.linalg.norm(
        interp, axis=1, keepdims=True
    )
    return result


def _batch_quat_slerp(
    q1: npt.NDArray[np.float64],
    q2: npt.NDArray[np.float64],
    steps: int,
) -> npt.NDArray[np.float64]:
    """SLERP between q1 and q2 for `steps+1` evenly-spaced t values.

    Returns (steps+1, 4) array of unit quaternions.
    """
    q1 = q1 / np.linalg.norm(q1)
    q2 = q2 / np.linalg.norm(q2)
    q2 = shorter_arc_sign(q1, q2) * q2
    dot = min(max(float(np.dot(q1, q2)), 0.0), 1.0)

    ts = np.linspace(0.0, 1.0, steps + 1)  # (N,)

    if dot > _SLERP_LINEAR_DOT:
        # Nearly identical quaternions — linear blend then normalise
        qs = q1 + ts[:, np.newaxis] * (q2 - q1)  # (N, 4)
        norms = np.linalg.norm(qs, axis=1, keepdims=True)
        result: npt.NDArray[np.float64] = qs / norms
        return result

    theta_0 = np.arccos(dot)
    sin_theta_0 = np.sin(theta_0)
    s1 = np.sin((1.0 - ts) * theta_0) / sin_theta_0  # (N,)
    s2 = np.sin(ts * theta_0) / sin_theta_0  # (N,)
    slerp: npt.NDArray[np.float64] = s1[:, np.newaxis] * q1 + s2[:, np.newaxis] * q2
    return slerp


def _batch_quat_to_attitudes(
    qs: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Convert (N, 4) quaternions [w, x, y, z] to (RA, Dec, Roll) arrays in degrees."""
    norms = np.linalg.norm(qs, axis=1, keepdims=True)
    qs = qs / norms
    w, x, y, z = qs[:, 0], qs[:, 1], qs[:, 2], qs[:, 3]

    # Row 0 of rotation matrix = boresight direction
    bx = 1.0 - 2.0 * (y * y + z * z)
    by = 2.0 * (x * y - z * w)
    bz = 2.0 * (x * z + y * w)
    # Row 2 of rotation matrix = body-Z direction
    r20 = 2.0 * (x * z - y * w)
    r21 = 2.0 * (y * z + x * w)
    r22 = 1.0 - 2.0 * (x * x + y * y)

    dec_rad = np.arcsin(np.clip(bz, -1.0, 1.0))
    ra_rad = np.arctan2(by, bx) % (2.0 * np.pi)
    near_pole = np.hypot(bx, by) < POLE_NORM
    ra_rad[near_pole] = 0.0

    cra, sra = np.cos(ra_rad), np.sin(ra_rad)
    cdec, sdec = np.cos(dec_rad), np.sin(dec_rad)
    y0 = np.stack([-sra, cra, np.zeros_like(ra_rad)], axis=1)
    z0 = np.stack([-sdec * cra, -sdec * sra, cdec], axis=1)
    body_z = np.stack([r20, r21, r22], axis=1)  # (N, 3)

    dot_z_y = np.einsum("ni,ni->n", body_z, y0)
    dot_z_z = np.einsum("ni,ni->n", body_z, z0)
    roll_rad = np.arctan2(-dot_z_y, dot_z_z)

    return np.rad2deg(ra_rad), np.rad2deg(dec_rad), np.rad2deg(roll_rad)


def quaternion_slew_path(
    ra1: float,
    dec1: float,
    roll1: float,
    ra2: float,
    dec2: float,
    roll2: float,
    steps: int = 100,
) -> tuple[list[float], list[float], list[float]]:
    """Compute a slew path via quaternion SLERP.

    Returns uniformly-spaced intermediate attitudes (including endpoints) as
    separate RA, Dec, and Roll lists (all in degrees).
    """
    q1 = attitude_to_quat(ra1, dec1, roll1)
    q2 = attitude_to_quat(ra2, dec2, roll2)
    qs = _batch_quat_slerp(q1, q2, steps)
    ras, decs, rolls = _batch_quat_to_attitudes(qs)
    return list(ras), list(decs), list(rolls)


# ---------------------------------------------------------------------------
# Constraint-avoiding slew path
# ---------------------------------------------------------------------------


def constraint_avoiding_waypoint(
    ra1: float,
    dec1: float,
    ra2: float,
    dec2: float,
    time: float,
    constraint_check_fn: Callable[[float, float, float], bool],
    margin_deg: float = 5.0,
    samples: int = 50,
) -> tuple[float, float] | None:
    """Return a waypoint (RA, Dec) that routes a slew around constraint violations.

    If the direct great-circle arc from (ra1, dec1) to (ra2, dec2) would violate
    the provided constraint at the given time, a single waypoint is computed that
    routes around the constraint.  Two candidate waypoints (one on each side of
    the arc) are considered; the one giving the shorter total detour is returned.

    **Antipodal Points**: For 180° separations where infinitely many great circles
    exist, an arbitrary plane is chosen and waypoints are computed perpendicular
    to it. This allows constraint avoidance even for antipodal slews, rather than
    forcing fallback to a direct path through the exclusion zone.

    **Validation**: The returned waypoint and its connecting arcs (start→waypoint,
    waypoint→end) are validated to ensure they do not violate the constraint. If
    no valid waypoint can be found, None is returned even when a violation exists
    on the direct arc. This ensures "constraint-avoiding" paths actually avoid
    the constraint.

    **Limitations**: Single-waypoint routing cannot avoid all constraint geometries.
    Wide or irregular constraint regions may require multiple waypoints or more
    sophisticated routing strategies. When this function returns None, the caller
    should use an alternative slew strategy (e.g., direct QUATERNION path).

    Returns None when:
    - Start and end points are identical (no slew needed), OR
    - A violation exists but no valid single-waypoint route can be found

    Args:
        ra1, dec1:       Start pointing (degrees).
        ra2, dec2:       End pointing (degrees).
        time:            Unix timestamp for constraint evaluation.
        constraint_check_fn: Callable with signature (ra, dec, time) -> bool
                         that returns True if constraint is violated.
        margin_deg:      Extra buffer beyond the constraint boundary (degrees).
        samples:         Number of points to sample along the arc for violation check.

    Returns:
        (waypoint_ra, waypoint_dec) in degrees if a validated waypoint is found,
        None otherwise.
    """
    a = vecnorm(radec2vec(np.deg2rad(ra1), np.deg2rad(dec1)))
    b = vecnorm(radec2vec(np.deg2rad(ra2), np.deg2rad(dec2)))

    # Compute angular separation
    total_angle = float(np.arccos(np.clip(float(np.dot(a, b)), -1.0, 1.0)))

    # Handle degenerate cases
    if total_angle < _NO_ROTATION_RAD:
        # Points are essentially identical - no slew needed
        return None

    # Compute great circle plane normal
    n = vecnorm(cast(npt.NDArray[np.float64], np.cross(a, b)))
    n_norm = np.linalg.norm(n)

    if n_norm < ROUNDOFF:
        # Points are antipodal (180° separation)
        # Any great circle works - choose one perpendicular to a convenient axis
        # Use the axis with smallest component of 'a' to maximize numerical stability
        abs_a = np.abs(a)
        if abs_a[0] <= abs_a[1] and abs_a[0] <= abs_a[2]:
            perp = np.array([1.0, 0.0, 0.0])
        elif abs_a[1] <= abs_a[2]:
            perp = np.array([0.0, 1.0, 0.0])
        else:
            perp = np.array([0.0, 0.0, 1.0])
        n = vecnorm(np.cross(a, perp))

    def arc_points(
        start: npt.NDArray[np.float64],
        finish: npt.NDArray[np.float64],
        angle: float,
        fractions: Sequence[float],
    ) -> list[tuple[npt.NDArray[np.float64], float, float]]:
        """The arc's points at each fraction: unit vector, RA and Dec in degrees."""
        points = []
        for t in fractions:
            if angle < _LINEAR_ARC_RAD:
                # Near-identical points, use linear interpolation
                vec = vecnorm(start + t * (finish - start))
            else:
                vec = (
                    np.sin((1 - t) * angle) * start + np.sin(t * angle) * finish
                ) / np.sin(angle)
            radec = vec2radec(vec)
            points.append(
                (vec, float(np.rad2deg(radec[0])), float(np.rad2deg(radec[1])))
            )
        return points

    def first_violation(
        points: Sequence[tuple[npt.NDArray[np.float64], float, float]],
    ) -> int | None:
        """The index of the first point that violates the constraint."""
        for k, (_, ra, dec) in enumerate(points):
            if constraint_check_fn(ra, dec, time):
                return k
        return None

    # Sample the arc and check for violations
    violator = first_violation(
        arc_points(a, b, total_angle, [i / samples for i in range(samples + 1)])
    )
    if violator is None:
        return None
    # Track the point with minimum distance from the arc plane
    # (for now, just use the first violation)
    closest_violator = arc_points(a, b, total_angle, [violator / samples])[0][0]

    # A violation was found. Compute waypoints perpendicular to the arc plane.
    # Use the closest violator as the reference point on the arc
    c = vecnorm(closest_violator)

    # Compute two candidate waypoints: one on each side of the arc plane
    # Offset by margin_deg from the current position
    offset_rad = np.deg2rad(margin_deg)

    # Two perpendicular directions relative to the arc plane
    away_dir1 = vecnorm(cast(npt.NDArray[np.float64], np.cross(n, c)))
    away_dir2 = -away_dir1

    w1 = vecnorm(np.cos(offset_rad) * c + np.sin(offset_rad) * away_dir1)
    w2 = vecnorm(np.cos(offset_rad) * c + np.sin(offset_rad) * away_dir2)

    def path_length_deg(w: npt.NDArray[np.float64]) -> float:
        """Calculate total path length through waypoint w."""
        d1 = float(np.rad2deg(np.arccos(np.clip(float(np.dot(a, w)), -1.0, 1.0))))
        d2 = float(np.rad2deg(np.arccos(np.clip(float(np.dot(w, b)), -1.0, 1.0))))
        return d1 + d2

    def validate_waypoint(w: npt.NDArray[np.float64]) -> bool:
        """Validate that waypoint w and its connecting arcs are constraint-free."""
        # Convert waypoint to RA/Dec
        w_radec = vec2radec(w)
        w_ra = float(np.rad2deg(w_radec[0]))
        w_dec = float(np.rad2deg(w_radec[1]))

        # Check waypoint itself
        if constraint_check_fn(w_ra, w_dec, time):
            return False

        inner = [i / samples for i in range(1, samples)]  # Skip endpoints
        # Check start→waypoint arc
        angle_aw = float(np.arccos(np.clip(float(np.dot(a, w)), -1.0, 1.0)))
        if angle_aw > _NO_ROTATION_RAD and (
            first_violation(arc_points(a, w, angle_aw, inner)) is not None
        ):
            return False

        # Check waypoint→end arc
        angle_wb = float(np.arccos(np.clip(float(np.dot(w, b)), -1.0, 1.0)))
        if angle_wb > _NO_ROTATION_RAD and (
            first_violation(arc_points(w, b, angle_wb, inner)) is not None
        ):
            return False

        return True

    # Choose the waypoint with the shorter total path that passes validation
    candidates = [(w1, path_length_deg(w1)), (w2, path_length_deg(w2))]
    candidates.sort(key=lambda x: x[1])  # Sort by path length

    for w, _ in candidates:
        if validate_waypoint(w):
            # Convert back to RA/Dec in degrees
            w_ra_dec = vec2radec(w)
            return float(np.rad2deg(w_ra_dec[0])), float(np.rad2deg(w_ra_dec[1]))

    # If both waypoints fail validation, return None (fallback to direct path)
    return None
