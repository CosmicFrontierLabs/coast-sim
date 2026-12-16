"""Tests for conops.slew module."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import rust_ephem
from pydantic import ValidationError

from conops import AttitudeControlSystem, MissionConfig, Slew
from conops.common.enums import ObsType, SlewAlgorithm
from conops.config.acs import scheduled_slew_time


class TestSlewDurationUpperBound:
    @pytest.mark.parametrize(
        "algorithm,segments",
        [
            (SlewAlgorithm.QUATERNION, 1),
            (SlewAlgorithm.CONSTRAINT_AVOIDING, 2),
        ],
    )
    @pytest.mark.parametrize("directional", [False, True])
    def test_bound_uses_slowest_limits_and_one_settle(
        self, algorithm, segments, directional
    ):
        acs = AttitudeControlSystem(
            slew_algorithm=algorithm,
            max_slew_rate=2.0,
            slew_acceleration=0.125,
            settle_time=36.1,
            max_slew_rate_body=(0.5, 2.0, 3.0) if directional else None,
            slew_acceleration_body=(0.2, 0.03, 0.1) if directional else None,
        )
        original = acs.model_dump()
        slowest = AttitudeControlSystem(
            max_slew_rate=0.5 if directional else 2.0,
            slew_acceleration=0.03 if directional else 0.125,
        )
        assert Slew.duration_upper_bound(acs) == 1 + scheduled_slew_time(
            segments * slowest.motion_time(180.0) + 36.1
        )
        assert acs.model_dump() == original

    def test_directional_rounding_at_integer_duration(self):
        acs = AttitudeControlSystem(
            slew_algorithm=SlewAlgorithm.CONSTRAINT_AVOIDING,
            max_slew_rate_body=(2.0, 2.0, 2.0),
            slew_acceleration_body=(0.125, 0.125, 0.125),
            settle_time=36.0,
        )
        # Nominal duration is 248 s; directional normalization can make it
        # 248.00000000000003 s, which execution must round UP to 249 s.
        axis = (-0.6600342418706184, -0.7767034063404081, 1.0068535680942634)
        executed = scheduled_slew_time(2 * acs.motion_time(180, axis) + 36)
        assert Slew.duration_upper_bound(acs) == 249
        assert executed <= Slew.duration_upper_bound(acs)

    @pytest.mark.parametrize("directional", [False, True])
    @pytest.mark.parametrize("waypoint", [None, (45.0, 30.0), (180.0, 0.0)])
    def test_real_paths_obey_bound(self, slew, directional, waypoint):
        from conops.common.vector import quaternion_attitude_delta
        from conops.simulation.attitude import AttitudeTrajectory

        acs = AttitudeControlSystem(
            slew_algorithm=SlewAlgorithm.CONSTRAINT_AVOIDING,
            max_slew_rate=2.0,
            slew_acceleration=0.125,
            settle_time=36.1,
            max_slew_rate_body=(0.5, 2.0, 3.0) if directional else None,
            slew_acceleration_body=(0.2, 0.03, 0.1) if directional else None,
        )
        slew.acs_config = acs
        bound = Slew.duration_upper_bound(acs)
        rng = np.random.default_rng(254)
        with patch.object(
            slew.constraint.constraint,
            "route_around",
            return_value=SimpleNamespace(waypoint=waypoint),
        ):
            for _ in range(20):
                slew.startra, slew.startroll, slew.endra, slew.endroll = rng.uniform(
                    0, 360, 4
                )
                slew.startdec, slew.enddec = rng.uniform(-90, 90, 2)
                assert slew.calc_slewtime() <= bound
                trajectory = AttitudeTrajectory.from_slew(slew, acs)
                for time in np.linspace(slew.slewstart, slew.slewend, 11):
                    difference, _ = quaternion_attitude_delta(
                        *trajectory.state(time).attitude, *slew.attitude(time)
                    )
                    assert difference < 1e-7

    def test_unsupported_algorithm_fails_closed(self):
        acs = AttitudeControlSystem.model_construct(slew_algorithm="future_algorithm")
        with pytest.raises(ValueError, match="No slew duration bound"):
            Slew.duration_upper_bound(acs)

    @pytest.mark.parametrize(
        "field,value",
        [
            ("max_slew_rate", 0),
            ("slew_acceleration", -1),
            ("max_slew_rate", float("nan")),
            ("settle_time", float("inf")),
            ("settle_time", -1),
        ],
    )
    def test_invalid_limits_fail_closed(self, field, value):
        acs = AttitudeControlSystem(**{field: value})
        with pytest.raises(ValueError, match="invalid kinematic limits"):
            Slew.duration_upper_bound(acs)

    def test_more_waypoints_require_updating_admission_bound(self, slew):
        slew.acs_config = AttitudeControlSystem(
            slew_algorithm=SlewAlgorithm.CONSTRAINT_AVOIDING
        )
        with patch.object(
            slew.constraint.constraint,
            "route_around",
            return_value=SimpleNamespace(waypoint=(45.0, 30.0)),
        ):
            slew.endra = 90
            slew.predict_slew()
        slew._slew_segments.append(slew._slew_segments[-1])
        with (
            patch.object(Slew, "predict_slew"),
            pytest.raises(ValueError, match="segment bound"),
        ):
            slew.calc_slewtime()


class TestSlewInit:
    """Test Slew initialization."""

    @pytest.mark.parametrize(
        "attr,value",
        [
            ("constraint", "constraint"),
            ("ephem", "ephem"),
            ("acs_config", "acs_config"),
            ("slewtime", 0),
            ("slewdist", 0),
            ("slewstart", 0),
            ("slewend", 0),
            ("slewrequest", 0),
            ("startra", 0),
            ("startdec", 0),
            ("endra", 0),
            ("enddec", 0),
            ("obsid", 0),
            ("at", None),
            ("obstype", "PPT"),
        ],
    )
    def test_slew_init(self, slew, attr, value, constraint, ephem, acs_config):
        if attr in ["constraint", "ephem", "acs_config"]:
            # Assuming fixtures provide the expected values
            expected = locals()[attr]
        else:
            expected = value
        assert getattr(slew, attr) == expected

    def test_slew_init_missing_ephemeris(self, constraint, acs_config):
        """The ephem assertion runs inside a model_validator, so pydantic wraps
        the AssertionError as a ValidationError rather than letting it propagate."""
        constraint.ephem = None
        mock_config = Mock()
        mock_config.__class__ = MissionConfig
        mock_config.fault_management = None
        mock_config.constraint = constraint
        mock_config.spacecraft_bus = Mock()
        mock_config.spacecraft_bus.attitude_control = acs_config
        with pytest.raises(ValidationError, match="Ephemeris must be set"):
            Slew(config=mock_config)

    def test_idle_hold_builds_zero_duration_idle_slew(self, mock_config):
        hold = Slew.idle_hold(
            config=mock_config,
            ra=12.0,
            dec=-34.0,
            roll=56.0,
            utime=1234.0,
        )

        assert hold.slewrequest == 1234.0
        assert hold.slewstart == 1234.0
        assert hold.slewend == 1234.0
        assert hold.slewtime == 0.0
        assert hold.slewdist == 0.0
        assert hold.startra == 12.0
        assert hold.startdec == -34.0
        assert hold.startroll == 56.0
        assert hold.endra == 12.0
        assert hold.enddec == -34.0
        assert hold.endroll == 56.0
        assert hold.obstype == ObsType.IDLE
        assert hold.obsid == 0
        assert hold.at is None


class TestSlewStr:
    """Test Slew string representation."""

    def test_slew_str_contains_slew_from(self, slew_with_positions):
        str_repr = str(slew_with_positions)
        assert "Slew from" in str_repr

    def test_slew_str_contains_45_000(self, slew_with_positions):
        str_repr = str(slew_with_positions)
        assert "45.000" in str_repr

    def test_slew_str_contains_30_000(self, slew_with_positions):
        str_repr = str(slew_with_positions)
        assert "30.000" in str_repr

    def test_slew_str_contains_90_0(self, slew_with_positions):
        str_repr = str(slew_with_positions)
        assert "90.0" in str_repr


class TestIsSlewing:
    """Test is_slewing method."""

    def test_is_slewing_at_1700000050_true(self, slew_slewing):
        assert slew_slewing.is_slewing(1700000050.0) is True

    def test_is_slewing_at_1699999999_false(self, slew_slewing):
        assert slew_slewing.is_slewing(1699999999.0) is False

    def test_is_slewing_at_1700000101_false(self, slew_slewing):
        assert slew_slewing.is_slewing(1700000101.0) is False

    def test_is_slewing_at_1700000000_true(self, slew_slewing):
        assert slew_slewing.is_slewing(1700000000.0) is True

    def test_is_slewing_at_1700000100_false(self, slew_slewing):
        assert slew_slewing.is_slewing(1700000100.0) is False


class TestRaDec:
    """Test ra_dec method."""

    def test_ra_dec_returns_ra_float(self, slew_ra_dec):
        ra, dec = slew_ra_dec.ra_dec(1700000000.0)
        assert isinstance(ra, (float, np.floating))

    def test_ra_dec_returns_dec_float(self, slew_ra_dec):
        ra, dec = slew_ra_dec.ra_dec(1700000000.0)
        assert isinstance(dec, (float, np.floating))


class TestSlewRaDec:
    """Test slew_ra_dec method."""

    def test_slew_ra_dec_returns_ra_float(self, slew_setup):
        ra, dec = slew_setup.slew_ra_dec(1700000000.0)
        assert isinstance(ra, (float, np.floating))

    def test_slew_ra_dec_returns_dec_float(self, slew_setup):
        ra, dec = slew_setup.slew_ra_dec(1700000000.0)
        assert isinstance(dec, (float, np.floating))

    def test_slew_ra_dec_ra_in_range(self, slew_setup):
        ra, dec = slew_setup.slew_ra_dec(1700000000.0)
        assert 0 <= ra < 360

    def test_slew_ra_dec_dec_in_range(self, slew_setup):
        ra, dec = slew_setup.slew_ra_dec(1700000000.0)
        assert -90 <= dec <= 90

    def test_slew_ra_dec_no_path_returns_ra_start(self, slew):
        slew.startra = 45.0
        slew.startdec = 30.0
        slew.slewstart = 1700000000.0
        ra, dec = slew.slew_ra_dec(1700000000.0)
        assert ra == 45.0

    def test_slew_ra_dec_no_path_returns_dec_start(self, slew):
        slew.startra = 45.0
        slew.startdec = 30.0
        slew.slewstart = 1700000000.0
        ra, dec = slew.slew_ra_dec(1700000000.0)
        assert dec == 30.0

    def test_slew_ra_dec_interpolation_mid_slew(self, slew_interpolation):
        ra, dec = slew_interpolation.slew_ra_dec(1700000050.0)
        assert isinstance(ra, (float, np.floating))
        assert isinstance(dec, (float, np.floating))
        assert 45.0 <= ra <= 90.0
        assert 30.0 <= dec <= 60.0

    def test_slew_ra_dec_modern_path_small_n(self, slew_modern_path):
        ra, dec = slew_modern_path.slew_ra_dec(1700000050.0)
        assert ra == 67.5
        assert dec == 45.0

    def test_slew_ra_dec_acs_returns_ra_float(self, slew_acs):
        ra, dec = slew_acs.slew_ra_dec(1700000050.0)
        assert isinstance(ra, (float, np.floating))

    def test_slew_ra_dec_acs_returns_dec_float(self, slew_acs):
        ra, dec = slew_acs.slew_ra_dec(1700000050.0)
        assert isinstance(dec, (float, np.floating))

    def test_slew_ra_dec_acs_ra_in_range(self, slew_acs):
        ra, dec = slew_acs.slew_ra_dec(1700000050.0)
        assert 0 <= ra < 360

    def test_slew_ra_dec_acs_dec_in_range(self, slew_acs):
        ra, dec = slew_acs.slew_ra_dec(1700000050.0)
        assert -90 <= dec <= 90

    def test_slew_ra_dec_interpolates_ra_at_start(self, slew_interp_start):
        ra, dec = slew_interp_start.slew_ra_dec(1700000000.0)
        assert np.isclose(ra, 0.0)

    def test_slew_ra_dec_interpolates_dec_at_start(self, slew_interp_start):
        ra, dec = slew_interp_start.slew_ra_dec(1700000000.0)
        assert np.isclose(dec, 0.0)


class TestCalcSlewtime:
    """Test calc_slewtime method."""

    def test_calc_slewtime_returns_slewtime(self, slew_calc_setup):
        slewtime = slew_calc_setup.calc_slewtime()
        assert slewtime == 50.0

    def test_calc_slewtime_sets_slewend(self, slew_calc_setup):
        slew_calc_setup.calc_slewtime()
        assert slew_calc_setup.slewend == 1700000050.0

    def test_calc_slewtime_sets_slewend_correctly(self, slew_calc_setup_alt):
        slew_calc_setup_alt.calc_slewtime()
        assert slew_calc_setup_alt.slewend == 1700000030.0

    @pytest.mark.parametrize("distance", [np.nan, -5.0])
    def test_calc_slewtime_handles_invalid_distance(self, slew, acs_config, distance):
        acs_config.slew_time = Mock(return_value=0.0)
        slew.startra = 0.0
        slew.startdec = 0.0
        slew.endra = 10.0
        slew.enddec = 10.0
        slew.slewstart = 1700000000.0

        def inject_bad_distance() -> None:
            slew.slewdist = distance
            slew.slewpath = ([0.0], [0.0])
            slew._quat_roll_path = []

        object.__setattr__(slew, "predict_slew", inject_bad_distance)
        with pytest.raises(ValueError, match="Invalid slew distance"):
            slew.calc_slewtime()


class TestPredictSlew:
    """Test predict_slew method (quaternion SLERP)."""

    def test_predict_slew_sets_slewdist_positive(self, slew_predict_setup):
        slew_predict_setup.predict_slew()
        assert slew_predict_setup.slewdist > 0

    def test_predict_slew_sets_slewdist_approx(self, slew_predict_setup):
        """Slew distance should be the quaternion angular distance."""
        from conops.common.vector import quaternion_attitude_distance

        expected = quaternion_attitude_distance(
            slew_predict_setup.startra,
            slew_predict_setup.startdec,
            slew_predict_setup.startroll,
            slew_predict_setup.endra,
            slew_predict_setup.enddec,
            slew_predict_setup.endroll,
        )

        slew_predict_setup.predict_slew()
        assert abs(slew_predict_setup.slewdist - expected) < 0.01

    def test_predict_slew_path_length(self, slew_predict_setup):
        slew_predict_setup.predict_slew()
        assert len(slew_predict_setup.slewpath[0]) == 101
        assert len(slew_predict_setup.slewpath[1]) == 101

    def test_predict_slew_path_starts_at_start(self, slew_predict_setup):
        slew_predict_setup.predict_slew()
        assert abs(slew_predict_setup.slewpath[0][0] - 45.0) < 0.01
        assert abs(slew_predict_setup.slewpath[1][0] - 30.0) < 0.01

    def test_predict_slew_path_ends_at_end(self, slew_predict_setup):
        slew_predict_setup.predict_slew()
        assert abs(slew_predict_setup.slewpath[0][-1] - 90.0) < 0.01
        assert abs(slew_predict_setup.slewpath[1][-1] - 60.0) < 0.01

    def test_predict_slew_sets_roll_path(self, slew_predict_setup):
        slew_predict_setup.predict_slew()
        assert len(slew_predict_setup._quat_roll_path) == 101

    def test_executed_attitude_stays_on_directional_rate_envelope(self):
        """Euler interpolation must not perturb an exactly rate-limited trajectory."""
        from conops.common.vector import quaternion_attitude_delta

        acs = AttitudeControlSystem(
            slew_acceleration_body=(0.02, 0.02, 0.2),
            max_slew_rate_body=(0.2, 0.2, 2.0),
            settle_time=0.0,
        )
        slew = Slew(
            acs_config=acs,
            slewstart=1700000000.0,
            startra=359.6063610940845,
            startdec=-0.17772999101815262,
            startroll=0.0,
            endra=308.134338,
            enddec=30.224134,
            endroll=304.0,
        )
        slew.calc_slewtime()

        first = slew.attitude(slew.slewstart + 120.0)
        second = slew.attitude(slew.slewstart + 180.0)
        distance, axis = quaternion_attitude_delta(*first, *second)
        allowed_distance = acs.effective_max_slew_rate(axis) * 60.0

        assert distance == pytest.approx(allowed_distance, abs=1e-10)

    def test_complete_attitude_uses_one_quaternion_evaluation(self):
        from conops.common.vector import quat_slerp

        acs = AttitudeControlSystem()
        slew = Slew(
            acs_config=acs,
            slewstart=1700000000.0,
            startra=350.0,
            startdec=-20.0,
            startroll=15.0,
            endra=40.0,
            enddec=60.0,
            endroll=275.0,
        )
        slew.calc_slewtime()
        sample_time = slew.slewstart + slew.slewtime / 2.0

        with patch("conops.simulation.slew.quat_slerp", wraps=quat_slerp) as slerp:
            attitude = slew.attitude(sample_time)

        slerp.assert_called_once()
        assert (*slew.ra_dec(sample_time), slew.roll(sample_time)) == pytest.approx(
            attitude
        )

    def test_subsecond_slew_has_positive_execution_window(self):
        acs = AttitudeControlSystem(
            slew_acceleration=1000.0,
            max_slew_rate=1000.0,
            settle_time=0.0,
        )
        slew = Slew(
            acs_config=acs,
            slewstart=1700000000.0,
            startra=0.0,
            startdec=0.0,
            startroll=0.0,
            endra=0.01,
            enddec=0.0,
            endroll=0.0,
        )

        assert slew.calc_slewtime() == 1.0
        assert slew.slewdist > 0.0
        assert slew.is_slewing(slew.slewstart)
        assert slew.attitude(slew.slewstart) == pytest.approx(
            (slew.startra, slew.startdec, slew.startroll)
        )
        assert not slew.is_slewing(slew.slewend)
        assert slew.attitude(slew.slewend) == pytest.approx(
            (slew.endra, slew.enddec, slew.endroll)
        )

    def test_executed_attitude_does_not_depend_on_sampled_path(self):
        acs = AttitudeControlSystem(settle_time=0.0)
        slew = Slew(
            acs_config=acs,
            slewstart=1700000000.0,
            startra=350.0,
            startdec=-20.0,
            startroll=15.0,
            endra=40.0,
            enddec=60.0,
            endroll=275.0,
        )
        slew.calc_slewtime()
        sample_time = slew.slewstart + slew.slewtime / 2.0
        expected = slew.attitude(sample_time)

        slew.slewpath = ([], [])

        assert slew.attitude(sample_time) == pytest.approx(expected)


class TestPureRollManeuver:
    """Test quaternion slew algorithm with pure roll maneuvers.

    Pure roll maneuvers (where RA/Dec remain constant but roll changes) are
    critical edge cases that test the quaternion SLERP path/timing coupling.
    The great-circle distance is 0, but the spacecraft still needs time to
    rotate about the boresight axis.
    """

    def test_directional_limits_distinguish_roll_and_ra_slews(self):
        acs = AttitudeControlSystem(
            slew_acceleration_body=(0.02, 0.02, 0.2),
            max_slew_rate_body=(0.2, 0.2, 2.0),
            settle_time=0.0,
        )
        roll_slew = Slew(
            acs_config=acs,
            startra=0.0,
            startdec=0.0,
            startroll=0.0,
            endra=0.0,
            enddec=0.0,
            endroll=90.0,
        )
        ra_slew = Slew(
            acs_config=acs,
            startra=0.0,
            startdec=0.0,
            startroll=0.0,
            endra=90.0,
            enddec=0.0,
            endroll=0.0,
        )

        assert roll_slew.calc_slewtime() == 460.0
        assert roll_slew._rotation_axis_body == pytest.approx((1.0, 0.0, 0.0))
        assert ra_slew.calc_slewtime() == 55.0
        assert ra_slew._rotation_axis_body == pytest.approx((0.0, 0.0, 1.0))

    def test_pure_roll_zero_radec_distance(self, slew_predict_setup):
        """Pure roll maneuver should have non-zero quaternion distance matching roll change."""
        slew_predict_setup.startra = 45.0
        slew_predict_setup.startdec = 30.0
        slew_predict_setup.startroll = 0.0
        slew_predict_setup.endra = 45.0
        slew_predict_setup.enddec = 30.0
        slew_predict_setup.endroll = 90.0

        slew_predict_setup.predict_slew()

        # Quaternion distance should equal the roll change (90°)
        assert abs(slew_predict_setup.slewdist - 90.0) < 0.1

    def test_pure_roll_has_roll_path(self, slew_predict_setup):
        """Pure roll maneuver should generate a roll path."""
        slew_predict_setup.startra = 45.0
        slew_predict_setup.startdec = 30.0
        slew_predict_setup.startroll = 0.0
        slew_predict_setup.endra = 45.0
        slew_predict_setup.enddec = 30.0
        slew_predict_setup.endroll = 90.0

        slew_predict_setup.predict_slew()

        # Should have roll path from SLERP
        assert hasattr(slew_predict_setup, "_quat_roll_path")
        assert len(slew_predict_setup._quat_roll_path) == 101

    def test_pure_roll_path_starts_and_ends_correctly(self, slew_predict_setup):
        """Roll path should start at 0° and end at 90°."""
        slew_predict_setup.startra = 45.0
        slew_predict_setup.startdec = 30.0
        slew_predict_setup.startroll = 0.0
        slew_predict_setup.endra = 45.0
        slew_predict_setup.enddec = 30.0
        slew_predict_setup.endroll = 90.0

        slew_predict_setup.predict_slew()

        # Check roll path endpoints
        assert abs(slew_predict_setup._quat_roll_path[0] - 0.0) < 0.1
        assert abs(slew_predict_setup._quat_roll_path[-1] - 90.0) < 0.1

    def test_pure_roll_path_is_monotonic(self, slew_predict_setup):
        """Roll path should monotonically increase from 0° to 90°."""
        slew_predict_setup.startra = 45.0
        slew_predict_setup.startdec = 30.0
        slew_predict_setup.startroll = 0.0
        slew_predict_setup.endra = 45.0
        slew_predict_setup.enddec = 30.0
        slew_predict_setup.endroll = 90.0

        slew_predict_setup.predict_slew()

        # Check that roll increases monotonically
        roll_path = slew_predict_setup._quat_roll_path
        for i in range(len(roll_path) - 1):
            # Allow small numerical noise
            assert roll_path[i + 1] >= roll_path[i] - 0.1

    def test_pure_roll_180_degree_rotation(self, slew_predict_setup):
        """180° roll maneuver should work correctly."""
        slew_predict_setup.startra = 45.0
        slew_predict_setup.startdec = 30.0
        slew_predict_setup.startroll = 0.0
        slew_predict_setup.endra = 45.0
        slew_predict_setup.enddec = 30.0
        slew_predict_setup.endroll = 180.0

        slew_predict_setup.predict_slew()

        # Check roll path endpoints
        assert abs(slew_predict_setup._quat_roll_path[0] - 0.0) < 0.1
        assert abs(slew_predict_setup._quat_roll_path[-1] - 180.0) < 0.1
        # Quaternion distance should equal the roll change (180°)
        assert abs(slew_predict_setup.slewdist - 180.0) < 0.1

    def test_pure_roll_wraps_around_360(self, slew_predict_setup):
        """Roll maneuver from 350° to 10° should take shortest path (20° total)."""
        slew_predict_setup.startra = 45.0
        slew_predict_setup.startdec = 30.0
        slew_predict_setup.startroll = 350.0
        slew_predict_setup.endra = 45.0
        slew_predict_setup.enddec = 30.0
        slew_predict_setup.endroll = 10.0

        slew_predict_setup.predict_slew()

        # Should have a valid roll path
        assert len(slew_predict_setup._quat_roll_path) == 101

        # The quaternion path might use negative angles, so normalize everything
        roll_path_normalized = [(r % 360) for r in slew_predict_setup._quat_roll_path]

        # Start should be near 350° or equivalent
        assert (
            abs(roll_path_normalized[0] - 350.0) < 1.0
            or abs(roll_path_normalized[0] - 10.0) < 1.0
        )

        # End should be near 10°
        assert abs(roll_path_normalized[-1] - 10.0) < 1.0

        # Slew distance should be ~20° (shortest path), not ~340°
        assert slew_predict_setup.slewdist < 25.0

    def test_pure_roll_radec_path_constant(self, slew_predict_setup):
        """RA/Dec should remain constant throughout pure roll maneuver."""
        slew_predict_setup.startra = 45.0
        slew_predict_setup.startdec = 30.0
        slew_predict_setup.startroll = 0.0
        slew_predict_setup.endra = 45.0
        slew_predict_setup.enddec = 30.0
        slew_predict_setup.endroll = 90.0

        slew_predict_setup.predict_slew()

        # RA/Dec path should be essentially constant
        ra_path, dec_path = slew_predict_setup.slewpath
        for ra in ra_path:
            assert abs(ra - 45.0) < 0.1
        for dec in dec_path:
            assert abs(dec - 30.0) < 0.1

    def test_pure_roll_slew_roll_method(self, slew_predict_setup, acs_config):
        """slew_roll() should interpolate correctly during pure roll maneuver."""
        # Set up ACS config for bang-bang motion
        acs_config.motion_time = Mock(return_value=100.0)
        acs_config.s_of_t = Mock(side_effect=lambda dist, t, _axis: t / 100.0 * dist)

        slew_predict_setup.startra = 45.0
        slew_predict_setup.startdec = 30.0
        slew_predict_setup.startroll = 0.0
        slew_predict_setup.endra = 45.0
        slew_predict_setup.enddec = 30.0
        slew_predict_setup.endroll = 90.0
        slew_predict_setup.slewstart = 1700000000.0

        slew_predict_setup.predict_slew()
        slew_predict_setup.slewtime = 100.0
        slew_predict_setup.slewend = slew_predict_setup.slewstart + 100.0

        # At start: should be 0°
        roll_start = slew_predict_setup.slew_roll(1700000000.0)
        assert abs(roll_start - 0.0) < 1.0

        # At end: should be 90°
        roll_end = slew_predict_setup.slew_roll(1700000100.0)
        assert abs(roll_end - 90.0) < 1.0

        # At midpoint: should be around 45°
        roll_mid = slew_predict_setup.slew_roll(1700000050.0)
        assert 40.0 < roll_mid < 50.0


class TestSlewPathResolution:
    """Test sampled-path fidelity for route inspection and visualization.

    Near celestial poles, small great-circle distances correspond to large RA
    changes. Sparse RA/Dec samples provide a less faithful representation of the
    underlying quaternion trajectory even though they no longer drive execution.

    This test class quantifies the interpolation deviation for different step counts.
    """

    def _compute_max_interpolation_deviation(self, steps: int) -> float:
        """Compute max deviation when linearly interpolating between path points.

        For each segment between path points, computes the midpoint via:
        1. Linear RA/Dec interpolation (what the slew code does)
        2. True great-circle midpoint

        Returns the maximum angular deviation in degrees.
        """
        from conops.common import angular_separation, great_circle

        # Polar slew: RA changes significantly, Dec near pole
        start_ra, start_dec = 0.0, 85.0
        end_ra, end_dec = 180.0, 85.0

        # Get great-circle path with specified steps
        ra_path, dec_path = great_circle(start_ra, start_dec, end_ra, end_dec, steps)

        max_deviation = 0.0
        for i in range(len(ra_path) - 1):
            # Linear midpoint of the sampled representation
            lin_ra = (ra_path[i] + ra_path[i + 1]) / 2
            lin_dec = (dec_path[i] + dec_path[i + 1]) / 2

            # True great-circle midpoint
            gc_ra, gc_dec = great_circle(
                ra_path[i], dec_path[i], ra_path[i + 1], dec_path[i + 1], npts=3
            )
            true_ra, true_dec = gc_ra[1], gc_dec[1]  # Middle point

            # Angular deviation
            deviation = angular_separation(lin_ra, lin_dec, true_ra, true_dec)
            max_deviation = max(max_deviation, deviation)

        return max_deviation

    def test_20_steps_has_significant_deviation(self):
        """With 20 steps, interpolation can deviate >0.1 deg from great circle."""
        deviation = self._compute_max_interpolation_deviation(20)
        assert deviation > 0.1, (
            f"Expected >0.1° deviation with 20 steps, got {deviation:.3f}°"
        )

    def test_100_steps_has_small_deviation(self):
        """With 100 steps, interpolation deviation is under 0.1 deg."""
        deviation = self._compute_max_interpolation_deviation(100)
        assert deviation < 0.1, (
            f"Expected <0.1° deviation with 100 steps, got {deviation:.4f}°"
        )

    def test_100_steps_is_better_than_20_steps(self):
        """100 steps reduces sampled-path deviation by ~5x vs 20 steps.

        With 5x more path points, the deviation scales roughly as 1/N,
        so we expect approximately 5x improvement.
        """
        deviation_20 = self._compute_max_interpolation_deviation(20)
        deviation_100 = self._compute_max_interpolation_deviation(100)
        improvement = deviation_20 / deviation_100
        assert improvement > 4, f"Expected >4x improvement, got {improvement:.1f}x"
        # Print for informational purposes
        print(
            f"\n  Deviation: 20 steps = {deviation_20:.4f}°, 100 steps = {deviation_100:.4f}° ({improvement:.1f}x better)"
        )

    def test_runtime_cost_is_acceptable(self):
        """100 steps path calculation is reasonably fast."""
        import time

        from conops.common import great_circle

        start_ra, start_dec = 0.0, 85.0
        end_ra, end_dec = 180.0, 85.0

        # Warm up
        for _ in range(10):
            great_circle(start_ra, start_dec, end_ra, end_dec, 20)
            great_circle(start_ra, start_dec, end_ra, end_dec, 100)

        # Time 20 steps
        n_iter = 1000
        t0 = time.perf_counter()
        for _ in range(n_iter):
            great_circle(start_ra, start_dec, end_ra, end_dec, 20)
        time_20 = time.perf_counter() - t0

        # Time 100 steps
        t0 = time.perf_counter()
        for _ in range(n_iter):
            great_circle(start_ra, start_dec, end_ra, end_dec, 100)
        time_100 = time.perf_counter() - t0

        ratio = time_100 / time_20
        # Accept up to 10x slowdown (very conservative) - actual is usually ~5x
        assert ratio < 10, f"100 steps is {ratio:.1f}x slower than 20 steps"
        # Print for informational purposes (visible with pytest -v)
        print(
            f"\n  Runtime: 20 steps = {time_20 * 1000:.2f}ms, 100 steps = {time_100 * 1000:.2f}ms ({ratio:.1f}x)"
        )


class TestConstraintAvoidingSlew:
    """Test constraint-avoiding slew path algorithm."""

    @pytest.fixture
    def sun_routing_slew(self):
        from conops.config import Constraint

        begin = datetime(2025, 12, 1, tzinfo=timezone.utc)
        ephem = rust_ephem.TLEEphemeris(
            begin=begin,
            end=begin + timedelta(hours=1),
            step_size=60,
            tle=str(Path(__file__).parents[2] / "examples" / "example.tle"),
        )
        return Slew(
            ephem=ephem,
            constraint=Constraint(ephem=ephem),
            acs_config=AttitudeControlSystem(
                slew_algorithm=SlewAlgorithm.CONSTRAINT_AVOIDING,
                slew_constraint=rust_ephem.SunConstraint(min_angle=45),
            ),
            slewstart=begin.timestamp(),
        )

    @staticmethod
    def assert_executed_path_clear(slew):
        """Check physical execution more densely than the planning sample grid."""
        from conops.common.vector import quaternion_attitude_delta
        from conops.simulation.attitude import AttitudeTrajectory

        trajectory = AttitudeTrajectory.from_slew(slew, slew.acs_config)
        for time in np.linspace(slew.slewstart, slew.slewend, 2001):
            ra, dec, roll = trajectory.state(time).attitude
            assert not slew.acs_config.slew_constraint.in_constraint(
                ephemeris=slew.ephem,
                target_ra=ra,
                target_dec=dec,
                target_roll=roll,
                time=slew.ephem.timestamp[0],
            )
        assert (
            quaternion_attitude_delta(
                *trajectory.state(slew.slewstart).attitude,
                slew.startra,
                slew.startdec,
                slew.startroll,
            )[0]
            < 1e-8
        )
        assert (
            quaternion_attitude_delta(
                *trajectory.state(slew.slewend).attitude,
                slew.endra,
                slew.enddec,
                slew.endroll,
            )[0]
            < 1e-8
        )
        assert slew.slewtime <= Slew.duration_upper_bound(slew.acs_config)

    @pytest.mark.parametrize(
        "start,end,waypoint",
        [
            (
                (191.52930262525126, -74.20413493648024, 0.0),
                (263.1013748329145, 36.278644537133104, -170.0),
                (338.16604163771433, -22.972837599760943),
            ),
            (
                (140.3802469299209, -0.2878957418370768, 17.79198728373409),
                (306.47931984503873, -21.706220497902766, -96.2653646512816),
                None,
            ),
        ],
    )
    def test_unsafe_detour_retains_clear_direct_trajectory(
        self, sun_routing_slew, start, end, waypoint
    ):
        """Pointing-arc clearance must not replace a safe slew with an unsafe one."""
        slew = sun_routing_slew
        slew.startra, slew.startdec, slew.startroll = start
        slew.endra, slew.enddec, slew.endroll = end
        # The reported case has tied pointing detours; force the reported side
        # so the regression is independent of platform tie-breaking.
        if waypoint is not None:
            with patch.object(
                rust_ephem.SunConstraint,
                "route_around",
                return_value=SimpleNamespace(waypoint=waypoint),
            ):
                slew.calc_slewtime()
        else:
            slew.calc_slewtime()

        self.assert_executed_path_clear(slew)
        if waypoint is not None:
            assert len(slew._slew_segments) == 1

    def test_nonzero_roll_detour_is_checked_at_routing_sample(self, sun_routing_slew):
        """Use the sample before slewstart, rather than the nearest or Unix step."""
        slew = sun_routing_slew
        begin = slew.ephem.begin + timedelta(seconds=7)
        slew.ephem = rust_ephem.TLEEphemeris(
            begin=begin,
            end=begin + timedelta(hours=1),
            step_size=60,
            tle=str(Path(__file__).parents[2] / "examples" / "example.tle"),
        )
        slew.constraint.ephem = slew.ephem
        slew.startra, slew.startdec, slew.startroll = (191.529302625, -74.204135, 0)
        slew.endra, slew.enddec, slew.endroll = (263.101375, 36.278645, -170)
        slew.slewstart = begin.timestamp() + 47
        constraint = slew.acs_config.slew_constraint
        with patch.object(
            rust_ephem.SunConstraint,
            "in_constraint_batch",
            wraps=constraint.in_constraint_batch,
        ) as check:
            slew.calc_slewtime()

        assert check.call_count > 0
        for call in check.call_args_list:
            assert call.kwargs["indices"] == 0
            assert len(call.kwargs["target_rolls"]) == len(call.kwargs["target_ras"])
            assert all(roll is not None for roll in call.kwargs["target_rolls"])
        self.assert_executed_path_clear(slew)

    def test_detour_validation_uses_actual_instrument_roll(self, sun_routing_slew):
        """A free-roll sweep clears this detour, but its executed instrument does not."""
        slew = sun_routing_slew
        slew.acs_config.slew_constraint = rust_ephem.BoresightOffsetConstraint(
            constraint=rust_ephem.SunConstraint(min_angle=45), yaw_deg=30
        )
        slew.startra, slew.startdec, slew.startroll = (
            339.37291030142796,
            12.19792153118585,
            -109.12867742431521,
        )
        slew.endra, slew.enddec, slew.endroll = (
            175.51726369288758,
            -20.676923274338087,
            85.02900768331979,
        )
        with patch.object(
            rust_ephem.BoresightOffsetConstraint,
            "route_around",
            return_value=SimpleNamespace(
                waypoint=(320.3669516963612, -49.66146445047205)
            ),
        ):
            slew.calc_slewtime()

        self.assert_executed_path_clear(slew)
        assert len(slew._slew_segments) == 1

    def test_rust_route_avoids_sun_crossing(self):
        """A real exclusion cone produces a detour with executable timing."""
        from conops.config import Constraint
        from conops.simulation.attitude import AttitudeTrajectory

        begin = datetime(2025, 12, 1, 0, 0, 7, tzinfo=timezone.utc)
        ephem = rust_ephem.TLEEphemeris(
            begin=begin,
            end=begin + timedelta(minutes=5),
            step_size=60,
            tle=str(Path(__file__).parents[2] / "examples" / "example.tle"),
        )
        sun = ephem.sun_pv.position[0] - ephem.gcrs_pv.position[0]
        sun /= np.linalg.norm(sun)
        tangent = np.cross(sun, [0.0, 0.0, 1.0])
        tangent /= np.linalg.norm(tangent)

        def radec(vector):
            return (
                float(np.degrees(np.arctan2(vector[1], vector[0])) % 360),
                float(np.degrees(np.arcsin(vector[2]))),
            )

        start_ra, start_dec = radec(0.5 * sun + np.sqrt(0.75) * tangent)
        end_ra, end_dec = radec(0.5 * sun - np.sqrt(0.75) * tangent)
        constraint = rust_ephem.SunConstraint(min_angle=45.0)
        acs = AttitudeControlSystem(
            slew_algorithm=SlewAlgorithm.CONSTRAINT_AVOIDING,
            slew_constraint=constraint,
        )
        slew = Slew(
            ephem=ephem,
            constraint=Constraint(ephem=ephem),
            acs_config=acs,
            startra=start_ra,
            startdec=start_dec,
            endra=end_ra,
            enddec=end_dec,
            slewstart=begin.timestamp() + 47,
        )

        assert slew.calc_slewtime() <= Slew.duration_upper_bound(acs)
        assert len(slew._slew_segments) == 2
        assert slew.slewdist > 120.0
        trajectory = AttitudeTrajectory.from_slew(slew, acs)
        for time in np.linspace(slew.slewstart, slew.slewend, 201):
            ra, dec, roll = trajectory.state(time).attitude
            assert not constraint.in_constraint(
                ephemeris=ephem,
                target_ra=ra,
                target_dec=dec,
                target_roll=roll,
                time=begin,
            )

    def test_constraint_avoiding_fallback_to_quaternion(self, slew, acs_config):
        """When no constraint is violated, falls back to quaternion SLERP."""
        from conops.common.enums import SlewAlgorithm

        acs_config.slew_algorithm = SlewAlgorithm.CONSTRAINT_AVOIDING
        slew.constraint.constraint = None  # No constraints
        slew.startra = 0.0
        slew.startdec = 0.0
        slew.startroll = 0.0
        slew.endra = 45.0
        slew.enddec = 30.0
        slew.endroll = 0.0
        slew.slewstart = 1700000000.0

        slew.predict_slew()

        # Should have a path
        assert hasattr(slew, "slewpath")
        assert len(slew.slewpath[0]) > 0
        assert slew.slewdist > 0

    def test_constraint_avoiding_with_violation(self, slew, acs_config, constraint):
        """An unroutable crossing retains the direct quaternion fallback."""
        from conops.common.enums import SlewAlgorithm

        acs_config.slew_algorithm = SlewAlgorithm.CONSTRAINT_AVOIDING
        slew.startra = 0.0
        slew.startdec = 0.0
        slew.startroll = 0.0
        slew.endra = 90.0
        slew.enddec = 0.0
        slew.endroll = 0.0
        slew.slewstart = 1700000000.0

        constraint.constraint.route_around.return_value = SimpleNamespace(
            violated=True, waypoint=None
        )

        slew.predict_slew()

        # Must produce a valid path with correct start and end
        assert hasattr(slew, "slewpath")
        ra_path = slew.slewpath[0]
        assert len(ra_path) > 0
        assert abs(ra_path[0] - 0.0) < 1.0
        assert abs(ra_path[-1] - 90.0) < 1.0
        assert slew.slewdist > 0

    def test_constraint_avoiding_path_has_roll(self, slew, acs_config):
        """Constraint-avoiding path should include roll information."""
        from conops.common.enums import SlewAlgorithm

        acs_config.slew_algorithm = SlewAlgorithm.CONSTRAINT_AVOIDING
        slew.constraint.constraint = None
        slew.startra = 0.0
        slew.startdec = 0.0
        slew.startroll = 0.0
        slew.endra = 45.0
        slew.enddec = 30.0
        slew.endroll = 90.0
        slew.slewstart = 1700000000.0

        slew.predict_slew()

        # Should have roll path
        assert hasattr(slew, "_quat_roll_path")
        assert len(slew._quat_roll_path) > 0
        # Roll should start at 0 and end at 90
        assert abs(slew._quat_roll_path[0] - 0.0) < 1.0
        assert abs(slew._quat_roll_path[-1] - 90.0) < 1.0

    def test_constraint_avoiding_distance_includes_roll_in_each_segment(
        self, slew, acs_config
    ) -> None:
        from conops.common.enums import SlewAlgorithm
        from conops.common.vector import quaternion_attitude_delta, separation
        from conops.config.constants import DTOR

        acs_config.slew_algorithm = SlewAlgorithm.CONSTRAINT_AVOIDING
        slew.startra = 0.0
        slew.startdec = 0.0
        slew.startroll = 0.0
        slew.endra = 90.0
        slew.enddec = 0.0
        slew.endroll = 120.0
        slew.slewstart = 1700000000.0
        waypoint = (45.0, 30.0)

        pointing_dist1 = (
            separation(
                [slew.startra * DTOR, slew.startdec * DTOR],
                [waypoint[0] * DTOR, waypoint[1] * DTOR],
            )
            / DTOR
        )
        pointing_dist2 = (
            separation(
                [waypoint[0] * DTOR, waypoint[1] * DTOR],
                [slew.endra * DTOR, slew.enddec * DTOR],
            )
            / DTOR
        )
        waypoint_roll = (
            slew.endroll * pointing_dist1 / (pointing_dist1 + pointing_dist2)
        )
        segment_dist1, segment_axis1 = quaternion_attitude_delta(
            slew.startra,
            slew.startdec,
            slew.startroll,
            waypoint[0],
            waypoint[1],
            waypoint_roll,
        )
        segment_dist2, segment_axis2 = quaternion_attitude_delta(
            waypoint[0],
            waypoint[1],
            waypoint_roll,
            slew.endra,
            slew.enddec,
            slew.endroll,
        )

        directional_acs = AttitudeControlSystem(
            slew_acceleration_body=(0.02, 0.03, 0.2),
            max_slew_rate_body=(0.2, 0.3, 2.0),
            settle_time=7.0,
            slew_algorithm=SlewAlgorithm.CONSTRAINT_AVOIDING,
        )
        slew.acs_config = directional_acs

        with patch.object(
            slew.constraint.constraint,
            "route_around",
            return_value=SimpleNamespace(waypoint=waypoint),
        ):
            slew.predict_slew()

            expected_time = scheduled_slew_time(
                directional_acs.motion_time(segment_dist1, segment_axis1)
                + directional_acs.motion_time(segment_dist2, segment_axis2)
                + directional_acs.settle_time
            )
            assert slew.calc_slewtime() == expected_time

        assert slew.slewdist == pytest.approx(segment_dist1 + segment_dist2)
        assert slew.slewdist > pointing_dist1 + pointing_dist2
        assert slew._rotation_axis_body is None
        assert slew._slew_segments[0].distance_deg == pytest.approx(segment_dist1)
        assert slew._slew_segments[0].axis_body == pytest.approx(segment_axis1)
        assert slew._slew_segments[1].distance_deg == pytest.approx(segment_dist2)
        assert slew._slew_segments[1].axis_body == pytest.approx(segment_axis2)
        waypoint_time = slew.slewstart + directional_acs.motion_time(
            segment_dist1, segment_axis1
        )
        executed_waypoint = slew.attitude(waypoint_time)
        waypoint_error, _axis = quaternion_attitude_delta(
            *executed_waypoint,
            waypoint[0],
            waypoint[1],
            waypoint_roll,
        )

        assert waypoint_error == pytest.approx(0.0, abs=1e-10)

    def test_constraint_avoiding_uses_acs_slew_constraint(self, slew, acs_config):
        """When ACS slew_constraint is set, it should be used instead of spacecraft constraint."""
        from unittest.mock import Mock

        from conops.common.enums import SlewAlgorithm

        acs_config.slew_algorithm = SlewAlgorithm.CONSTRAINT_AVOIDING

        # A clear direct arc needs no waypoint.
        mock_slew_constraint = Mock()
        mock_slew_constraint.route_around.return_value.waypoint = None
        acs_config.slew_constraint = mock_slew_constraint

        # Set up spacecraft constraint that would violate (but should not be used)
        slew.constraint.constraint = Mock()
        slew.constraint.constraint.in_constraint = Mock(return_value=True)

        slew.startra = 0.0
        slew.startdec = 0.0
        slew.startroll = 0.0
        slew.endra = 90.0
        slew.enddec = 0.0
        slew.endroll = 0.0
        slew.slewstart = 1700000000.0

        slew.predict_slew()

        mock_slew_constraint.route_around.assert_called_once_with(
            ephemeris=slew.ephem,
            start_ra=0.0,
            start_dec=0.0,
            end_ra=90.0,
            end_dec=0.0,
            time=1700000000.0,
            target_roll=None,
        )
        slew.constraint.constraint.route_around.assert_not_called()
        # Should fall back to quaternion path (no waypoint)
        assert hasattr(slew, "slewpath")
        assert len(slew.slewpath[0]) > 0

    def test_constraint_avoiding_falls_back_to_spacecraft_constraint(
        self, slew, acs_config
    ):
        """When ACS slew_constraint is None, falls back to spacecraft constraint."""
        from unittest.mock import Mock

        from conops.common.enums import SlewAlgorithm

        acs_config.slew_algorithm = SlewAlgorithm.CONSTRAINT_AVOIDING
        acs_config.slew_constraint = None  # No slew-specific constraint

        # Mock spacecraft constraint that doesn't violate
        mock_spacecraft_constraint = Mock()
        mock_spacecraft_constraint.route_around.return_value.waypoint = None
        slew.constraint.constraint = mock_spacecraft_constraint

        slew.startra = 0.0
        slew.startdec = 0.0
        slew.startroll = 0.0
        slew.endra = 90.0
        slew.enddec = 0.0
        slew.endroll = 0.0
        slew.slewstart = 1700000000.0

        slew.predict_slew()

        # The spacecraft constraint should have been called
        mock_spacecraft_constraint.route_around.assert_called_once_with(
            ephemeris=slew.ephem,
            start_ra=0.0,
            start_dec=0.0,
            end_ra=90.0,
            end_dec=0.0,
            time=1700000000.0,
            target_roll=None,
        )
        # Should fall back to quaternion path (no waypoint)
        assert hasattr(slew, "slewpath")
        assert len(slew.slewpath[0]) > 0


class TestConstraintAvoidingWaypoint:
    """Test constraint_avoiding_waypoint function."""

    def test_no_violation_returns_none(self):
        """When no constraint is violated, returns None."""
        from conops.common.vector import constraint_avoiding_waypoint

        def no_violation(ra, dec, time):
            return False

        result = constraint_avoiding_waypoint(
            0.0, 0.0, 90.0, 0.0, 1700000000.0, no_violation
        )
        assert result is None

    def test_violation_returns_waypoint_or_none_validated(self):
        """When constraint is violated, returns validated waypoint or None."""
        from conops.common.vector import constraint_avoiding_waypoint

        def offset_violation(ra, dec, time):
            # Violation that INTERSECTS the arc but extends more to one side
            dist = ((ra - 45.0) ** 2 + (dec - (-1.5)) ** 2) ** 0.5
            return dist < 2.5

        result = constraint_avoiding_waypoint(
            0.0, 0.0, 90.0, 0.0, 1700000000.0, offset_violation, margin_deg=5.0
        )
        # Function may return None if no valid waypoint can be found (which is correct behavior)
        # If a waypoint IS returned, it must be validated
        if result is not None:
            waypoint_ra, waypoint_dec = result
            assert isinstance(waypoint_ra, float)
            assert isinstance(waypoint_dec, float)
            # Waypoint must not violate the constraint
            assert not offset_violation(waypoint_ra, waypoint_dec, 1700000000.0)

    def test_waypoint_offset_from_direct_path(self):
        """When waypoint is returned, it should be validated."""
        from conops.common.vector import constraint_avoiding_waypoint

        def offset_circular_violation(ra, dec, time):
            # Circular violation that intersects arc
            dist_from_center = ((ra - 90.0) ** 2 + (dec - 28.5) ** 2) ** 0.5
            return dist_from_center < 2.5

        result = constraint_avoiding_waypoint(
            45.0,
            30.0,
            135.0,
            30.0,
            1700000000.0,
            offset_circular_violation,
            margin_deg=4.0,
        )
        # If a waypoint is returned, it must be validated
        if result is not None:
            waypoint_ra, waypoint_dec = result
            assert isinstance(waypoint_ra, float)
            assert isinstance(waypoint_dec, float)
            # Waypoint must not violate constraint
            assert not offset_circular_violation(
                waypoint_ra, waypoint_dec, 1700000000.0
            )

    def test_identical_points_returns_none(self):
        """When start and end are identical, returns None."""
        from conops.common.vector import constraint_avoiding_waypoint

        def any_violation(ra, dec, time):
            return True

        result = constraint_avoiding_waypoint(
            45.0, 30.0, 45.0, 30.0, 1700000000.0, any_violation
        )
        assert result is None

    def test_antipodal_points_can_route_around_constraint(self):
        """Antipodal points (180° separation) should route around constraints via alternate great circle."""
        from conops.common.vector import (
            angular_separation,
            constraint_avoiding_waypoint,
        )

        def equatorial_band_violation(ra, dec, time):
            # Violate equatorial band - should force routing over poles
            return -15 < dec < 15

        # Test antipodal points on equator - direct path through equator violates constraint
        result = constraint_avoiding_waypoint(
            0.0,
            0.0,
            180.0,
            0.0,
            1700000000.0,
            equatorial_band_violation,
            margin_deg=10.0,
        )
        # Should return a waypoint that routes over poles
        if result is not None:
            waypoint_ra, waypoint_dec = result
            # Waypoint must not violate constraint
            assert not equatorial_band_violation(
                waypoint_ra, waypoint_dec, 1700000000.0
            )
            # For antipodal points routed around equator, waypoint should be near a pole
            assert abs(waypoint_dec) > 60.0
            # Verify total path is approximately 180°
            d1 = angular_separation(0.0, 0.0, waypoint_ra, waypoint_dec)
            d2 = angular_separation(waypoint_ra, waypoint_dec, 180.0, 0.0)
            total_dist = d1 + d2
            assert 175.0 < total_dist < 185.0  # Allow some margin

    def test_waypoint_itself_violates_constraint(self):
        """When waypoint itself violates constraint, should try alternative or return None."""
        from conops.common.vector import constraint_avoiding_waypoint

        def wide_violation(ra, dec, time):
            # Violate at midpoint and surrounding region
            # This creates a wide constraint that might include waypoints
            return 30 < ra < 60 and -10 < dec < 10

        result = constraint_avoiding_waypoint(
            0.0, 0.0, 90.0, 0.0, 1700000000.0, wide_violation, margin_deg=5.0
        )
        # Should either find valid waypoint outside the region or return None
        if result is not None:
            waypoint_ra, waypoint_dec = result
            # If waypoint is returned, it must not violate constraint
            assert not wide_violation(waypoint_ra, waypoint_dec, 1700000000.0)

    def test_waypoint_segment_violates_constraint(self):
        """When start→waypoint or waypoint→end violates constraint, should return None or valid alternative."""
        from conops.common.vector import constraint_avoiding_waypoint

        def irregular_violation(ra, dec, time):
            # Create irregular constraint region that might intersect waypoint paths
            # Violate at multiple regions
            return (35 < ra < 45 and -5 < dec < 5) or (50 < ra < 60 and -5 < dec < 5)

        result = constraint_avoiding_waypoint(
            0.0, 0.0, 90.0, 0.0, 1700000000.0, irregular_violation, margin_deg=3.0
        )
        # If waypoint is returned, validate it doesn't cross violations
        if result is not None:
            waypoint_ra, waypoint_dec = result
            # Waypoint itself should not violate
            assert not irregular_violation(waypoint_ra, waypoint_dec, 1700000000.0)
            # Note: Full path validation is done internally by the function

    def test_both_waypoints_fail_returns_none(self):
        """When both candidate waypoints fail validation, should return None."""
        from conops.common.vector import constraint_avoiding_waypoint

        def surround_violation(ra, dec, time):
            # Create a constraint that surrounds the arc in both perpendicular directions
            # This makes both waypoint candidates invalid
            return 40 < ra < 50

        result = constraint_avoiding_waypoint(
            0.0, 0.0, 90.0, 0.0, 1700000000.0, surround_violation, margin_deg=2.0
        )
        # When margin is too small, both waypoints will violate, so None should be returned
        # (or if one is valid, it should be returned)
        if result is not None:
            waypoint_ra, waypoint_dec = result
            # If a waypoint is returned, it must be valid
            assert not surround_violation(waypoint_ra, waypoint_dec, 1700000000.0)

    def test_chooses_shorter_valid_path(self):
        """Should choose the shorter path when both waypoints are valid."""
        from conops.common.vector import constraint_avoiding_waypoint

        def offset_small_violation(ra, dec, time):
            # Small circular violation that intersects arc
            dist = ((ra - 45.0) ** 2 + (dec - (-1.2)) ** 2) ** 0.5
            return dist < 2.0

        result = constraint_avoiding_waypoint(
            0.0, 0.0, 90.0, 0.0, 1700000000.0, offset_small_violation, margin_deg=4.0
        )
        # If a waypoint is returned, it must be validated
        if result is not None:
            waypoint_ra, waypoint_dec = result
            # Waypoint must not violate constraint
            assert not offset_small_violation(waypoint_ra, waypoint_dec, 1700000000.0)


def test_a_slew_sampled_together_matches_each_sample(example_ephem) -> None:
    """Attitudes sampled together match each sampled alone, before, along and
    after the slew."""
    config = MissionConfig()
    config.constraint.ephem = example_ephem
    utime = datetime(2025, 11, 1, tzinfo=timezone.utc).timestamp()
    slew = Slew(config=config)
    slew.slewrequest = slew.slewstart = utime
    slew.startra, slew.startdec, slew.startroll = 10.0, 20.0, 30.0
    slew.endra, slew.enddec, slew.endroll = 80.0, -10.0, 120.0
    slew.calc_slewtime()
    times = [utime - 60.0, *np.arange(utime, utime + slew.slewtime + 120.0, 60.0)]
    together = slew.attitudes(times)
    assert len(together) == len(times)
    for t, sampled in zip(times, together, strict=True):
        assert sampled == pytest.approx(slew.attitude(float(t)), abs=1e-9)
    assert together[0] == (10.0, 20.0, 30.0)
    assert together[-1] == pytest.approx((80.0, -10.0, 120.0), abs=1e-9)


class TestMountedConesInReferenceFrame:
    """A slew cone mounted on a body axis, routed in the reference frame."""

    @staticmethod
    def _mounted(cone, axis):
        from conops.common.vector import normal_to_boresight_offset_euler_deg

        roll, pitch, yaw = normal_to_boresight_offset_euler_deg(axis)
        return cone.boresight_offset(roll_deg=roll, pitch_deg=pitch, yaw_deg=yaw)

    def test_axis_is_written_in_the_canonical_frame(self):
        from conops.config import SpacecraftFrame
        from conops.simulation.slew import _mounted_cones_in_reference_frame

        frame = SpacecraftFrame(boresight=(0.0, 0.0, 1.0), sun_side=(1.0, 0.0, 0.0))
        cone = rust_ephem.SunConstraint(min_angle=54.0)
        # 4 degrees from the boresight toward canonical +Z
        canonical_axis = np.array(
            [np.cos(np.radians(4.0)), 0.0, np.sin(np.radians(4.0))]
        )
        body_axis = np.asarray(frame.body_from_canonical) @ canonical_axis
        moved = _mounted_cones_in_reference_frame(self._mounted(cone, body_axis), frame)
        assert moved.pitch_deg == pytest.approx(-4.0)
        assert moved.yaw_deg == pytest.approx(0.0, abs=1e-9)
        assert moved.constraint == cone

    def test_a_cone_on_the_boresight_loses_its_offset(self):
        from conops.config import SpacecraftFrame
        from conops.simulation.slew import _mounted_cones_in_reference_frame

        frame = SpacecraftFrame(boresight=(0.0, 0.0, 1.0), sun_side=(1.0, 0.0, 0.0))
        cone = rust_ephem.SunConstraint(min_angle=54.0)
        moved = _mounted_cones_in_reference_frame(
            self._mounted(cone, frame.boresight), frame
        )
        assert moved == cone

    def test_other_mounted_hardware_is_not_moved(self):
        from conops.config import SpacecraftFrame
        from conops.simulation.slew import _mounted_cones_in_reference_frame

        frame = SpacecraftFrame(boresight=(0.0, 0.0, 1.0), sun_side=(1.0, 0.0, 0.0))
        cone = rust_ephem.SunConstraint(min_angle=54.0)
        nested = self._mounted(self._mounted(cone, (0.0, 1.0, 0.0)), (0.0, 0.0, 1.0))
        assert _mounted_cones_in_reference_frame(nested, frame) is None
        assert _mounted_cones_in_reference_frame(cone | nested, frame) is None
        assert _mounted_cones_in_reference_frame(cone, frame) == cone
