"""A roll-dependent explicit science constraint, such as a stray-light patch
written as a rust_ephem field-of-view polygon, steers the roll optimiser."""

from datetime import datetime, timezone

import numpy as np
import pytest
import rust_ephem
from rust_ephem import TLEEphemeris
from rust_ephem.constraints import BodyConstraint, BrightStarConstraint

from conops.config import Constraint, SolarPanel, SolarPanelSet, Telescope
from conops.config.constraint import imaging_quality_attitude_constraint_names
from conops.simulation.roll import optimum_body_roll, optimum_instrument_roll

BEGIN = datetime(2025, 11, 1, tzinfo=timezone.utc)
UTIME = BEGIN.timestamp()

# A patch 20 degrees from the boresight towards -u, 10 degrees square, in
# the gnomonic degrees rust_ephem's polygons use (tan 20 degrees is 20.85).
WEST_PATCH = [(-26.0, -5.0), (-16.0, -5.0), (-16.0, 5.0), (-26.0, 5.0)]
# A patch that holds the Sun 20 degrees off at every roll.
EVERYWHERE = [(-30.0, -30.0), (30.0, -30.0), (30.0, 30.0), (-30.0, 30.0)]


def _sun_north(ephem: TLEEphemeris) -> tuple[float, float]:
    """A boresight with the Sun 20 degrees due north of it."""
    return float(ephem.sun_ra_deg[0]), float(ephem.sun_dec_deg[0]) - 20.0


def _side_panel() -> SolarPanelSet:
    return SolarPanelSet(
        panels=[
            SolarPanel(
                normal=(0.0, 1.0, 0.0), conversion_efficiency=0.3, max_power=800.0
            )
        ],
        conversion_efficiency=0.3,
    )


def _constraint(ephem: TLEEphemeris, science: object = None) -> Constraint:
    constraint = Constraint(science_constraint=science)
    constraint.ephem = ephem
    return constraint


class TestRollDependence:
    @pytest.mark.parametrize(
        ("science", "dependent"),
        [
            (BodyConstraint(body="Sun", fov_polygon=WEST_PATCH), True),
            (
                rust_ephem.SunConstraint(min_angle=30.0)
                | BrightStarConstraint(stars=[(10.0, 10.0)], fov_polygon=WEST_PATCH),
                True,
            ),
            (
                ~rust_ephem.SunConstraint(min_angle=45.0).boresight_offset(
                    yaw_deg=30.0
                ),
                True,
            ),
            (None, False),
            (
                rust_ephem.SunConstraint(min_angle=30.0)
                & rust_ephem.MoonConstraint(min_angle=10.0),
                False,
            ),
            (BrightStarConstraint(stars=[(10.0, 10.0)], fov_radius=2.0), False),
        ],
    )
    def test_roll_dependence(self, science: object, dependent: bool) -> None:
        constraint = Constraint(science_constraint=science)
        assert constraint.science_constraint_roll_dependent == dependent

    def test_invalidated_with_the_combined_trees(self) -> None:
        constraint = Constraint()
        assert not constraint.science_constraint_roll_dependent
        constraint.science_constraint = BodyConstraint(
            body="Sun", fov_polygon=WEST_PATCH
        )
        constraint.invalidate_combined_constraint_cache()
        assert constraint.science_constraint_roll_dependent


class TestBodyRoll:
    """With the Sun due north and a +Y panel the power-optimal body roll is
    90 degrees, which puts the Sun 20 degrees towards -u in the instrument
    frame: on the west patch."""

    def test_first_clear_roll_in_power_order(self, example_ephem: TLEEphemeris) -> None:
        ra, dec = _sun_north(example_ephem)
        assert optimum_body_roll(
            ra, dec, UTIME, example_ephem, _side_panel(), _constraint(example_ephem)
        ) == pytest.approx(90.0)
        constraint = _constraint(
            example_ephem, BodyConstraint(body="Sun", fov_polygon=WEST_PATCH)
        )
        assert constraint.in_explicit_science(ra, dec, UTIME, target_roll=90.0)
        roll = optimum_body_roll(
            ra, dec, UTIME, example_ephem, _side_panel(), constraint
        )
        assert not constraint.in_explicit_science(ra, dec, UTIME, target_roll=roll)
        # The nearest clear roll on either side of the optimum.
        assert abs(roll - 90.0) == pytest.approx(15.0, abs=1.0)
        assert imaging_quality_attitude_constraint_names(
            constraint, ra, dec, UTIME, target_roll=90.0
        ) == ["Science"]
        assert (
            imaging_quality_attitude_constraint_names(
                constraint, ra, dec, UTIME, target_roll=roll
            )
            == []
        )

    def test_without_panels(self, example_ephem: TLEEphemeris) -> None:
        ra, dec = _sun_north(example_ephem)
        constraint = _constraint(
            example_ephem, BodyConstraint(body="Sun", fov_polygon=WEST_PATCH)
        )
        roll = optimum_body_roll(ra, dec, UTIME, example_ephem, None, constraint)
        assert not constraint.in_explicit_science(ra, dec, UTIME, target_roll=roll)

    def test_no_clear_roll_falls_back_to_the_optimum(
        self, example_ephem: TLEEphemeris
    ) -> None:
        ra, dec = _sun_north(example_ephem)
        constraint = _constraint(
            example_ephem, BodyConstraint(body="Sun", fov_polygon=EVERYWHERE)
        )
        roll = optimum_body_roll(
            ra, dec, UTIME, example_ephem, _side_panel(), constraint
        )
        assert roll == pytest.approx(90.0)

    def test_reachable_rolls_bound_the_search(
        self, example_ephem: TLEEphemeris
    ) -> None:
        ra, dec = _sun_north(example_ephem)
        constraint = _constraint(
            example_ephem, BodyConstraint(body="Sun", fov_polygon=WEST_PATCH)
        )
        roll = optimum_body_roll(
            ra,
            dec,
            UTIME,
            example_ephem,
            _side_panel(),
            constraint,
            reference_roll=100.0,
            max_roll_delta=10.0,
        )
        assert 90.0 <= roll <= 110.0
        assert not constraint.in_explicit_science(ra, dec, UTIME, target_roll=roll)

    def test_bright_star_patch(self, example_ephem: TLEEphemeris) -> None:
        # A star 20 degrees due north of the boresight, and the west patch:
        # the star is on it when the +v axis points east, at roll 90.
        constraint = _constraint(
            example_ephem,
            BrightStarConstraint(stars=[(40.0, 30.0)], fov_polygon=WEST_PATCH),
        )
        assert constraint.in_explicit_science(40.0, 10.0, UTIME, target_roll=90.0)
        roll = optimum_body_roll(
            40.0, 10.0, UTIME, example_ephem, _side_panel(), constraint
        )
        assert not constraint.in_explicit_science(40.0, 10.0, UTIME, target_roll=roll)


def _turned(
    polygon: list[tuple[float, float]], angle_deg: float
) -> list[tuple[float, float]]:
    """The polygon turned about the boresight by ``angle_deg``."""
    angle = np.radians(angle_deg)
    return [
        (
            float(u * np.cos(angle) + v * np.sin(angle)),
            float(-u * np.sin(angle) + v * np.cos(angle)),
        )
        for u, v in polygon
    ]


@pytest.mark.parametrize("caller", ["identity_mount", "charger"])
def test_engineering_guidance_keeps_science_only_patch_out_of_its_roll(
    caller, example_ephem
):
    from conops.config import MissionConfig
    from conops.simulation.emergency_charging import EmergencyCharging

    ra, dec = _sun_north(example_ephem)
    panels = _side_panel()
    constraint = _constraint(
        example_ephem, BodyConstraint(body="Sun", fov_polygon=WEST_PATCH)
    )
    assert constraint.in_explicit_science(ra, dec, UTIME, target_roll=90.0)
    expected = optimum_body_roll(
        ra, dec, UTIME, example_ephem, panels, constraint, science_attitude=False
    )
    assert expected == pytest.approx(90.0)
    if caller == "identity_mount":
        actual = optimum_instrument_roll(
            ra,
            dec,
            UTIME,
            example_ephem,
            Telescope(),
            panels,
            constraint,
            science_attitude=False,
        )
    else:
        charger = EmergencyCharging(
            MissionConfig(constraint=constraint, solar_panel=panels)
        )
        actual = charger._optimal_roll(ra, dec, UTIME, example_ephem)
    assert actual == expected


class TestMountedRoll:
    def test_engineering_roll_preserves_a_free_roll_safety_mask(self, example_ephem):
        ra, dec = _sun_north(example_ephem)
        telescope = Telescope(boresight=(0.0, 1.0, 0.0))
        panel = SolarPanelSet(
            panels=[SolarPanel(normal=(float(np.sqrt(0.75)), 0.5, 0.0), max_power=800)]
        )
        raw = rust_ephem.SunConstraint(min_angle=65).boresight_offset(yaw_deg=30)
        constraint = Constraint(safety_constraint=raw, ignore_roll=True)
        constraint.ephem = example_ephem
        poses = [telescope.target_body_attitude(ra, dec, roll) for roll in range(360)]
        blocked = np.array(
            [
                raw.in_constraint(
                    ephemeris=example_ephem,
                    target_ra=p[0],
                    target_dec=p[1],
                    time=BEGIN,
                    target_roll=p[2],
                )
                for p in poses
            ],
            dtype=bool,
        )
        assert blocked.any() and not blocked.all()
        unrestricted = optimum_instrument_roll(
            ra, dec, UTIME, example_ephem, telescope, panel, science_attitude=False
        )
        assert blocked[int(unrestricted)]
        roll = optimum_instrument_roll(
            ra,
            dec,
            UTIME,
            example_ephem,
            telescope,
            panel,
            constraint,
            science_attitude=False,
        )
        assert not blocked[int(roll)]
        powers = np.array(
            [panel.power(UTIME, p[0], p[1], example_ephem, roll=p[2]) for p in poses]
        )
        assert powers[int(roll)] == pytest.approx(powers[~blocked].max(), rel=1e-12)

    def test_mounted_telescope_clears_the_patch(
        self, example_ephem: TLEEphemeris
    ) -> None:
        ra, dec = _sun_north(example_ephem)
        telescope = Telescope(boresight=(0.0, 1.0, 0.0))
        unguarded = optimum_instrument_roll(
            ra,
            dec,
            UTIME,
            example_ephem,
            telescope,
            _side_panel(),
            _constraint(example_ephem),
        )
        # A patch at +v, turned to wherever the unguarded roll puts the Sun.
        north_patch = [(-5.0, 16.0), (5.0, 16.0), (5.0, 26.0), (-5.0, 26.0)]
        for angle in range(0, 360, 5):
            constraint = _constraint(
                example_ephem,
                BodyConstraint(body="Sun", fov_polygon=_turned(north_patch, angle)),
            )
            if constraint.in_explicit_science(ra, dec, UTIME, target_roll=unguarded):
                break
        else:
            pytest.fail("no turning of the patch holds the Sun at the unguarded roll")
        roll = optimum_instrument_roll(
            ra, dec, UTIME, example_ephem, telescope, _side_panel(), constraint
        )
        assert roll != unguarded
        assert not constraint.in_explicit_science(ra, dec, UTIME, target_roll=roll)


class TestPowerOptimumBand:
    """``max_roll_from_optimum`` is measured from the power-optimal roll: a
    constraint moves the roll no further than that from it."""

    def test_body_roll_stays_within_the_band(self, example_ephem: TLEEphemeris) -> None:
        ephem = example_ephem
        ra, dec = _sun_north(ephem)
        constraint = _constraint(
            ephem, BodyConstraint(body="Sun", fov_polygon=WEST_PATCH)
        )
        # The nearest clear roll is 15 degrees from the optimum of 90.
        free = optimum_body_roll(ra, dec, UTIME, ephem, _side_panel(), constraint)
        assert abs(free - 90.0) == pytest.approx(15.0, abs=1.0)
        wide = optimum_body_roll(
            ra, dec, UTIME, ephem, _side_panel(), constraint, max_roll_from_optimum=20.0
        )
        assert wide == free
        # No clear roll within 5 degrees: the optimum, where the attitude
        # check reports the constraint.
        narrow = optimum_body_roll(
            ra, dec, UTIME, ephem, _side_panel(), constraint, max_roll_from_optimum=5.0
        )
        assert narrow == pytest.approx(90.0)
        assert constraint.in_explicit_science(ra, dec, UTIME, target_roll=narrow)

    def test_mounted_roll_stays_within_the_band(
        self, example_ephem: TLEEphemeris
    ) -> None:
        """A telescope 4 degrees off the spacecraft axis and a target 120
        degrees from the Sun: at the power-optimal roll the spacecraft axis
        is 124 degrees from the Sun, past a safety limit of 122, and the
        nearest roll that clears it is 59 degrees away."""
        ephem = example_ephem
        tilt = np.radians(4.0)
        telescope = Telescope(boresight=(np.cos(tilt), np.sin(tilt), 0.0))
        sun_ra, sun_dec = float(ephem.sun_ra_deg[0]), float(ephem.sun_dec_deg[0])
        ra, dec = sun_ra, sun_dec + 120.0
        if dec > 90.0:
            ra, dec = (sun_ra + 180.0) % 360.0, 180.0 - dec
        constraint = Constraint(
            safety_constraint=rust_ephem.SunConstraint(min_angle=0.0, max_angle=122.0)
        )
        constraint.ephem = ephem
        power = optimum_instrument_roll(ra, dec, UTIME, ephem, telescope, _side_panel())
        free = optimum_instrument_roll(
            ra, dec, UTIME, ephem, telescope, _side_panel(), constraint
        )
        away = abs((free - power + 180.0) % 360.0 - 180.0)
        assert away > 45.0
        banded = optimum_instrument_roll(
            ra,
            dec,
            UTIME,
            ephem,
            telescope,
            _side_panel(),
            constraint,
            max_roll_from_optimum=15.0,
        )
        assert banded == power
        reaching = optimum_instrument_roll(
            ra,
            dec,
            UTIME,
            ephem,
            telescope,
            _side_panel(),
            constraint,
            max_roll_from_optimum=away + 1.0,
        )
        assert reaching == free

    def test_a_negative_band_is_refused(self, example_ephem: TLEEphemeris) -> None:
        ephem = example_ephem
        ra, dec = _sun_north(ephem)
        with pytest.raises(ValueError, match="non-negative"):
            optimum_body_roll(
                ra, dec, UTIME, ephem, _side_panel(), max_roll_from_optimum=-1.0
            )
