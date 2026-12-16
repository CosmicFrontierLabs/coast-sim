"""Tests for TelescopeConfig, TelescopeType, and Telescope."""

import pathlib

import numpy as np
import pytest
import rust_ephem

from conops.config import (
    Instrument,
    InstrumentMounting,
    MissionConfig,
    Payload,
    SunConeOnBothAxesWarning,
    Telescope,
    TelescopeConfig,
    TelescopeType,
)
from conops.config.constraint import Constraint


class TestTelescopeType:
    def test_all_members_are_strings(self) -> None:
        for member in TelescopeType:
            assert isinstance(member.value, str)

    def test_ritchey_chretien_value(self) -> None:
        assert TelescopeType.RITCHEY_CHRETIEN.value == "Ritchey-Chrétien"

    def test_tma_value(self) -> None:
        assert TelescopeType.TMA.value == "Three Mirror Anastigmat"

    def test_other_is_default_telescope_type(self) -> None:
        tc = TelescopeConfig()
        assert tc.telescope_type == TelescopeType.OTHER


class TestTelescopeConfigDefaults:
    def test_all_optional_fields_default_to_none(self) -> None:
        tc = TelescopeConfig()
        assert tc.aperture_m is None
        assert tc.focal_length_m is None
        assert tc.f_number is None
        assert tc.tube_length_m is None

    def test_plate_scale_none_without_focal_length(self) -> None:
        assert TelescopeConfig().plate_scale_arcsec_per_um is None


class TestTelescopeConfigFnumber:
    def test_f_number_derived_from_aperture_and_focal_length(self) -> None:
        tc = TelescopeConfig(aperture_m=0.5, focal_length_m=5.0)
        assert tc.f_number == pytest.approx(10.0)

    def test_f_number_derived_for_f7_0p5m_aperture(self) -> None:
        tc = TelescopeConfig(aperture_m=0.5, focal_length_m=3.5)
        assert tc.f_number == pytest.approx(7.0)

    def test_explicit_consistent_f_number_accepted(self) -> None:
        tc = TelescopeConfig(aperture_m=0.5, focal_length_m=5.0, f_number=10.0)
        assert tc.f_number == pytest.approx(10.0)

    def test_inconsistent_f_number_raises(self) -> None:
        with pytest.raises(ValueError, match="inconsistent"):
            TelescopeConfig(aperture_m=0.5, focal_length_m=5.0, f_number=8.0)

    def test_f_number_alone_accepted(self) -> None:
        tc = TelescopeConfig(f_number=8.0)
        assert tc.f_number == pytest.approx(8.0)

    def test_aperture_alone_leaves_f_number_none(self) -> None:
        tc = TelescopeConfig(aperture_m=0.3)
        assert tc.f_number is None

    def test_focal_length_alone_leaves_f_number_none(self) -> None:
        tc = TelescopeConfig(focal_length_m=3.0)
        assert tc.f_number is None


class TestTelescopeConfigValidation:
    def test_aperture_must_be_positive(self) -> None:
        with pytest.raises(ValueError):
            TelescopeConfig(aperture_m=0.0)

    def test_focal_length_must_be_positive(self) -> None:
        with pytest.raises(ValueError):
            TelescopeConfig(focal_length_m=-1.0)

    def test_f_number_must_be_positive(self) -> None:
        with pytest.raises(ValueError):
            TelescopeConfig(f_number=0.0)

    def test_tube_length_must_be_positive(self) -> None:
        with pytest.raises(ValueError):
            TelescopeConfig(tube_length_m=0.0)


class TestTelescopeConfigPlateScale:
    def test_plate_scale_known_value(self) -> None:
        # 1 m focal length → 206265 arcsec / 1e6 µm = 0.206265 arcsec/µm
        tc = TelescopeConfig(focal_length_m=1.0)
        assert tc.plate_scale_arcsec_per_um == pytest.approx(206265e-6, rel=1e-5)

    def test_plate_scale_longer_focal_length_is_smaller(self) -> None:
        tc_short = TelescopeConfig(focal_length_m=1.0)
        tc_long = TelescopeConfig(focal_length_m=10.0)
        assert tc_long.plate_scale_arcsec_per_um < tc_short.plate_scale_arcsec_per_um


class TestTelescopeConfigRoundTrip:
    def test_full_config_round_trip(self) -> None:
        tc = TelescopeConfig(
            aperture_m=0.3,
            focal_length_m=3.0,
            telescope_type=TelescopeType.RITCHEY_CHRETIEN,
            tube_length_m=0.8,
        )
        assert tc.aperture_m == pytest.approx(0.3)
        assert tc.focal_length_m == pytest.approx(3.0)
        assert tc.f_number == pytest.approx(10.0)
        assert tc.telescope_type == TelescopeType.RITCHEY_CHRETIEN
        assert tc.tube_length_m == pytest.approx(0.8)

    def test_json_serialise_deserialise(self) -> None:
        tc = TelescopeConfig(
            aperture_m=0.5,
            focal_length_m=4.0,
            telescope_type=TelescopeType.CASSEGRAIN,
            tube_length_m=0.6,
        )
        restored = TelescopeConfig.model_validate_json(tc.model_dump_json())
        assert restored.aperture_m == pytest.approx(tc.aperture_m)
        assert restored.focal_length_m == pytest.approx(tc.focal_length_m)
        assert restored.f_number == pytest.approx(tc.f_number)
        assert restored.telescope_type == tc.telescope_type
        assert restored.tube_length_m == pytest.approx(tc.tube_length_m)


class TestTelescope:
    def test_telescope_is_instrument(self) -> None:
        assert issubclass(Telescope, Instrument)

    def test_default_name(self) -> None:
        t = Telescope()
        assert t.name == "Telescope"

    def test_default_boresight_is_plus_x(self) -> None:
        t = Telescope()
        assert t.boresight == (1.0, 0.0, 0.0)

    def test_custom_boresight_accepted(self) -> None:
        t = Telescope(boresight=(0.0, 1.0, 0.0))
        assert t.boresight == (0.0, 1.0, 0.0)
        assert t.mounting is not None
        assert t.mounting.boresight_body == pytest.approx((0.0, 1.0, 0.0))

    def test_legacy_boresight_is_normalized_into_mounting(self) -> None:
        t = Telescope(boresight=(0.0, 0.995, 0.0))
        assert t.boresight == (0.0, 1.0, 0.0)

    def test_boresight_assignment_atomically_replaces_mounting(self) -> None:
        t = Telescope()
        original_mounting = t.mounting

        t.boresight = (0.0, 1.0, 0.0)

        assert t.mounting is not original_mounting
        assert t.boresight == (0.0, 1.0, 0.0)

    def test_mounting_assignment_updates_derived_boresight(self) -> None:
        t = Telescope()
        t.mounting = InstrumentMounting(
            body_from_instrument_quaternion_wxyz=(
                np.sqrt(0.5),
                0.0,
                0.0,
                np.sqrt(0.5),
            )
        )
        assert t.boresight == pytest.approx((0.0, 1.0, 0.0), abs=1e-10)

    def test_mounting_cannot_be_mutated_behind_derived_boresight(self) -> None:
        t = Telescope()
        with pytest.raises(ValueError, match="frozen"):
            t.mounting.body_from_instrument_quaternion_wxyz = (0.0, 1.0, 0.0, 0.0)

    def test_mounting_quaternion_defines_boresight_and_clocking(self) -> None:
        half_angle = np.deg2rad(45.0)
        t = Telescope(
            mounting=InstrumentMounting(
                body_from_instrument_quaternion_wxyz=(
                    float(np.cos(half_angle)),
                    0.0,
                    0.0,
                    float(np.sin(half_angle)),
                )
            )
        )

        assert t.boresight == pytest.approx((0.0, 1.0, 0.0), abs=1e-10)
        assert t.mounting is not None
        assert t.mounting.roll_reference_body == pytest.approx(
            (0.0, 0.0, 1.0), abs=1e-10
        )

    def test_mounting_and_boresight_must_agree(self) -> None:
        with pytest.raises(ValueError, match="inconsistent"):
            Telescope(
                boresight=(1.0, 0.0, 0.0),
                mounting=InstrumentMounting(
                    body_from_instrument_quaternion_wxyz=(
                        np.sqrt(0.5),
                        0.0,
                        0.0,
                        np.sqrt(0.5),
                    )
                ),
            )

    def test_non_unit_boresight_raises(self) -> None:
        with pytest.raises(ValueError, match="unit vector"):
            Telescope(boresight=(1.0, 1.0, 0.0))

    def test_zero_boresight_raises(self) -> None:
        with pytest.raises(ValueError, match="unit vector"):
            Telescope(boresight=(0.0, 0.0, 0.0))

    def test_off_axis_boresight(self) -> None:
        import math

        v = (0.0, math.sin(math.radians(45)), math.cos(math.radians(45)))
        t = Telescope(boresight=v)
        assert t.boresight == pytest.approx(v, abs=1e-10)

    def test_default_optics_is_empty_config(self) -> None:
        t = Telescope()
        assert isinstance(t.optics, TelescopeConfig)
        assert t.optics.aperture_m is None

    def test_optics_f_number_derived(self) -> None:
        t = Telescope(
            name="Primary",
            optics=TelescopeConfig(aperture_m=0.6, focal_length_m=6.0),
        )
        assert t.optics.f_number == pytest.approx(10.0)

    def test_telescope_type_accessible(self) -> None:
        t = Telescope(
            optics=TelescopeConfig(telescope_type=TelescopeType.TMA),
        )
        assert t.optics.telescope_type == TelescopeType.TMA

    def test_telescope_inherits_power_method(self) -> None:
        t = Telescope()
        assert isinstance(t.power(), float)

    def test_json_round_trip(self) -> None:
        t = Telescope(
            name="Main Scope",
            boresight=(0.0, 0.0, 1.0),
            optics=TelescopeConfig(
                aperture_m=0.3,
                focal_length_m=3.0,
                telescope_type=TelescopeType.RITCHEY_CHRETIEN,
                tube_length_m=0.8,
            ),
        )
        restored = Telescope.model_validate_json(t.model_dump_json())
        assert restored.name == "Main Scope"
        assert restored.boresight == pytest.approx((0.0, 0.0, 1.0))
        assert restored.optics.aperture_m == pytest.approx(0.3)
        assert restored.optics.f_number == pytest.approx(10.0)
        assert restored.optics.telescope_type == TelescopeType.RITCHEY_CHRETIEN

    def test_telescope_in_payload(self) -> None:
        scope = Telescope(
            name="Primary Telescope",
            optics=TelescopeConfig(aperture_m=0.6, focal_length_m=6.0),
        )
        payload = Payload(instruments=[scope])
        assert len(payload.instruments) == 1
        assert isinstance(payload.instruments[0], Telescope)

    def test_payload_with_mixed_instruments(self) -> None:
        scope = Telescope(
            name="Primary Telescope",
            optics=TelescopeConfig(aperture_m=0.6, focal_length_m=6.0),
        )
        cam = Instrument(name="Fine Guidance Sensor")
        payload = Payload(instruments=[scope, cam])
        assert len(payload.instruments) == 2
        assert isinstance(payload.instruments[0], Telescope)
        assert type(payload.instruments[1]) is Instrument

    def test_payload_json_round_trip_preserves_telescope(self) -> None:
        scope = Telescope(
            name="Primary Telescope",
            boresight=(0.0, 0.0, 1.0),
            optics=TelescopeConfig(
                aperture_m=0.6,
                focal_length_m=6.0,
                telescope_type=TelescopeType.RITCHEY_CHRETIEN,
            ),
        )
        cam = Instrument(name="Fine Guidance Sensor")
        payload = Payload(instruments=[scope, cam])
        restored = Payload.model_validate_json(payload.model_dump_json())
        assert len(restored.instruments) == 2
        assert isinstance(restored.instruments[0], Telescope)
        assert type(restored.instruments[1]) is Instrument
        t = restored.instruments[0]
        assert isinstance(t, Telescope)
        assert t.name == "Primary Telescope"
        assert t.boresight == pytest.approx((0.0, 0.0, 1.0))
        assert t.optics.aperture_m == pytest.approx(0.6)
        assert t.optics.f_number == pytest.approx(10.0)
        assert t.optics.telescope_type == TelescopeType.RITCHEY_CHRETIEN

    def test_instrument_type_tag_on_instrument(self) -> None:
        assert Instrument().instrument_type == "Instrument"

    def test_instrument_type_tag_on_telescope(self) -> None:
        assert Telescope().instrument_type == "Telescope"

    def test_payload_json_round_trip_plain_instrument_no_tag_needed(self) -> None:
        # Legacy JSON without instrument_type falls back to Instrument
        import json

        raw = json.dumps({"instruments": [{"name": "Sensor"}]})
        payload = Payload.model_validate_json(raw)
        assert type(payload.instruments[0]) is Instrument

    def test_payload_json_round_trip_legacy_telescope_detected_by_keys(self) -> None:
        # Legacy JSON with boresight/optics but no instrument_type → Telescope
        import json

        raw = json.dumps(
            {
                "instruments": [
                    {
                        "name": "Old Scope",
                        "boresight": [1.0, 0.0, 0.0],
                        "optics": {},
                    }
                ]
            }
        )
        payload = Payload.model_validate_json(raw)
        assert isinstance(payload.instruments[0], Telescope)

    def test_config_alias_accepted_for_optics(self) -> None:
        tc = TelescopeConfig(
            aperture_m=0.5,
            f_number=12,
            tube_length_m=1.0,
            telescope_type=TelescopeType.TMA,
        )
        t = Telescope(name="Optical Imager", config=tc)
        assert t.optics.aperture_m == pytest.approx(0.5)
        assert t.optics.f_number == pytest.approx(12.0)
        assert t.optics.tube_length_m == pytest.approx(1.0)
        assert t.optics.telescope_type == TelescopeType.TMA

    def test_config_alias_serializes_correctly_to_yaml(
        self, tmp_path: pathlib.Path
    ) -> None:
        tc = TelescopeConfig(
            aperture_m=0.5,
            f_number=12,
            tube_length_m=1.0,
            telescope_type=TelescopeType.TMA,
        )
        scope = Telescope(name="Optical Imager", config=tc)
        payload = Payload(instruments=[scope])
        config = MissionConfig(payload=payload)
        yaml_path = tmp_path / "test.yaml"
        config.to_yaml_file(str(yaml_path))
        content = yaml_path.read_text()
        assert "aperture_m: 0.5" in content
        assert "f_number: 12.0" in content
        assert "tube_length_m: 1.0" in content
        assert "Three Mirror Anastigmat" in content

    def test_payload_legacy_config_key_detected_as_telescope(self) -> None:
        import json

        raw = json.dumps({"instruments": [{"name": "Old Scope", "config": {}}]})
        payload = Payload.model_validate_json(raw)
        assert isinstance(payload.instruments[0], Telescope)


class TestTelescopeConstraint:
    def _sun_constraint(self) -> Constraint:
        return Constraint(sun_constraint=rust_ephem.SunConstraint(min_angle=45.0))

    def test_no_constraint_by_default(self) -> None:
        t = Telescope()
        assert t.constraint is None

    def test_spacecraft_constraint_none_when_no_constraint(self) -> None:
        t = Telescope()
        assert t.spacecraft_constraint is None

    def test_spacecraft_constraint_none_when_constraint_has_no_active_components(
        self,
    ) -> None:
        t = Telescope(constraint=Constraint())
        assert t.spacecraft_constraint is None

    def test_spacecraft_constraint_returns_constraint_config(self) -> None:
        t = Telescope(constraint=self._sun_constraint())
        assert t.spacecraft_constraint is not None

    def test_spacecraft_constraint_no_offset_for_boresight_plus_x(self) -> None:
        # Boresight aligned with spacecraft forward (+x) — skip boresight_offset entirely
        c = self._sun_constraint()
        t = Telescope(boresight=(1.0, 0.0, 0.0), constraint=c)
        assert t.spacecraft_constraint is c.constraint

    def test_spacecraft_constraint_offset_for_off_axis_boresight(self) -> None:
        import math

        boresight = (0.0, math.sin(math.radians(45)), math.cos(math.radians(45)))
        c = self._sun_constraint()
        t = Telescope(boresight=boresight, constraint=c)
        t_default = Telescope(boresight=(1.0, 0.0, 0.0), constraint=c)
        # +X boresight returns the base constraint object (identity short-circuit)
        assert t_default.spacecraft_constraint is c.constraint
        # Off-axis boresight returns a new, distinct boresight-offset object
        assert t.spacecraft_constraint is not None
        assert t.spacecraft_constraint is not c.constraint

    def test_spacecraft_constraint_ignores_clocking_for_directional_keepout(
        self,
    ) -> None:
        half_angle = np.deg2rad(45.0)
        constraint = self._sun_constraint()
        telescope = Telescope(
            mounting=InstrumentMounting(
                body_from_instrument_quaternion_wxyz=(
                    float(np.cos(half_angle)),
                    float(np.sin(half_angle)),
                    0.0,
                    0.0,
                )
            ),
            constraint=constraint,
        )

        assert telescope.boresight == (1.0, 0.0, 0.0)
        assert telescope.spacecraft_constraint is constraint.constraint

    def test_roll_dependent_telescope_local_constraint_is_rejected(self) -> None:
        local_offset = rust_ephem.SunConstraint(min_angle=45.0).boresight_offset(
            yaw_deg=20.0
        )

        with pytest.raises(ValueError, match="must be roll-independent"):
            Telescope(constraint=Constraint(sun_constraint=local_offset))

    def test_combined_telescope_spacecraft_constraint_no_telescopes(self) -> None:
        payload = Payload(instruments=[Instrument()])
        assert payload.combined_telescope_spacecraft_constraint() is None

    def test_combined_telescope_spacecraft_constraint_no_constraints(self) -> None:
        scope = Telescope()
        payload = Payload(instruments=[scope])
        assert payload.combined_telescope_spacecraft_constraint() is None

    def test_combined_telescope_spacecraft_constraint_single_telescope(self) -> None:
        scope = Telescope(constraint=self._sun_constraint())
        payload = Payload(instruments=[scope])
        result = payload.combined_telescope_spacecraft_constraint()
        assert result is not None

    def test_combined_telescope_spacecraft_constraint_multiple_telescopes(self) -> None:
        c = self._sun_constraint()
        scope1 = Telescope(name="T1", constraint=c)
        scope2 = Telescope(name="T2", boresight=(0.0, 0.0, 1.0), constraint=c)
        payload = Payload(instruments=[scope1, scope2])
        result = payload.combined_telescope_spacecraft_constraint()
        assert result is not None

    def test_telescope_for_target_ambiguous_payload_returns_none(self) -> None:
        """A nameless target on two telescopes degrades to body-+X, not a raise."""
        payload = Payload(
            instruments=[
                Telescope(name="T1"),
                Telescope(name="T2", boresight=(0.0, 0.0, 1.0)),
            ]
        )
        assert payload.telescope_for_target(None) is None

    def test_telescope_for_target_unknown_name_raises(self) -> None:
        """An unresolvable name stays a hard error."""
        payload = Payload(instruments=[Telescope(name="T1")])
        with pytest.raises(ValueError, match="does not identify"):
            payload.telescope_for_target("T9")

    def test_telescope_for_target_single_telescope_needs_no_name(self) -> None:
        scope = Telescope(name="T1")
        payload = Payload(instruments=[scope])
        assert payload.telescope_for_target(None) is scope

    def test_a_target_can_name_a_plain_instrument(self) -> None:
        """A name resolves any configured instrument, not only a telescope;
        without a name the single telescope is still the default."""
        cam = Instrument(name="Camera")
        scope = Telescope(name="T1")
        payload = Payload(instruments=[cam, scope])
        assert payload.telescope_for_target("Camera") is cam
        assert payload.telescope_for_target("T1") is scope
        assert payload.telescope_for_target(None) is scope

    def test_an_instrument_observes_through_the_telescope_it_names(self) -> None:
        """The link is by the telescope's name and is kept through a dump
        and a load; an instrument without one has no telescope behind it."""
        scope = Telescope(name="T1", boresight=(0.0, 0.0, 1.0))
        cam = Instrument(name="Camera", telescope="T1")
        other = Instrument(name="Monitor")
        payload = Payload(instruments=[scope, cam, other])

        assert payload.telescope_behind(cam) is scope
        assert payload.telescope_behind(scope) is scope
        assert payload.telescope_behind(other) is None
        assert payload.telescope_behind(None) is None
        again = Payload.model_validate(payload.model_dump(mode="json"))
        loaded = again.telescope_behind(again.instruments[1])
        assert isinstance(again.instruments[1], Instrument)
        assert not isinstance(again.instruments[1], Telescope)
        assert loaded is again.instruments[0]

    def test_an_instrument_names_exactly_one_telescope_of_the_payload(self) -> None:
        with pytest.raises(ValueError, match="does not identify exactly one"):
            Payload(instruments=[Instrument(name="Camera", telescope="T9")])
        with pytest.raises(ValueError, match="does not identify exactly one"):
            # Another plain instrument is not a telescope to observe through.
            Payload(
                instruments=[
                    Instrument(name="Monitor"),
                    Instrument(name="Camera", telescope="Monitor"),
                ]
            )

    def test_a_telescope_does_not_observe_through_another(self) -> None:
        with pytest.raises(ValueError, match="mounting of its own"):
            Payload(
                instruments=[
                    Telescope(name="T1"),
                    Telescope(name="T2", telescope="T1"),
                ]
            )

    def test_combined_skips_non_telescope_instruments(self) -> None:
        cam = Instrument(name="Camera")
        scope = Telescope(constraint=self._sun_constraint())
        payload = Payload(instruments=[cam, scope])
        result = payload.combined_telescope_spacecraft_constraint()
        assert result is not None

    def test_spacecraft_constraint_tracks_mounting_replacement(self) -> None:
        t = Telescope(constraint=self._sun_constraint())
        assert t.spacecraft_constraint is t.constraint.constraint

        t.boresight = (0.0, 1.0, 0.0)

        transformed = t.spacecraft_constraint
        assert isinstance(transformed, rust_ephem.BoresightOffsetConstraint)
        assert transformed.yaw_deg == pytest.approx(90.0)

    def test_full_mount_round_trip_preserves_clocking(self) -> None:
        mounting = InstrumentMounting(
            body_from_instrument_quaternion_wxyz=(0.5, 0.5, 0.5, 0.5)
        )
        restored = Telescope.model_validate_json(
            Telescope(mounting=mounting).model_dump_json()
        )

        assert restored.mounting.body_from_instrument_quaternion_wxyz == pytest.approx(
            mounting.body_from_instrument_quaternion_wxyz
        )


class TestTelescopeConstraintMissionConfig:
    """Integration tests: Telescope.constraint propagates into MissionConfig."""

    def test_telescope_constraint_propagates_to_mission_constraint(self) -> None:
        from conops.config.constraint import Constraint

        scope = Telescope(
            constraint=Constraint(
                sun_constraint=rust_ephem.SunConstraint(min_angle=45.0)
            )
        )
        payload = Payload(instruments=[scope])
        config = MissionConfig(payload=payload)
        assert config.constraint.telescope_hard_constraint is not None

    def test_no_telescope_constraint_leaves_field_none(self) -> None:
        scope = Telescope()  # no constraint
        payload = Payload(instruments=[scope])
        config = MissionConfig(payload=payload)
        assert config.constraint.telescope_hard_constraint is None

    def test_plain_instrument_payload_leaves_telescope_field_none(self) -> None:
        payload = Payload(instruments=[Instrument()])
        config = MissionConfig(payload=payload)
        assert config.constraint.telescope_hard_constraint is None

    def test_off_axis_telescope_constraint_appears_in_roll_dependent_constraint(
        self,
    ) -> None:
        # Off-axis boresight forces boresight_offset() → BoresightOffsetConstraint leaf.
        # roll_dependent_constraint should tree-walk telescope_hard_constraint and find it.

        scope = Telescope(
            boresight=(0.0, 0.0, 1.0),
            constraint=Constraint(
                sun_constraint=rust_ephem.SunConstraint(min_angle=45.0)
            ),
        )
        payload = Payload(instruments=[scope])
        config = MissionConfig(payload=payload)
        assert config.constraint.telescope_hard_constraint is not None
        assert config.constraint.roll_dependent_constraint is not None

    def test_on_axis_telescope_constraint_not_in_roll_dependent_constraint(
        self,
    ) -> None:
        # Default boresight (1,0,0) — spacecraft_constraint returns the base SunConstraint
        # directly, with no boresight_offset wrapper.  The tree walk finds no
        # BoresightOffsetConstraint leaves, so roll_dependent_constraint is None
        # (assuming no star-tracker or radiator constraints are configured).
        from conops.config.spacecraft_bus import SpacecraftBus
        from conops.config.star_tracker import StarTrackerConfiguration

        scope = Telescope(
            boresight=(1.0, 0.0, 0.0),
            constraint=Constraint(
                sun_constraint=rust_ephem.SunConstraint(min_angle=45.0)
            ),
        )
        payload = Payload(instruments=[scope])
        # Use a bus with no star trackers so the only potential source is the telescope
        bus = SpacecraftBus(star_trackers=StarTrackerConfiguration(star_trackers=[]))
        config = MissionConfig(payload=payload, spacecraft_bus=bus)
        assert config.constraint.telescope_hard_constraint is not None
        assert config.constraint.roll_dependent_constraint is None


class TestSunConeOnBothAxes:
    """A Sun cone in an imaging-quality field is about the telescope's line
    of sight and one in the safety constraint about the spacecraft
    boresight, so both together are flagged once a telescope is offset."""

    OFFSET = (float(np.cos(np.radians(4.0))), float(np.sin(np.radians(4.0))), 0.0)

    @staticmethod
    def _config(boresight: tuple[float, float, float], **constraints: object):  # type: ignore[no-untyped-def]
        return MissionConfig(
            payload=Payload(instruments=[Telescope(name="T1", boresight=boresight)]),
            constraint=Constraint(**constraints),
        )

    def test_an_offset_telescope_with_the_sun_kept_from_both_axes_warns(self) -> None:
        with pytest.warns(SunConeOnBothAxesWarning, match="'T1'"):
            self._config(
                self.OFFSET,
                sun_constraint=rust_ephem.SunConstraint(min_angle=54.0),
                safety_constraint=rust_ephem.SunConstraint(min_angle=54.0)
                | rust_ephem.MoonConstraint(min_angle=5.0),
            )

    @pytest.mark.parametrize(
        ("boresight", "constraints"),
        [
            # The Sun kept from the spacecraft boresight alone.
            (
                OFFSET,
                {
                    "sun_constraint": None,
                    "safety_constraint": rust_ephem.SunConstraint(min_angle=54.0),
                },
            ),
            # The Sun kept from the line of sight alone.
            (
                OFFSET,
                {
                    "sun_constraint": rust_ephem.SunConstraint(min_angle=54.0),
                    "safety_constraint": rust_ephem.MoonConstraint(min_angle=5.0),
                },
            ),
            # A telescope along the spacecraft boresight: the axes are one.
            (
                (1.0, 0.0, 0.0),
                {
                    "sun_constraint": rust_ephem.SunConstraint(min_angle=54.0),
                    "safety_constraint": rust_ephem.SunConstraint(min_angle=54.0),
                },
            ),
        ],
        ids=["boresight only", "line of sight only", "telescope on the boresight"],
    )
    def test_other_configurations_do_not_warn(
        self, boresight: tuple[float, float, float], constraints: dict[str, object]
    ) -> None:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error", SunConeOnBothAxesWarning)
            self._config(boresight, **constraints)
