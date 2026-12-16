"""Telemetry data storage for DITL simulations."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from ..common import ACSMode


class SolarArrayDriveAngle(BaseModel):
    """Executed finite-drive angle identified independently of list ordering."""

    model_config = ConfigDict(frozen=True)

    panel_index: int = Field(ge=0, description="Index in the configured panel list")
    panel_name: str = Field(description="Configured panel name")
    angle_deg: float = Field(description="Executed physical drive angle in degrees")


# Union of every possible Housekeeping field's value type, for dynamic
# by-name field extraction (extract_field/extract_fields below).
HousekeepingFieldValue = (
    datetime
    | float
    | int
    | bool
    | str
    | ACSMode
    | list[bool]
    | list[float]
    | list[SolarArrayDriveAngle]
    | dict[str, dict[str, float]]
    | None
)


class Housekeeping(BaseModel):
    """
    Housekeeping telemetry record from ACS.

    Records spacecraft state and power data at a single timestep.

    Attributes:
        timestamp: UTC timestamp of the recording
        ra: Right ascension of the spacecraft boresight in degrees
        dec: Declination of the spacecraft boresight in degrees
        roll: Roll angle in degrees
        telescope_ra: Right ascension of the telescope's line of sight in
            degrees: the boresight of the telescope observing, or of the
            payload's one telescope, at the attitude held. The spacecraft
            boresight's where no telescope has a mounting of its own
        telescope_dec: Declination of the telescope's line of sight in degrees
        roll_offset_deg: Signed offset from the solar-optimal roll (degrees, [-180, 180)); meaningful only during SCIENCE mode
        acs_mode: Current ACS mode (SCIENCE, SLEWING, SAFE, SAA, etc.)
        panel_illumination: Solar panel illumination fraction (0-1)
        power_usage: Total power usage in W
        power_bus: Spacecraft bus power usage in W
        power_payload: Payload power usage in W
        battery_level: Battery state of charge (0-1)
        charge_state: Battery charging state (0=discharging, 1=charging)
        battery_alert: Battery alert level (0/1/2)
        obsid: Current observation ID
        recorder_volume_gb: Recorder data volume in Gb
        recorder_fill_fraction: Recorder fill fraction (0-1)
        recorder_alert: Recorder alert level (0/1/2)
        sun_angle_deg: Angular distance from the spacecraft boresight to the Sun in degrees
        telescope_sun_angle_deg: Angular distance from the telescope's line of sight to the Sun in degrees
        telescope_earth_angle_deg: Angular distance from the telescope's line of sight to the Earth in degrees
        telescope_moon_angle_deg: Angular distance from the telescope's line of sight to the Moon in degrees
        for_solid_angle_sr: Instantaneous field-of-regard solid angle in steradians
        in_eclipse: Whether spacecraft is in eclipse
        quat_w: Attitude quaternion scalar component (w)
        quat_x: Attitude quaternion vector component (x)
        quat_y: Attitude quaternion vector component (y)
        quat_z: Attitude quaternion vector component (z)
        gravity_gradient_torque_body_n_m: Gravity-gradient torque in body coordinates (N m)
        disturbance_torques_body_n_m: Each tracked torque source's body torque, by name (N m)
        disturbance_torque_body_n_m: The tracked sources' total body torque (N m)
        geomagnetic_field_body_t: The geomagnetic field in body coordinates (T), where used
        atmosphere_density_kg_m3: The atmosphere's density (kg/m³), where drag is tracked
        stored_momentum_body_n_m_s: Accumulated stored momentum in body coordinates (N m s)
        stored_momentum_norm_n_m_s: Norm of accumulated stored momentum (N m s)
        actuator_momentum_body_n_m_s: What the wheels hold in body coordinates, the stored momentum less the body's own while it turns (N m s)
        actuator_momentum_norm_n_m_s: Norm of what the wheels hold (N m s)
        wheel_momentum_n_m_s: Each configured wheel's momentum along its spin axis (N m s)
    """

    timestamp: datetime = Field(description="UTC timestamp")
    ra: float | None = Field(
        default=None,
        description="Right ascension of the spacecraft boresight in degrees",
    )
    dec: float | None = Field(
        default=None, description="Declination of the spacecraft boresight in degrees"
    )
    telescope_ra: float | None = Field(
        default=None,
        description=(
            "Right ascension of the telescope's line of sight in degrees: the "
            "boresight of the telescope observing, or of the payload's one "
            "telescope, at the attitude held"
        ),
    )
    telescope_dec: float | None = Field(
        default=None,
        description="Declination of the telescope's line of sight in degrees",
    )
    roll: float | None = Field(default=0.0, description="Roll angle in degrees")
    roll_offset_deg: float | None = Field(
        default=None,
        description=(
            "Signed offset (degrees, wrapped to [-180, 180)) from the unconstrained "
            "solar-optimal roll. Populated every tick; only operationally meaningful "
            "as a power-penalty proxy during SCIENCE mode (values during slews and "
            "other transitional modes reflect interpolated roll and have no power "
            "interpretation)."
        ),
    )
    acs_mode: ACSMode | int | None = Field(default=None, description="ACS mode")
    collection_seconds: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        description=(
            "Collection in the timestep starting at this timestamp; excludes setup "
            "and teardown. Calibration collection is identified by calibration=True"
        ),
    )
    calibration: bool = Field(
        default=False,
        description="Whether the active observation step collects calibration rather than science",
    )
    panel_illumination: float | None = Field(
        default=None, description="Solar panel illumination fraction (0-1)"
    )
    solar_array_drive_angles: list[SolarArrayDriveAngle] | None = Field(
        default=None,
        description=(
            "Executed finite single-axis solar-array drive angles with stable "
            "configured panel identity"
        ),
    )

    @property
    def solar_array_drive_angles_deg(self) -> list[float] | None:
        """Compatibility view of drive angles in configured driven-panel order."""
        if self.solar_array_drive_angles is None:
            return None
        return [entry.angle_deg for entry in self.solar_array_drive_angles]

    instrument_modes: dict[str, str] | None = Field(
        default=None,
        description=(
            "The mode each instrument with modes is in at this timestep, by "
            "name: the observation's for the instruments it uses, IDLE or a "
            "mode named like the ACS mode for the rest; None when no "
            "instrument defines modes"
        ),
    )

    power_usage: float | None = Field(
        default=None, description="Total power usage in W"
    )
    power_bus: float | None = Field(
        default=None, description="Spacecraft bus power usage in W"
    )
    power_payload: float | None = Field(
        default=None, description="Payload power usage in W"
    )
    battery_level: float | None = Field(
        default=None, description="Battery state of charge (0-1)"
    )
    charge_state: int | None = Field(default=None, description="Battery charging state")
    battery_alert: int | None = Field(
        default=None, description="Battery alert level (0/1/2)"
    )
    obsid: int | None = Field(default=None, description="Current observation ID")
    recorders: dict[str, dict[str, float]] = Field(default_factory=dict)
    recorder_volume_gb: float | None = Field(
        default=None, description="Recorder data volume in Gb"
    )
    recorder_fill_fraction: float | None = Field(
        default=None, description="Recorder fill fraction (0-1)"
    )
    recorder_alert: int | None = Field(
        default=None, description="Recorder alert level (0/1/2)"
    )
    sun_angle_deg: float | None = Field(
        default=None,
        description="Angular distance from the spacecraft boresight to Sun in degrees",
    )
    earth_angle_deg: float | None = Field(
        default=None,
        description=(
            "Angular distance from the spacecraft boresight to Earth in degrees"
        ),
    )
    moon_angle_deg: float | None = Field(
        default=None,
        description="Angular distance from the spacecraft boresight to Moon in degrees",
    )
    telescope_sun_angle_deg: float | None = Field(
        default=None,
        description=(
            "Angular distance from the telescope's line of sight to Sun in degrees"
        ),
    )
    telescope_earth_angle_deg: float | None = Field(
        default=None,
        description=(
            "Angular distance from the telescope's line of sight to Earth in degrees"
        ),
    )
    telescope_moon_angle_deg: float | None = Field(
        default=None,
        description=(
            "Angular distance from the telescope's line of sight to Moon in degrees"
        ),
    )
    for_solid_angle_sr: float | None = Field(
        default=None,
        description="Instantaneous field-of-regard solid angle in steradians",
    )
    in_eclipse: bool | None = Field(
        default=None, description="Whether spacecraft is in eclipse"
    )
    star_tracker_hard_violations: int | None = Field(
        default=None, description="Number of star trackers violating hard constraints"
    )
    star_tracker_soft_violations: bool | None = Field(
        default=None, description="Whether any star tracker violates soft constraints"
    )
    star_tracker_functional_count: int | None = Field(
        default=None, description="Number of functional star trackers"
    )
    star_tracker_status: list[bool] | None = Field(
        default=None,
        description=(
            "Per-tracker functional status list (True = functional / not in soft constraint, "
            "False = degraded).  Index order matches StarTrackerConfiguration.star_trackers."
        ),
    )
    in_constraint: str | None = Field(
        default=None,
        description=(
            "Name of any globally configured constraint violated by the attitude "
            "(legacy diagnostic; not scoped by ACS mode)"
        ),
    )
    attitude_constraint: str | None = Field(
        default=None,
        description="Name of active scoped attitude constraint violation (if any)",
    )
    attitude_constraint_scope: str | None = Field(
        default=None,
        description="Configured attitude constraint scope label for active violation",
    )
    ppt_unavailable: bool | None = Field(
        default=None,
        description=(
            "True when no PPT could be dispatched (queue empty or all candidates "
            "rejected this step); False when a PPT slew was successfully enqueued; "
            "None while a pass is in progress or before the first fetch attempt."
        ),
    )
    radiator_hard_violations: int | None = Field(
        default=None, description="Number of radiators violating hard constraints"
    )
    telescope_hard_violations: int | None = Field(
        default=None,
        description="1 if telescope hard constraint is violated, 0 otherwise",
    )
    radiator_sun_exposure: float | None = Field(
        default=None, description="Area-weighted radiator sun exposure (0-1)"
    )
    radiator_earth_exposure: float | None = Field(
        default=None, description="Area-weighted radiator earth exposure (0-1)"
    )
    radiator_heat_dissipation_w: float | None = Field(
        default=None, description="Total estimated radiator heat dissipation in watts"
    )
    sun_body_vector: list[float] | None = Field(
        default=None,
        description="Unit vector toward the Sun in spacecraft body frame [x, y, z]",
    )
    earth_body_vector: list[float] | None = Field(
        default=None,
        description="Unit vector toward the Earth in spacecraft body frame [x, y, z]",
    )
    quat_w: float | None = Field(
        default=None, description="Attitude quaternion scalar component w"
    )
    quat_x: float | None = Field(
        default=None, description="Attitude quaternion vector component x"
    )
    quat_y: float | None = Field(
        default=None, description="Attitude quaternion vector component y"
    )
    quat_z: float | None = Field(
        default=None, description="Attitude quaternion vector component z"
    )
    gravity_gradient_torque_body_n_m: list[float] | None = Field(
        default=None,
        description="Gravity-gradient torque in body coordinates [x, y, z], in N m",
    )
    stored_momentum_body_n_m_s: list[float] | None = Field(
        default=None,
        description="Accumulated stored momentum in body coordinates [x, y, z], in N m s",
    )
    stored_momentum_norm_n_m_s: float | None = Field(
        default=None,
        description="Norm of accumulated stored momentum, in N m s",
    )
    actuator_momentum_body_n_m_s: list[float] | None = Field(
        default=None,
        description=(
            "What the wheels hold in body coordinates [x, y, z], in N m s: the "
            "stored momentum less the body's own, I·ω, while it turns"
        ),
    )
    actuator_momentum_norm_n_m_s: float | None = Field(
        default=None,
        description="Norm of what the wheels hold, in N m s",
    )
    wheel_momentum_n_m_s: list[float] | None = Field(
        default=None,
        description=(
            "Each configured wheel's momentum along its spin axis, in N m s, in "
            "the order the wheels are configured: its share of what the wheels "
            "hold; None without wheels"
        ),
    )
    disturbance_torques_body_n_m: dict[str, list[float]] | None = Field(
        default=None,
        description=(
            "Each tracked torque source's torque in body coordinates [x, y, z], "
            "in N m, by source name"
        ),
    )
    disturbance_torque_body_n_m: list[float] | None = Field(
        default=None,
        description="The tracked torque sources' total in body coordinates, in N m",
    )
    geomagnetic_field_body_t: list[float] | None = Field(
        default=None,
        description=(
            "The geomagnetic field in body coordinates [x, y, z], in tesla, "
            "where a tracked source uses it"
        ),
    )
    atmosphere_density_kg_m3: float | None = Field(
        default=None,
        description="The atmosphere's density at the sample, in kg/m³, where drag is tracked",
    )

    @classmethod
    def extract_field(
        cls, records: list["Housekeeping"], field_name: str
    ) -> list[HousekeepingFieldValue]:
        """
        Extract a single field from a list of Housekeeping records.

        Parameters
        ----------
        records : list[Housekeeping]
            List of housekeeping records
        field_name : str
            Name of the field to extract (must be a valid Housekeeping attribute)

        Returns
        -------
        list[HousekeepingFieldValue]
            List of field values from all records

        Raises
        ------
        AttributeError
            If field_name is not a valid Housekeeping attribute
        """
        if not records:
            return []
        return [getattr(record, field_name) for record in records]

    @classmethod
    def extract_fields(
        cls, records: list["Housekeeping"], field_names: list[str]
    ) -> dict[str, list[HousekeepingFieldValue]]:
        """
        Extract multiple fields from a list of Housekeeping records.

        Parameters
        ----------
        records : list[Housekeeping]
            List of housekeeping records
        field_names : list[str]
            Names of fields to extract (must be valid Housekeeping attributes)

        Returns
        -------
        dict[str, list[HousekeepingFieldValue]]
            Dictionary mapping field names to lists of values

        Raises
        ------
        AttributeError
            If any field_name is not a valid Housekeeping attribute
        """
        if not records:
            return {name: [] for name in field_names}
        return {name: cls.extract_field(records, name) for name in field_names}


class PayloadData(BaseModel):
    """
    Payload data record.

    Records a data generation event with timestamp and data size.

    Attributes:
        timestamp: UTC timestamp of the data record
        data_size_gb: Size of data generated in Gb
    """

    timestamp: datetime = Field(description="UTC timestamp")
    data_size_gb: float = Field(description="Size of data generated in Gb")


class HousekeepingList(list[Housekeeping]):
    """List of Housekeeping records with convenient property access to fields."""

    @property
    def timestamp(self) -> list[datetime | None]:
        """Get timestamp values from all housekeeping records."""
        return [hk.timestamp for hk in self]

    @property
    def ra(self) -> list[float | None]:
        """Get RA values from all housekeeping records."""
        return [hk.ra for hk in self]

    @property
    def dec(self) -> list[float | None]:
        """Get Dec values from all housekeeping records."""
        return [hk.dec for hk in self]

    @property
    def roll(self) -> list[float | None]:
        """Get roll values from all housekeeping records."""
        return [hk.roll for hk in self]

    @property
    def roll_offset_deg(self) -> list[float | None]:
        """Get roll offset from solar-optimal values from all housekeeping records."""
        return [hk.roll_offset_deg for hk in self]

    @property
    def acs_mode(self) -> list[ACSMode | int | None]:
        """Get ACS mode values from all housekeeping records."""
        return [hk.acs_mode for hk in self]

    @property
    def instrument_modes(self) -> list[dict[str, str] | None]:
        """Get the instrument modes from all housekeeping records."""
        return [hk.instrument_modes for hk in self]

    @property
    def panel_illumination(self) -> list[float | None]:
        """Get panel illumination values from all housekeeping records."""
        return [hk.panel_illumination for hk in self]

    @property
    def power_usage(self) -> list[float | None]:
        """Get power usage values from all housekeeping records."""
        return [hk.power_usage for hk in self]

    @property
    def power_bus(self) -> list[float | None]:
        """Get power bus values from all housekeeping records."""
        return [hk.power_bus for hk in self]

    @property
    def power_payload(self) -> list[float | None]:
        """Get power payload values from all housekeeping records."""
        return [hk.power_payload for hk in self]

    @property
    def battery_level(self) -> list[float | None]:
        """Get battery level values from all housekeeping records."""
        return [hk.battery_level for hk in self]

    @property
    def charge_state(self) -> list[int | None]:
        """Get charge state values from all housekeeping records."""
        return [hk.charge_state for hk in self]

    @property
    def battery_alert(self) -> list[int | None]:
        """Get battery alert values from all housekeeping records."""
        return [hk.battery_alert for hk in self]

    @property
    def obsid(self) -> list[int | None]:
        """Get obsid values from all housekeeping records."""
        return [hk.obsid for hk in self]

    @property
    def recorder_volume_gb(self) -> list[float | None]:
        """Get recorder volume values from all housekeeping records."""
        return [hk.recorder_volume_gb for hk in self]

    @property
    def recorder_fill_fraction(self) -> list[float | None]:
        """Get recorder fill fraction values from all housekeeping records."""
        return [hk.recorder_fill_fraction for hk in self]

    @property
    def recorder_alert(self) -> list[int | None]:
        """Get recorder alert values from all housekeeping records."""
        return [hk.recorder_alert for hk in self]

    @property
    def sun_angle_deg(self) -> list[float | None]:
        """Get sun angle values from all housekeeping records."""
        return [hk.sun_angle_deg for hk in self]

    @property
    def earth_angle_deg(self) -> list[float | None]:
        """Get earth angle values from all housekeeping records."""
        return [hk.earth_angle_deg for hk in self]

    @property
    def moon_angle_deg(self) -> list[float | None]:
        """Get moon angle values from all housekeeping records."""
        return [hk.moon_angle_deg for hk in self]

    @property
    def telescope_ra(self) -> list[float | None]:
        """Get the telescope line of sight's RA from all housekeeping records."""
        return [hk.telescope_ra for hk in self]

    @property
    def telescope_dec(self) -> list[float | None]:
        """Get the telescope line of sight's Dec from all housekeeping records."""
        return [hk.telescope_dec for hk in self]

    @property
    def telescope_sun_angle_deg(self) -> list[float | None]:
        """Get the telescope's Sun angle from all housekeeping records."""
        return [hk.telescope_sun_angle_deg for hk in self]

    @property
    def telescope_earth_angle_deg(self) -> list[float | None]:
        """Get the telescope's Earth angle from all housekeeping records."""
        return [hk.telescope_earth_angle_deg for hk in self]

    @property
    def telescope_moon_angle_deg(self) -> list[float | None]:
        """Get the telescope's Moon angle from all housekeeping records."""
        return [hk.telescope_moon_angle_deg for hk in self]

    @property
    def for_solid_angle_sr(self) -> list[float | None]:
        """Get FOR solid-angle values from all housekeeping records."""
        return [hk.for_solid_angle_sr for hk in self]

    @property
    def in_eclipse(self) -> list[bool | None]:
        """Get eclipse state values from all housekeeping records."""
        return [hk.in_eclipse for hk in self]

    @property
    def star_tracker_hard_violations(self) -> list[int | None]:
        """Get star tracker hard violation counts from all housekeeping records."""
        return [hk.star_tracker_hard_violations for hk in self]

    @property
    def star_tracker_soft_violations(self) -> list[bool | None]:
        """Get star tracker soft violation states from all housekeeping records."""
        return [hk.star_tracker_soft_violations for hk in self]

    @property
    def star_tracker_functional_count(self) -> list[int | None]:
        """Get star tracker functional counts from all housekeeping records."""
        return [hk.star_tracker_functional_count for hk in self]

    @property
    def star_tracker_status(self) -> list[list[bool] | None]:
        """Get per-tracker functional status from all housekeeping records."""
        return [hk.star_tracker_status for hk in self]

    @property
    def in_constraint(self) -> list[str | None]:
        """Get violated constraint names from all housekeeping records."""
        return [hk.in_constraint for hk in self]

    @property
    def attitude_constraint(self) -> list[str | None]:
        """Get active scoped attitude constraint violations from all records."""
        return [hk.attitude_constraint for hk in self]

    @property
    def attitude_constraint_scope(self) -> list[str | None]:
        """Get active scoped attitude constraint labels from all records."""
        return [hk.attitude_constraint_scope for hk in self]

    @property
    def radiator_hard_violations(self) -> list[int | None]:
        """Get radiator hard violation counts from all housekeeping records."""
        return [hk.radiator_hard_violations for hk in self]

    @property
    def telescope_hard_violations(self) -> list[int | None]:
        """Get telescope hard violation flags (0/1) from all housekeeping records."""
        return [hk.telescope_hard_violations for hk in self]

    @property
    def radiator_sun_exposure(self) -> list[float | None]:
        """Get radiator sun exposure from all housekeeping records."""
        return [hk.radiator_sun_exposure for hk in self]

    @property
    def radiator_earth_exposure(self) -> list[float | None]:
        """Get radiator earth exposure from all housekeeping records."""
        return [hk.radiator_earth_exposure for hk in self]

    @property
    def radiator_heat_dissipation_w(self) -> list[float | None]:
        """Get radiator heat dissipation estimates from all housekeeping records."""
        return [hk.radiator_heat_dissipation_w for hk in self]

    @property
    def sun_body_vector(self) -> list[list[float] | None]:
        """Get Sun body-frame unit vectors from all housekeeping records."""
        return [hk.sun_body_vector for hk in self]

    @property
    def earth_body_vector(self) -> list[list[float] | None]:
        """Get Earth body-frame unit vectors from all housekeeping records."""
        return [hk.earth_body_vector for hk in self]

    @property
    def quat_w(self) -> list[float | None]:
        """Get attitude quaternion w components from all housekeeping records."""
        return [hk.quat_w for hk in self]

    @property
    def quat_x(self) -> list[float | None]:
        """Get attitude quaternion x components from all housekeeping records."""
        return [hk.quat_x for hk in self]

    @property
    def quat_y(self) -> list[float | None]:
        """Get attitude quaternion y components from all housekeeping records."""
        return [hk.quat_y for hk in self]

    @property
    def quat_z(self) -> list[float | None]:
        """Get attitude quaternion z components from all housekeeping records."""
        return [hk.quat_z for hk in self]

    @property
    def gravity_gradient_torque_body_n_m(self) -> list[list[float] | None]:
        """Get body-frame gravity-gradient torque vectors from all records."""
        return [hk.gravity_gradient_torque_body_n_m for hk in self]

    @property
    def stored_momentum_body_n_m_s(self) -> list[list[float] | None]:
        """Get body-frame stored-momentum vectors from all records."""
        return [hk.stored_momentum_body_n_m_s for hk in self]

    @property
    def stored_momentum_norm_n_m_s(self) -> list[float | None]:
        """Get stored-momentum norms from all records."""
        return [hk.stored_momentum_norm_n_m_s for hk in self]

    @property
    def actuator_momentum_body_n_m_s(self) -> list[list[float] | None]:
        """Get the body-frame momentum the wheels hold from all records."""
        return [hk.actuator_momentum_body_n_m_s for hk in self]

    @property
    def actuator_momentum_norm_n_m_s(self) -> list[float | None]:
        """Get the norms of what the wheels hold from all records."""
        return [hk.actuator_momentum_norm_n_m_s for hk in self]

    @property
    def wheel_momentum_n_m_s(self) -> list[list[float] | None]:
        """Get each wheel's momentum along its spin axis from all records."""
        return [hk.wheel_momentum_n_m_s for hk in self]

    @property
    def disturbance_torques_body_n_m(self) -> list[dict[str, list[float]] | None]:
        """Get each source's body-frame torque, by name, from all records."""
        return [hk.disturbance_torques_body_n_m for hk in self]

    @property
    def disturbance_torque_body_n_m(self) -> list[list[float] | None]:
        """Get the sources' total body-frame torque from all records."""
        return [hk.disturbance_torque_body_n_m for hk in self]

    @property
    def geomagnetic_field_body_t(self) -> list[list[float] | None]:
        """Get the body-frame geomagnetic field from all records."""
        return [hk.geomagnetic_field_body_t for hk in self]

    @property
    def atmosphere_density_kg_m3(self) -> list[float | None]:
        """The atmosphere's density at each sample, in kg/m³, where drag is tracked."""
        return [hk.atmosphere_density_kg_m3 for hk in self]


class Telemetry(BaseModel):
    """
    Container for telemetry data from a DITL simulation.

    Stores housekeeping records (ACS state at each timestep) and payload data records
    (data generation events), organized as lists of typed records rather than parallel arrays.

    Attributes:
        housekeeping: List of Housekeeping records from the simulation
        data: List of PayloadData records generated during the simulation
    """

    housekeeping: HousekeepingList = Field(
        default_factory=HousekeepingList, description="List of housekeeping records"
    )
    data: list[PayloadData] = Field(
        default_factory=list, description="List of payload data records"
    )

    model_config = ConfigDict(arbitrary_types_allowed=True)
