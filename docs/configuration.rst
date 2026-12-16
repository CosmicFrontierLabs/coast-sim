Mission Configuration
=====================

The :class:`~conops.config.MissionConfig` class is the central configuration object in COASTSim.
It aggregates all spacecraft subsystem configurations into a single, serializable Pydantic model
that can be passed to DITL simulations.

Overview
--------

``MissionConfig`` serves as the complete definition of your spacecraft, including:

* Spacecraft bus properties (power, attitude control, communications)
* Solar panel configuration and power generation
* Payload instruments and data generation
* Battery specifications
* Pointing constraints (Sun, Moon, Earth limb avoidance)
* Ground station network
* Onboard data recorder
* Fault management system
* Visualization settings

Creating a Configuration
------------------------

There are several ways to create a ``MissionConfig``:

**1. Default Configuration**

Create a configuration with all default values:

.. code-block:: python

   from conops.config import MissionConfig

   config = MissionConfig()

**2. Programmatic Configuration**

Build a configuration by specifying individual components:

.. code-block:: python

   from conops.config import (
       MissionConfig,
       SpacecraftBus,
       SolarPanelSet,
       SolarPanel,
       Payload,
       Instrument,
       Battery,
       Constraint,
       GroundStationRegistry,
       GroundStation,
       OnboardRecorder,
       FaultManagement,
   )

   config = MissionConfig(
       name="My Space Telescope",
       spacecraft_bus=SpacecraftBus(...),
       solar_panel=SolarPanelSet(...),
       payload=Payload(...),
       battery=Battery(...),
       constraint=Constraint(...),
       ground_stations=GroundStationRegistry(...),
       recorder=OnboardRecorder(...),
       fault_management=FaultManagement(...),
   )

**3. Load from JSON File**

Load a pre-defined configuration from a JSON file:

.. code-block:: python

   config = MissionConfig.from_json_file("spacecraft_config.json")

**4. Load from YAML File**

Load a pre-defined configuration from a YAML file (typically more human-readable than JSON):

.. code-block:: python

   config = MissionConfig.from_yaml_file("spacecraft_config.yaml")

**5. Save to JSON File**

Save a configuration to JSON for version control or sharing:

.. code-block:: python

   config.to_json_file("spacecraft_config.json")

**6. Save to YAML File**

Save a configuration to YAML with helpful annotations explaining units and purpose:

.. code-block:: python

   config.to_yaml_file("spacecraft_config.yaml")

The YAML output includes comprehensive comments explaining:

- Default units for physical quantities (power in Watts, time in seconds, etc.)
- Purpose and meaning of configuration settings
- Valid ranges or constraints where applicable

This makes YAML configurations particularly useful for:

- Human review and editing
- Documentation and configuration examples
- Onboarding new team members
- Version control with readable diffs

Configuration Components
------------------------

name
~~~~

A human-readable name for the mission configuration.

.. code-block:: python

   name: str = "Default Config"

Example:

.. code-block:: python

   config = MissionConfig(name="STROBE-X Observatory")

random_seed
~~~~~~~~~~~

An optional integer seed for stochastic planning decisions.

.. code-block:: python

   random_seed: int | None = None

When set, COASTSim uses this value to seed the random-number generators that break
scheduling ties and select ground-station pass opportunities.  Identical seeds produce
identical plans across runs with the same inputs, making simulation results reproducible
and regression-testable.

When ``None`` (the default), system-time entropy is used, so each run may produce
different orderings when targets have equal merit or multiple ground stations are visible
simultaneously.

Example:

.. code-block:: python

   config = MissionConfig(name="Reproducible Run", random_seed=42)

attitude_constraint_scopes
~~~~~~~~~~~~~~~~~~~~~~~~~~

Controls which constraints are checked against the executed attitude timeline during
post-run plan validation.

.. code-block:: python

   attitude_constraint_scopes: dict[str, list[AttitudeConstraintScope]] = <mode-specific defaults>

**Background**

At the end of every :meth:`~conops.ditl.queue_ditl.QueueDITL.run`, COASTSim compares
the exported plan against the ACS telemetry it actually produced — a step called *plan
execution validation*.  One part of that validation scans every attitude sample in the
telemetry and checks whether the spacecraft was pointing somewhere it shouldn't have been.

Not all modes are held to the same standard.  During ``SCIENCE`` mode a pointing
violation is unambiguously a simulation bug.  During ``SLEWING`` the spacecraft is
actively rotating between targets and may briefly sweep through a soft-constraint zone
by design — flagging that as an error would produce false positives.  The
``attitude_constraint_scopes`` map lets you express, per ACS mode, which categories
of attitude constraints the scheduler is expected to enforce.

If any sample fails its configured scope check, a
:class:`~conops.ditl.plan_validator.PlanExecutionMismatch` is recorded and
:meth:`~conops.ditl.queue_ditl.QueueDITL.run` raises
:exc:`~conops.ditl.plan_validator.PlanExecutionMismatchError` before returning.  The error
message includes the first few violations — mode, obsid, RA/Dec/roll, and the constraint
name — to aid debugging.

**Scheduler admission guarantees vs. FM-monitored runtime conditions**

Not every constraint violation is a scheduling failure. The scopes per mode encode
which violations the scheduler claims to prevent, and therefore which post-simulation
telemetry samples should be reported as planning mismatches. Fault Management still
monitors configured telemetry thresholds at runtime.

* **Scheduler admission guarantee** — a constraint the scheduler evaluates via
  ``in_constraint()`` before accepting an attitude into the plan.  If telemetry shows
  a violation in one of these modes, the scheduler broke its contract and the simulation
  records a :class:`~conops.ditl.plan_validator.PlanExecutionMismatch`.  This covers the
  configured scopes for that mode.

* **FM-monitored runtime condition** — a violation outside the selected validation
  scopes (for example, an imaging-quality constraint while a mode is configured only
  with ``hardware_safety``). The simulation's Fault Management system dispatches a
  :class:`~conops.config.fault_management.FaultEvent` in real time when a configured
  threshold is crossed; the post-simulation validator does not raise a mismatch for
  violations outside the mode's scoped contract.

**Scope values** (:class:`~conops.config.AttitudeConstraintScope`):

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Value
     - Behaviour
   * - ``"hardware_safety"``
     - Hardware/instrument hard keepouts: explicit safety constraints,
       star-tracker hard, radiator hard, and telescope hard.
   * - ``"imaging_quality"``
     - Science/image-quality constraints: Sun, Moon, Earth limb, orbit,
       anti-Sun, star-tracker soft, and explicit science constraints.
   * - ``"power_generation"``
     - Solar-panel / power-positive attitude constraints.
   * - ``"ground_contact"``
     - Ground-contact attitude constraints, when configured.

An empty list disables post-run attitude constraint validation for that ACS mode.

**Default scopes per ACS mode:**

.. list-table::
   :header-rows: 1
   :widths: 20 45 35

   * - ACS Mode
     - Default Scopes
     - Rationale
   * - ``SCIENCE``
     - ``hardware_safety``, ``imaging_quality``, ``power_generation``
     - Science observations must be safe, image-valid, and power-valid.
   * - ``CHARGING``
     - ``hardware_safety``, ``power_generation``
     - Emergency charging must be safe and power-positive, but does not inherit
       imaging-quality keepouts.
   * - ``SLEWING``
     - ``hardware_safety``
     - Slews must avoid hard hardware keepouts.
   * - ``PASS``
     - ``hardware_safety``, ``power_generation``, ``ground_contact``
     - Ground-station tracking must be safe, power-valid, and satisfy contact-specific
       pointing constraints.
   * - ``SAA``
     - ``hardware_safety``
     - SAA attitude must avoid hard hardware keepouts.
   * - ``SAFE``
     - ``hardware_safety``, ``power_generation``
     - Safe-mode attitude must be hardware-safe and power-valid.
   * - ``IDLE``
     - ``hardware_safety``
     - Idle hold attitude must avoid hard hardware keepouts.
   * - ``ACTIVITY``
     - The scopes of ``IDLE``
     - A scheduled activity's hold meets the scopes configured for ``IDLE``,
       unless ``ACTIVITY`` is given scopes of its own.

**Overriding scopes for individual modes:**

Pass a partial dict — only the modes you specify are overridden; all others keep their
defaults.  Keys can be :class:`~conops.common.ACSMode` enum members, their integer
values, or their string names.

.. code-block:: python

   from conops.config import AttitudeConstraintScope, MissionConfig
   from conops.common import ACSMode

   config = MissionConfig(
       attitude_constraint_scopes={
           # Disable post-run attitude validation for SLEWING if a separate
           # slew constraint is already enforced by the ACS slew algorithm.
           ACSMode.SLEWING: [],
           # Add imaging-quality validation to PASS for a strict mission context.
           "PASS": [
               AttitudeConstraintScope.HARDWARE_SAFETY,
               AttitudeConstraintScope.IMAGING_QUALITY,
               AttitudeConstraintScope.POWER_GENERATION,
               AttitudeConstraintScope.GROUND_CONTACT,
           ],
       }
   )

**YAML configuration:**

When loading a config from YAML, use the mode name string as the key and a list of
scope strings as the value.  Omitted modes retain their defaults.

.. code-block:: yaml

   attitude_constraint_scopes:
     SLEWING: []
     PASS:
       - hardware_safety
       - power_generation
       - ground_contact

spacecraft_bus
~~~~~~~~~~~~~~

The :class:`~conops.config.SpacecraftBus` defines the spacecraft bus subsystems.

**Attributes:**

* ``name`` (str): Bus identifier
* ``frame`` (:class:`~conops.config.SpacecraftFrame`): The body axes the science boresight and the Sun's side lie along; see `Spacecraft frame`_ below
* ``inertia_tensor_body_kg_m2`` (3x3 matrix | None): Spacecraft body-frame inertia tensor in kg m²
* ``power_draw`` (:class:`~conops.config.PowerDraw`): Power consumption characteristics
* ``attitude_control`` (:class:`~conops.config.AttitudeControlSystem`): ACS configuration
* ``communications`` (:class:`~conops.config.CommunicationsSystem`): Optional comms system
* ``heater`` (:class:`~conops.config.Heater`): Optional thermal heater
* ``data_generation`` (:class:`~conops.config.HousekeepingData`): Data the bus generates at all times, such as housekeeping, by ACS mode; see :doc:`data_management`
* ``star_trackers`` (:class:`~conops.config.StarTrackerConfiguration`): Optional star tracker configuration
* ``radiators`` (:class:`~conops.config.RadiatorConfiguration`): Optional body-mounted radiator configuration
* ``surfaces`` (:class:`~conops.config.SurfaceModel` | None): The spacecraft's surfaces as flat plates about its centre of mass, for the torques of sunlight and drag (see `Stored momentum`_ below); None builds a placeholder from the bus, panels and telescopes when those torques are tracked

.. _Spacecraft frame:

**Spacecraft frame**

Every vector in the configuration, panel normals, radiator normals, antenna and star
tracker boresights, surfaces, the inertia tensor and per-axis slew limits, is written
in the spacecraft body frame. COAST points the body's science boresight and rolls
about it; which body axis that boresight lies along, and which faces the Sun's side
at zero roll, are the mission's to choose. :class:`~conops.config.SpacecraftFrame`
declares them once on the bus:

* ``boresight`` (tuple[float, float, float]): Body axis the science boresight lies
  along, as a unit vector; where a telescope without a mounting of its own points.
  Default ``(1, 0, 0)``.
* ``sun_side`` (tuple[float, float, float]): Body axis facing the Sun's side at zero
  roll, where a side-mounted panel faces, as a unit vector perpendicular to the
  boresight. Default ``(0, 1, 0)``.

The default is the frame COAST has always computed in, boresight +X and the Sun's side
+Y, and a configuration that leaves it is unchanged. With another frame:

* a :class:`~conops.config.Telescope` given neither a ``mounting`` nor a ``boresight``
  takes the frame's mounting, so science RA/Dec and roll convert to the body attitude
  as for any mounted telescope (see `Telescope Instruments`_); one given either keeps it;
* a request naming a plain instrument without a mounting follows the bus's
  declared boresight and clocking. The recorded instrument name remains that of
  the configured instrument, including during moving-target tracking;
* unmounted ``safety_constraint`` and ACS ``slew_constraint`` cones follow the
  declared reference boresight. Explicit boresight-offset subtrees already describe
  body hardware and are preserved. Slew waypoints are chosen in the reference
  frame and transformed into physical body axes before execution and per-axis
  timing; merely relabelling exported quaternions cannot make a frame conversion;
* charging search and solar safe-mode guidance use the declared reference
  boresight and transform their complete attitude into body axes. Charging
  constraint checks use the commanded destination pose during ingress and
  the executed pose during the charging hold;
* :func:`~conops.config.create_solar_panel_vector` and
  :func:`~conops.config.create_star_tracker_vector` take ``frame=`` and return their
  vectors in the mission's frame, so a ``'boresight'`` panel faces the frame's
  boresight, a ``'sidemount'`` panel its Sun's side, and a star tracker's default
  points along the boresight;
* the frame is written to and read from YAML and JSON with the bus, and a telescope's
  mounting, once taken from it, is written with the telescope.

.. code-block:: python

   from conops.config import SpacecraftBus, SpacecraftFrame, Telescope, create_solar_panel_vector

   # Boresight along body +Z, panels facing body -Y
   frame = SpacecraftFrame(boresight=(0.0, 0.0, 1.0), sun_side=(0.0, -1.0, 0.0))
   bus = SpacecraftBus(frame=frame)
   panel_normal = create_solar_panel_vector("sidemount", cant_perp=15.0, frame=frame)
   telescope = Telescope(name="Primary")  # points along body +Z

**AttitudeControlSystem Configuration:**

The :class:`~conops.config.AttitudeControlSystem` defines slew performance and path algorithms:

* ``slew_acceleration`` (float): Maximum angular acceleration in deg/s²
* ``max_slew_rate`` (float): Maximum slew rate in deg/s
* ``slew_acceleration_body`` (tuple[float, float, float] | None): Optional body +X/+Y/+Z acceleration limits in deg/s²
* ``max_slew_rate_body`` (tuple[float, float, float] | None): Optional body +X/+Y/+Z slew-rate limits in deg/s
* ``slew_accuracy`` (float): Pointing accuracy after slew completion in degrees
* ``settle_time`` (float): Time to settle after slew completion in seconds
* ``max_roll_from_optimum_deg`` (float, optional): How far a roll a target asks for
  (``roll_deg`` or ``roll_offset_deg`` on the :class:`~conops.targets.Pointing`) may
  differ from the power-optimal roll, in degrees either way. An offset beyond it is
  rejected; a target with an absolute roll beyond it at some time is not observed
  then. None allows any roll the constraints allow.
* ``slew_before_visible`` (bool, default False): Whether a slew to a science target that is not visible yet may start before it becomes visible, timed to arrive as it does. If False, ACS waits until the target is visible before starting the slew, so the slew time after the target rises is lost. When True, a slew to a target that is not visible yet is not flown if it would arrive no earlier than the end of its plan entry.
* ``stored_momentum`` (:class:`~conops.config.momentum.StoredMomentumConfig`): Optional planning-level momentum tracking
* ``slew_algorithm`` (:class:`~conops.common.enums.SlewAlgorithm`): Algorithm for computing slew paths:

  - ``QUATERNION`` (default): Full 3-DOF SLERP coupling pointing and roll changes
  - ``CONSTRAINT_AVOIDING``: Routes around any configured constraints (Sun, Earth, Moon, etc.)

* ``slew_constraint`` (ConstraintConfig | None): Optional rust-ephem constraint for slew path planning. When set and ``slew_algorithm`` is ``CONSTRAINT_AVOIDING``, this constraint is used instead of the spacecraft's general pointing constraint. This allows different safety margins for slewing vs. science pointing.

When either body-axis tuple is present, COAST applies it as an ellipsoidal
coupled-axis envelope.  For a unit maneuver axis :math:`u` and axis limits
:math:`L=(L_x,L_y,L_z)`, the effective limit along the path is
:math:`1 / \sqrt{\sum_i (u_i/L_i)^2}`.  For example, equal X/Y limits of
0.2 deg/s produce a total rate of 0.2 deg/s about a 45-degree X/Y axis, or
approximately 0.141 deg/s on each component. Quaternion slews resolve the
maneuver axis in the initial spacecraft body frame. When a body-axis tuple is
configured, slew estimates require complete starting and target attitudes
(RA, Dec, and roll); kinematic calls without a maneuver axis raise an error.
Constraint-avoiding paths are evaluated as rest-to-rest segments using each
segment's own body-frame rotation axis. If both tuples are omitted, the scalar
fields retain their existing behavior, including legacy RA/Dec-only estimates.

Gravity-gradient momentum tracking is disabled by default. Enable it by supplying
a physical body-frame inertia tensor about the spacecraft center of mass and
setting ``gravity_gradient_enabled``. Its principal moments must be positive and
satisfy the triangle inequalities; a planar-body equality is allowed, including
relative rounding of approximately 1.5e-8 (the square root of float64 machine
epsilon). The named ``INERTIA_RELATIVE_TOLERANCE`` allows roughly eight significant
digits of input precision, not physical mass-properties uncertainty. Symmetry
uses the same tolerance relative to the largest tensor entry; accepted rounding
asymmetry is averaged before validation and storage.
COAST integrates the angular impulse in inertial coordinates, then reports the
stored-momentum vector in the current body frame. This prevents attitude changes
alone from appearing to generate momentum. The optional capacity enforcement below
adds maneuver momentum to this model; the other torque sources, the magnetorquers
and thruster dumps are described under `Stored momentum`_ and on :doc:`momentum`.

The tracker reloads the inertia, initial momentum, sampling limits, and enable
flag at the start of every run. Configuration changes between runs therefore
take effect without reconstructing the simulation.

This is a sampled torque integrator, not an attitude-trajectory interpolator.
To guard against missing torque between samples, enabled runs require both the
executed-attitude and ephemeris intervals to be no greater than the smaller of:

* ``stored_momentum.max_sample_interval_s`` (default 10 seconds, configurable downward);
* ``stored_momentum.max_attitude_step_deg`` (default 5 degrees, configurable
  downward) divided by the fastest configured body-axis slew rate (or scalar
  ``max_slew_rate`` when body-axis limits are absent).

For example, with the default angular limit, a fastest rate of 2 degrees/second
requires intervals of at most 2.5 seconds; lowering ``max_attitude_step_deg`` to
2 degrees requires intervals of at most 1 second. Both settings can tighten,
but not relax, the default sampling guards. Set ``DITL.step_size`` and generate
an ephemeris at an appropriate resolution; ``QueueDITL`` uses the ephemeris step
as its execution step. Coarse
runs fail before ACS execution or power updates; a fine execution step cannot
compensate for a coarse ephemeris. Disabled tracking leaves existing runs unchanged.

These are conservative sampling guards, not a guaranteed integration-error
tolerance. Verify convergence at finer cadence for final studies. The guard
does not change scheduling cadence automatically or call the ACS state machine
at synthetic intermediate times. Use fixed-plan replay when comparing numerical
cadences without replanning the science schedule.

.. code-block:: yaml

   spacecraft_bus:
     inertia_tensor_body_kg_m2:
       - [1000.0, 0.0, 0.0]
       - [0.0, 1200.0, 0.0]
       - [0.0, 0.0, 800.0]
     attitude_control:
       stored_momentum:
         gravity_gradient_enabled: true
         max_sample_interval_s: 10.0
         max_attitude_step_deg: 5.0
         initial_momentum_body_n_m_s: [0.0, 0.0, 0.0]

Momentum-constrained queue scheduling
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``ThrusterDumpConfig.attitude`` accepts the same
:class:`~conops.config.activity_attitude.ActivityAttitude` as scheduled holds.
The default is inherited. With a required fixed pose, dispatch and the planners
reserve the ingress turn as well as the full ``duration_seconds`` of firing at
that pose. The wheel reset occurs at firing end, once; an incomplete firing at
the physical simulation end does not reset the wheels. A configured dump waits
for an indivisible visit before turning and firing.

This illustrative pose is a test input; the firing rule remains a mission
input. Place ``thruster_dump`` under
``spacecraft_bus.attitude_control.stored_momentum``. Its angles use the physical GCRS body-attitude convention of plan entries,
including when the declared spacecraft frame has a +Z payload boresight.

.. code-block:: yaml

   thruster_dump:
     duration_seconds: 120.0
     residual_fraction: 0.0
     attitude:
       kind: fixed
       ra_deg: 105.0
       dec_deg: 10.0
       roll_deg: 25.0

Power-positive scheduled safe holds and fault-mode guidance also use this
attitude model; see :ref:`power-positive-fault-safe-mode`.

Set ``stored_momentum.enforce_capacity`` with a finite positive spherical actuator
momentum limit in ``stored_momentum.capacity_n_m_s``, or the momentum wheels in
``stored_momentum.wheels`` (see :doc:`momentum`), to enable admission and
execution checks. The default leaves existing scheduling unchanged. A physical
inertia tensor is required, even when gravity-gradient torque is disabled.
Enforcement integrates the same torque sources the run tracks, into the run's own
tracker, so it can be combined with thruster dumps: the dumps empty the wheels at
the planning level and enforcement forecasts on from what they hold.

The executor carries total angular momentum in inertial coordinates. At each
sample the required actuator momentum in body coordinates is
``R_eci_to_body @ H_total_eci - I_body @ omega_body``. The capacity bounds the norm
of this vector, not the sum of the disturbance and maneuver momentum norms.
The initial configured vector is actuator momentum; an initially moving body's
``I @ omega`` is included separately. Candidate forecasts copy the current state
and cannot consume or reset the live momentum budget.

``QueueDITL`` retains its ordinary queue ranking, then checks each selected
target's acquisition, settling, entire observation, and a finite return to the
departure attitude followed by an idle reserve. It tries the preferred roll and
a bounded alternative-roll grid, reducing speed only after a momentum violation.
It may shorten an exposure, but never below ``ss_min`` or into the configured
setup/cleanup/handoff budget. Before accepting a shortened exposure it searches
the other rolls for a longer hold; a full snapshot ends the search. Collection
ends at the exact requested exposure, while the physical hold (including the
cleanup/handoff budget) extends to the next scheduler tick and is checked in full.
Hard visibility, recovery and mission deadlines are never rounded upward.
Mounted-telescope candidates use their trial instrument roll for science checks
and their corresponding body attitude for hardware checks, without changing the
live target. Acceleration limits, settling time, hardware
keepouts and science availability constraints are retained. The return is a
fallback: another admitted target can follow directly without returning first.

.. code-block:: yaml

   # Within spacecraft_bus.attitude_control:
   stored_momentum:
     gravity_gradient_enabled: true
     capacity_n_m_s: 20.0
     enforce_capacity: true
     slew_rate_fractions: [1.0, 0.75, 0.5, 0.25, 0.125]
     roll_step_deg: 30

With capacity enforcement, integration samples the immutable executed trajectory
internally, including acceleration corners. A complete short slew cannot hide
between scheduler ticks. Hermite tracking segments also use polynomial interval
bounds on actuator momentum, so an interior tracking-rate peak cannot hide
between integration samples. These bounds retain the full inertia tensor and
the vector combination of inertial and maneuver momentum. For enabled external
torque, the interval model integrates the linearly interpolated endpoint torques,
consistent with the sampled trapezoidal integrator; orbit/torque convergence
checks are still required. A tracking interval that cannot be certified is
rejected even if its endpoint samples fit, with a distinct diagnostic rather
than a claim that the sampled peak exceeded the limit.
Gravity-gradient enforcement requires orbit samples no
farther apart than ``max_sample_interval_s``; internal attitude sampling also
obeys ``max_attitude_step_deg``. It does not require housekeeping at the internal
motion cadence. ``QueueDITL`` still takes its scheduling cadence from the supplied
ephemeris's ``step_size``. This change does not add a separate scheduler-cadence
configuration.

All installed maneuvers and executed intervals share the same guard, including
contacts, charging, safe mode, braking, idle and the final simulation interval.
A capacity violation or absence of a validated idle continuation raises
``MomentumLimitError``; it must not be treated as a successful science plan.
Non-science guidance is guarded but is not automatically optimized for momentum.
During idle, waiting another tick requires a validated escape from the predicted
next-tick state, or a current hold that remains safe to run-end. This uses the
actual momentum-limited recovery trajectory, not a nominal full-speed time reserve.
Reduced science-slew caps are saved as ``PlanEntry.slew_rate_fraction`` and used
when dispatching that entry. This does not add a complete activity replay format
for all idle recovery maneuvers; retain the executed attitude history for auditing.

This is a sampled rigid-body feasibility model, not a continuous-time certificate
or a full actuator simulation. It does not include CMG steering singularities,
individual actuator limits, moving-array inertia, or disturbances other than the
configured torque sources. Check convergence
and allow appropriate engineering margin. The bounded roll/speed search and
return-to-departure fallback are conservative: rejecting a candidate does not
prove it physically impossible, and the resulting yield is not maximum capacity.

.. code-block:: python

   from conops.config import SpacecraftBus, PowerDraw, AttitudeControlSystem, Heater
   from conops.common.enums import SlewAlgorithm
   import rust_ephem

   spacecraft_bus = SpacecraftBus(
       name="Observatory Bus",
       power_draw=PowerDraw(
           nominal_power=50.0,      # Watts - normal operations
           peak_power=300.0,        # Watts - maximum draw
           power_mode={0: 70.0, 1: 100.0},  # Mode-specific power
           eclipse_power=75.0,      # Power draw during eclipse
       ),
       attitude_control=AttitudeControlSystem(
           slew_acceleration=0.01,  # deg/s² - angular acceleration
           max_slew_rate=0.3,       # deg/s - maximum slew rate
           # Optional ellipsoidal (+X, +Y, +Z) body-axis envelopes:
           slew_acceleration_body=(0.02, 0.02, 0.2),  # deg/s²
           max_slew_rate_body=(0.2, 0.2, 2.0),        # deg/s
           slew_accuracy=0.01,      # deg - pointing accuracy
           settle_time=10.0,        # seconds - time to settle after slew
           slew_algorithm=SlewAlgorithm.CONSTRAINT_AVOIDING,  # Avoid all constraints
           slew_constraint=(  # Optional: separate constraint for slewing
               rust_ephem.SunConstraint(min_angle=30.0)  # Relaxed Sun angle during slews
               | rust_ephem.EarthLimbConstraint(min_angle=20.0)  # Relaxed Earth limb during slews
           ),
       ),
       heater=Heater(
           name="Bus Heaters",
           power_draw=PowerDraw(
               nominal_power=25.0,
               eclipse_power=75.0,  # Higher power in eclipse
           ),
       ),
   )

.. _Stored momentum:

Stored-momentum tracking is disabled by default; :doc:`momentum` describes the
model, the dumps and the planners' use of it in full. In short: supplying a
physical body-frame inertia tensor and enabling one or more torque sources tracks
the momentum the wheels store, in inertial coordinates, reported in the body frame
at every sample with each source's torque by name. The sources are the gravity
gradient (``gravity_gradient_enabled``), sunlight and the atmosphere on the
spacecraft's surfaces (``solar_radiation_pressure_enabled``,
``aerodynamic_drag_enabled``, with ``spacecraft_bus.surfaces`` or a placeholder built
from the bus, panels and telescopes, and the atmosphere ``atmosphere`` selects: the
built-in table or NRLMSIS through the optional ``pymsis``), the spacecraft's residual
dipole (``residual_dipole_body_a_m2``) and the magnetorquers' unloading
(``magnetorquer_max_dipole_a_m2``, ``magnetorquer_time_constant_s``), the last two in
the ``geomagnetic_field`` selected: the built-in tilted dipole or the IGRF through the
optional ``ppigrf``. ``capacity_n_m_s``, ``planning_level`` and ``thruster_dump`` give
the wheels a capacity and the spacecraft thruster dumps, which dispatch calls for
and the planners reserve where the stored momentum reaches the planning level, held
in the ``DESAT`` ACS mode; the capacity itself is a red line fault management
records. ``slew_momentum_enabled`` counts the momentum the body carries while it
slews against the capacity, which is then the wheels' whole capacity: a slew that
does not fit the room the stored momentum leaves is flown slower, at the first of
``slew_rate_fractions`` that fits, by dispatch and by the planners alike. A held
attitude is sampled at the ephemeris resolution and a slew every
``max_attitude_step_deg`` of motion, so tracking works at whatever resolution the
ephemeris has.

solar_panel
~~~~~~~~~~~

The :class:`~conops.config.SolarPanelSet` defines the solar array configuration.

**SolarPanelSet Attributes:**

* ``name`` (str): Array identifier
* ``panels`` (list[SolarPanel]): List of individual panel configurations
* ``conversion_efficiency`` (float): Default array-level efficiency (0-1)

**SolarPanel Attributes:**

* ``name`` (str): Panel identifier
* ``gimbled`` (bool): Whether the panel uses the legacy ideal Sun-tracking
  model, with no travel or rate limits
* ``normal`` (tuple[float, float, float]): Panel normal vector in spacecraft body frame

  - +x is the spacecraft pointing direction (boresight)
  - +y is the spacecraft "up" direction
  - +z completes the right-handed coordinate system
  - Should be a unit vector for proper illumination calculations

* ``max_power`` (float): Maximum power output at full illumination (Watts)
* ``conversion_efficiency`` (float | None): Per-panel efficiency override
* ``single_axis_drive`` (SingleAxisSolarArrayDrive | None): Optional finite,
  rate-limited rotation about one spacecraft-body axis
* ``drive_control`` (SolarArrayDriveControl): Mode-aware operational policy for
  a finite drive; the default holds the initial/current angle in every mode

.. code-block:: python

   from conops.config import SolarPanelSet, SolarPanel

   solar_panel = SolarPanelSet(
       name="Main Solar Array",
       panels=[
           SolarPanel(
               name="Panel +Y",
               gimbled=False,
               normal=(0.0, 1.0, 0.0),  # Side-mounted
               max_power=400.0,
               conversion_efficiency=0.94,
           ),
           SolarPanel(
               name="Panel -Y",
               gimbled=False,
               normal=(0.0, -1.0, 0.0),  # Opposite side
               max_power=400.0,
               conversion_efficiency=0.94,
           ),
       ],
       conversion_efficiency=0.95,
   )

Finite Single-Axis Array Drives
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Use :class:`~conops.config.SingleAxisSolarArrayDrive` when a panel rotates about
one physical axis. The panel's configured ``normal`` is its zero-angle reference
normal. Positive drive angles follow the right-hand rule about
``rotation_axis``. The drive begins each simulation at ``initial_angle_deg`` and
holds there unless an explicit :class:`~conops.config.SolarArrayDriveControl`
lists the current ACS mode for Sun tracking. In a listed mode, it moves toward
the best available Sun-facing angle without exceeding its travel or rate limits.
Tracking in eclipse is disabled unless ``track_in_eclipse=True`` is explicitly
configured.

The drive kinematics and control policy are separate so hardware capability does
not silently impose an operations concept.

.. code-block:: python

   from conops.config import (
       SingleAxisSolarArrayDrive,
       SolarArrayDriveControl,
       SolarPanel,
       SolarPanelSet,
   )
   from conops import ACSMode

   solar_panel = SolarPanelSet(
       panels=[
           SolarPanel(
               name="Articulated wing",
               normal=(1.0, 0.0, 0.0),
               max_power=3000.0,
               single_axis_drive=SingleAxisSolarArrayDrive(
                   rotation_axis=(0.0, 0.0, 1.0),
                   min_angle_deg=-165.0,
                   max_angle_deg=165.0,
                   max_rate_deg_per_s=0.25,
                   initial_angle_deg=0.0,
               ),
               drive_control=SolarArrayDriveControl(
                   sun_tracking_modes=[
                       ACSMode.SCIENCE,
                       ACSMode.CHARGING,
                       ACSMode.SAFE,
                   ],
                   track_in_eclipse=False,
               ),
           )
       ],
       conversion_efficiency=0.95,
   )

Drive configuration is immutable. Each simulation owns a separate
:class:`~conops.config.SolarArrayDriveState` containing the executed angles,
last update time, and state revision. Candidate pointing and roll calculations
score one state snapshot without modifying it or granting motion under an
attitude that has not executed. After attitude selection, each DITL sample
advances the array exactly once under the executed attitude and reports endpoint
power.

``solar_array_drive_angles`` housekeeping telemetry records each resulting
angle with its configured panel index and name. The
``solar_array_drive_angles_deg`` property remains as an order-based compatibility
view.

Housekeeping roll offsets use a read-only roll search after the executed power
sample, so they reflect the resulting physical drive angle without advancing its
state again. Existing fixed-panel radiator shadowing is preserved. Combining
``PanelGeometry`` with ``single_axis_drive`` is rejected until articulated shadow
transforms are supported, rather than treating the zero-angle rectangle as the
executed geometry. ``SequentialScheduler`` also rejects a finite drive with active
tracking modes because it cannot propagate runtime drive state; use the queue
simulation for dynamic finite drives.

Solar Panel Vector Helper Function
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Defining panel normal vectors manually can be error-prone. The
:func:`~conops.config.solar_panel.create_solar_panel_vector` helper function
simplifies this by generating unit normal vectors based on mount type and cant angles.

**Supported Mount Types:**

* ``'sidemount'``: Panel faces +Y (spacecraft "up")
* ``'aftmount'``: Panel faces -X (spacecraft "back")
* ``'boresight'``: Panel faces +X (spacecraft forward/pointing direction)

**Cant Angles:**

* ``cant_z``: Rotation around Z-axis (yaw) in degrees
* ``cant_perp``: Rotation around perpendicular axis (pitch) in degrees

  - For 'sidemount': rotates around X-axis
  - For 'aftmount': rotates around Y-axis
  - For 'boresight': rotates around Y-axis

**Examples:**

.. code-block:: python

   from conops.config import SolarPanelSet, SolarPanel
   from conops.config.solar_panel import create_solar_panel_vector

   # Simple side-mounted panel (no cant)
   normal = create_solar_panel_vector('sidemount')
   # Result: (0.0, 1.0, 0.0)

   # Side-mounted panel with 30° yaw
   normal = create_solar_panel_vector('sidemount', cant_z=30.0)

   # Aft-mounted panel with 45° pitch backward slant
   normal = create_solar_panel_vector('aftmount', cant_perp=-45.0)

   # Boresight panel tilted backward 45° (forward-facing with backward slant)
   normal = create_solar_panel_vector('boresight', cant_perp=-45.0)

   # Complex orientation: boresight with 30° yaw left and 45° backward pitch
   normal = create_solar_panel_vector('boresight', cant_z=30.0, cant_perp=-45.0)

   # Use in panel definition
   solar_panel = SolarPanelSet(
       name="Main Solar Array",
       panels=[
           SolarPanel(
               name="Panel +Y",
               gimbled=False,
               normal=create_solar_panel_vector('sidemount', cant_z=10.0),
               max_power=400.0,
               conversion_efficiency=0.94,
           ),
           SolarPanel(
               name="Panel Boresight Aft",
               gimbled=False,
               normal=create_solar_panel_vector('boresight', cant_perp=-30.0),
               max_power=200.0,
               conversion_efficiency=0.94,
           ),
       ],
       conversion_efficiency=0.95,
   )

star_tracker
~~~~~~~~~~~~

The :class:`~conops.config.StarTrackerConfiguration` configures the star tracker system.
Star trackers provide attitude determination by identifying star fields and are subject
to avoidance constraints (e.g., never look within N° of the Sun).

**StarTrackerConfiguration Attributes:**

* ``star_trackers`` (list[StarTracker]): Individual star tracker configurations
* ``min_functional_trackers`` (int): Minimum trackers not in soft violation for pointing to be valid (science-quality check).
  Hard constraints are always enforced regardless of this value.
* ``modes_require_lock`` (list[ACSMode] | None): ACS modes in which star tracker **soft** constraints are enforced as a
  science-quality check. ``None`` (default) enforces soft constraints in all modes. An empty list disables soft constraint
  checks entirely. For example, ``[ACSMode.SCIENCE]`` only applies soft constraints during science observations.

  .. note::

     **Hard** constraints are absolute health-and-safety keep-outs (e.g. sensor blinding) and are *always* enforced in
     every mode, regardless of ``modes_require_lock``. ``modes_require_lock`` only gates the science-quality **soft**
     constraint checks.

**StarTracker Attributes:**

* ``name`` (str): Tracker identifier
* ``orientation`` (:class:`~conops.config.StarTrackerOrientation`): Boresight direction in spacecraft body frame
* ``hard_constraint`` (optional): Constraint defining regions where the tracker *cannot* operate (e.g. Sun avoidance).
  Always enforced. Violations are recorded in the ``star_tracker_hard_violations`` telemetry field.
* ``soft_constraint`` (optional): Constraint defining regions of degraded performance (science-quality check).
  Enforced only in modes listed in ``StarTrackerConfiguration.modes_require_lock``. Violations are recorded in
  ``star_tracker_soft_violations``.

**StarTrackerOrientation Attributes:**

* ``boresight`` (tuple[float, float, float]): Boresight direction as a unit vector in spacecraft body frame

  - +x is the spacecraft pointing direction (forward/boresight)
  - +y is the spacecraft "up" direction
  - +z completes the right-handed coordinate system

Star Tracker Vector Helper Function
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The :func:`~conops.config.star_tracker.create_star_tracker_vector` helper converts
roll, pitch, and yaw Euler angles to a boresight vector, mirroring the solar panel
helper:

.. code-block:: python

   from conops.config.star_tracker import create_star_tracker_vector

   # Star tracker pointing along spacecraft boresight (+X)
   boresight = create_star_tracker_vector(roll_deg=0, pitch_deg=0, yaw_deg=0)
   # Result: (1.0, 0.0, 0.0)

   # Star tracker rotated 90° in pitch to point "up" (+Z)
   boresight = create_star_tracker_vector(roll_deg=0, pitch_deg=90, yaw_deg=0)

   # Star tracker angled 45° to the side
   boresight = create_star_tracker_vector(roll_deg=0, pitch_deg=0, yaw_deg=45)

Euler angles use the ZYX convention: yaw about Z, then pitch about Y, then roll about X.

**Example:**

.. code-block:: python

   from conops.config import (
       SpacecraftBus,
       StarTracker,
       StarTrackerConfiguration,
       StarTrackerOrientation,
   )
   from conops.config.star_tracker import create_star_tracker_vector
   from conops.common import ACSMode
   from rust_ephem import SunConstraint, EarthLimbConstraint

   # Build two star trackers at different orientations
   st1 = StarTracker(
       name="ST1",
       orientation=StarTrackerOrientation(
           boresight=create_star_tracker_vector(pitch_deg=45),  # 45° off boresight
       ),
       hard_constraint=SunConstraint(min_angle=30.0),   # Always enforced: never look within 30° of Sun
       soft_constraint=SunConstraint(min_angle=45.0),   # Science-quality: degraded within 45° of Sun
   )

   st2 = StarTracker(
       name="ST2",
       orientation=StarTrackerOrientation(
           boresight=create_star_tracker_vector(pitch_deg=-45),  # Opposite side
       ),
       hard_constraint=SunConstraint(min_angle=30.0),
   )

   star_trackers = StarTrackerConfiguration(
       star_trackers=[st1, st2],
       min_functional_trackers=1,      # At least one must satisfy soft constraint
       modes_require_lock=[ACSMode.SCIENCE],  # Enforce soft constraints in science mode only
   )

   # Attach to spacecraft bus
   spacecraft_bus = SpacecraftBus(
       name="Observatory Bus",
       star_trackers=star_trackers,
       # ... other bus fields ...
   )

The ACS monitors star tracker constraints at each timestep and records:

* ``star_tracker_hard_violations``: Number of trackers inside a HARD_KEEPOUT zone (always monitored)
* ``star_tracker_soft_violations``: Whether any tracker is in its soft constraint zone
* ``star_tracker_functional_count``: Number of trackers **not** in a soft constraint zone (``num_trackers - soft_violation_count``)
* ``telescope_hard_violations``: 0 or 1 — whether the telescope hard constraint is currently violated

Hard violations are health-and-safety events and always cause a pointing-invalid result. Soft violations
only affect pointing validity in modes listed in ``StarTrackerConfiguration.modes_require_lock``.

Note: ``star_tracker_functional_count`` reflects **soft** violations only — it does not decrease when a
tracker enters a hard keepout zone. Hard violations are tracked exclusively via
``star_tracker_hard_violations``.

When star trackers are configured, ``MissionConfig.init_fault_management_defaults()`` automatically adds:

* A ``star_tracker_functional_count`` threshold (``direction="below"``, yellow and red at ``num_trackers - 1``)
  that fires when any tracker enters a **soft** constraint zone.
* A ``star_tracker_hard_violations`` threshold (``direction="above"``, yellow and red at ``0.5``,
  ``triggers_safe_mode=False``) that fires immediately RED when any tracker enters a **hard** keepout zone.
* A ``telescope_hard_violations`` threshold (same parameters) when a telescope hard constraint is configured.

``radiator_hard_violations`` receives the same default FM coverage when radiators are configured — see the
radiators section below.

radiators
~~~~~~~~~

The :class:`~conops.config.RadiatorConfiguration` models body-mounted radiators used
for thermal rejection.

Radiators in COASTSim have:

* Hard keep-out constraints (optional) for invalid orientations.
* Continuous Sun/Earth exposure metrics.
* A first-order net heat-flow estimate used for optimization and analysis.

Unlike star trackers, radiators do **not** use soft constraints or functional-count
logic. A radiator always exists physically; geometry changes its net thermal behavior.

The ACS records ``radiator_hard_violations`` (count of radiators inside a hard keepout zone) each
timestep. ``init_fault_management_defaults()`` automatically adds a monitor-only FM threshold for
this field when radiators are configured.

**RadiatorConfiguration Attributes:**

* ``radiators`` (list[Radiator]): Individual radiator panels

**Radiator Attributes:**

* ``name`` (str): Radiator identifier
* ``width_m`` (float): Radiator width in meters
* ``height_m`` (float): Radiator height in meters
* ``orientation`` (:class:`~conops.config.RadiatorOrientation`): Outward radiator normal in spacecraft body frame
* ``subsystem`` (str): Subsystem served by radiator (for example ``"payload"`` or ``"spacecraft_bus"``)
* ``efficiency`` (float): Thermal efficiency factor [0, 1]
* ``emissivity`` (float): Surface emissivity [0, 1]
* ``absorptivity`` (float): Effective absorptivity [0, 1]
* ``radiator_temperature_k`` (float): Representative radiator temperature in Kelvin
* ``sink_temperature_k`` (float): Thermal sink/background temperature in Kelvin
* ``solar_constant_w_per_m2`` (float): Solar constant term (W/m²), default 1361
* ``earth_ir_flux_w_per_m2`` (float): Earth IR loading term (W/m²), default 237
* ``dissipation_coefficient_w_per_m2`` (float): Emitted flux cap for model calibration/backward compatibility
* ``sun_loading_factor`` (float): Weighting factor applied to Sun exposure term
* ``earth_loading_factor`` (float): Weighting factor applied to Earth exposure term
* ``earth_flux_model`` (str): ``"uniform"`` (default) or ``"view_factor"``; see `Earth Flux Model`_
* ``earth_albedo`` (float): Fraction [0, 1] of sunlight that the Earth reflects. Requires ``earth_flux_model="view_factor"``. Default 0
* ``thermal_mass_j_per_k`` (float, optional): Heat capacity of the radiator and the hardware it cools (J/K). When set, the radiator temperature is integrated over the run; see `Radiator Thermal Mass`_. Default ``None``
* ``heat_load_w`` (float): Constant internal heat conducted to the radiator (W). Requires ``thermal_mass_j_per_k``. Default 0
* ``subsystem_power_fraction`` (float): Fraction [0, 1] of the electrical power of ``subsystem`` that reaches the radiator as heat. Requires ``thermal_mass_j_per_k`` and a ``subsystem`` of ``"spacecraft_bus"``, ``"payload"`` or the name of one instrument. Default 0
* ``hard_constraint`` (optional): Keep-out constraint for invalid radiator pointing

**RadiatorOrientation Attributes:**

* ``normal`` (tuple[float, float, float]): Unit vector in spacecraft body frame

  - +x is spacecraft forward/boresight
  - +y is spacecraft "up"
  - +z completes right-handed frame

**Example:**

.. code-block:: python

   import rust_ephem
   from conops.config import (
       MissionConfig,
       Radiator,
       RadiatorConfiguration,
       RadiatorOrientation,
   )

   config = MissionConfig()

   bus_radiator = Radiator(
       name="BusRad+Y",
       width_m=1.2,
       height_m=0.8,
       orientation=RadiatorOrientation(normal=(0.0, 1.0, 0.0)),
       subsystem="spacecraft_bus",
       efficiency=0.9,
       emissivity=0.85,
       absorptivity=0.2,
       radiator_temperature_k=300.0,
       sink_temperature_k=3.0,
       solar_constant_w_per_m2=1361.0,
       earth_ir_flux_w_per_m2=237.0,
       dissipation_coefficient_w_per_m2=220.0,
       sun_loading_factor=0.7,
       earth_loading_factor=0.3,
       hard_constraint=rust_ephem.SunConstraint(min_angle=20.0),
   )

   payload_radiator = Radiator(
       name="PayloadRad-X",
       width_m=0.6,
       height_m=0.6,
       orientation=RadiatorOrientation(normal=(-1.0, 0.0, 0.0)),
       subsystem="payload",
   )

   config.spacecraft_bus.radiators = RadiatorConfiguration(
       radiators=[bus_radiator, payload_radiator]
   )

Scheduler Optimization Weights
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Queue scheduling can combine target merit with configurable optimization weights.
All weights default to ``0.0``. When every weight is zero, the queue keeps the
legacy fast path: targets are sorted by merit and the first visible target is
selected without the extra scoring pass.

When any weight is non-zero, visible candidates are scored as:

.. code-block:: text

   score =
       target.merit
       - slew_distance_weight * slew_distance_degrees
       - slew_time_weight * slew_minutes
       + collection_time_weight * collection_minutes
       - data_volume_weight * snapshot_gigabits
       - radiator_sun_exposure_weight * sun_exposure
       - radiator_earth_exposure_weight * earth_exposure

The available weights are:

* ``config.targets.slew_distance_weight`` - Merit penalty per degree of slew.
  This favors nearby pointings when candidates have similar target merit.
* ``config.targets.slew_time_weight`` - Merit penalty per minute of estimated
  slew time. ``QueueDITL`` candidate scoring uses a lightweight quaternion
  attitude-distance estimate and the configured ACS slew-time curve, without
  materializing the full slew path for every candidate. Once a target is
  selected, ``QueueDITL`` computes the full attitude-aware
  :class:`~conops.simulation.Slew` before enqueueing the command.
* ``config.targets.collection_time_weight`` - Merit reward per minute of useful
  science collection. Collection time is capped by the target visibility window,
  remaining target exposure, and ``ss_max``. In ``QueueDITL`` it is also capped
  by the next science deadline, such as the next ground-station pass handoff or
  the simulation end. If that downstream deadline leaves less than ``ss_min`` of
  collection time, the candidate is skipped.
* ``config.targets.data_volume_weight`` - Merit penalty per gigabit of science
  data a snapshot would put on the recorder, for the collection it would get at the
  target's own rates. A price on data, so that high-data science gives way to
  low-data science as the recorder fills. Independently of any weight,
  ``QueueDITL`` lets a candidate collect no more than the recorder can take before
  its next contact under its planning limit, and passes over one that cannot
  collect its minimum snapshot (see :doc:`planning`).
* ``config.targets.radiator_sun_exposure_weight`` - Merit penalty per unit of
  radiator Sun exposure.
* ``config.targets.radiator_earth_exposure_weight`` - Merit penalty per unit of
  radiator Earth exposure.

The radiator exposure values are area-weighted fractions in ``[0, 1]`` when
radiators are configured. Higher values steer scheduling away from pointings
that increase thermal loading on radiators.

All weights operate in merit units, so tune them relative to the target merit
scale. For example, if normal target merits are around ``100``, then
``collection_time_weight = 1.0`` gives a ten-minute candidate a ``10`` point
reward, while ``slew_time_weight = 1.0`` gives a ten-minute slew a ``10`` point
penalty.

Dynamic Merit: Urgency, Cadence and Program Balance
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Beyond the cost weights above, a target's merit can change with time and with
what has already been observed. :class:`~conops.targets.merit.MeritModel`
evaluates these terms at every selection:

.. code-block:: text

   value = target.merit + urgency + cadence + completion_deficit
   score = value - slew and radiator costs + collection reward   (as above)

Candidates are ranked by score. There are no absolute priority classes: all
work is compared on this one figure of merit, so the dynamic terms can always
change the order. Work that must happen should be given a deadline or a
cadence, whose urgency and cadence terms raise its merit as it falls due, or a
base merit high enough for its importance.

* ``config.targets.urgency_weight`` - Merit added at full urgency. Urgency
  applies only to targets with a ``deadline`` (``queue.add(..., deadline=...)``
  or ``submit_too(..., deadline=...)``), the latest time science collection may
  begin. It is ``1`` once the closing time is within
  ``config.targets.urgency_timescale_seconds`` (default one hour) and
  ``timescale / time_to_close`` before that. The closing time is the deadline,
  or the end of the current visibility window when no later window opens
  before the deadline. A target cannot be selected once its deadline has passed.
  A target with an ``earliest_start`` (``queue.add(..., earliest_start=...)``),
  the earliest time science collection may begin, cannot be selected before it;
  dispatch ends a lower-merit snapshot when such a target's window opens, so the
  target can be selected then (see :doc:`planning`). A target with
  ``visit_windows`` is selected only while one of its windows is open and not
  yet visited, each window opening the same way.
* ``config.targets.cadence_weight`` - Merit added once a target's category
  ``cadence_seconds`` has elapsed since it last collected science, rising
  linearly from ``0`` just after a visit. A target never yet observed gets the
  full weight. With the weight set, dispatch does not select a target again
  until a cadence after its last visit, as the planners space visits.
* ``config.targets.completion_deficit_weight`` - Merit per unit of program
  deficit: the category's ``time_share`` minus the program's delivered share of
  the science collected so far in the run, bounded to ``[-1, 1]``. Programs
  behind their allocation rise; programs ahead fall.

Each dynamic term is its weight times a factor bounded to ``[0, 1]`` (``[-1, 1]``
for the deficit), so no term can exceed its weight. With every weight at
``0.0`` (the defaults), selection is by base merit and the cost terms.

The schedulers apply the same terms. :class:`~conops.schedulers.PriorityScheduler`,
:class:`~conops.schedulers.LocalSearchScheduler`, and
:class:`~conops.ditl.RollingHorizonDITL` through them, evaluate the cadence and
completion deficit against the plan as it is built as well as the science already
collected (see :doc:`planning`).

When a target is selected, ``QueueDITL`` logs a ``QUEUE`` event with the full
term breakdown (``Selected <obsid>: base=... urgency=... score=...``),
and the target's ``merit`` is frozen at its value. That frozen value is
exported on the plan entry and is what a Target of Opportunity must beat to
interrupt the observation (see :doc:`target_of_opportunity`).

Radiator Net Heat Model
^^^^^^^^^^^^^^^^^^^^^^^

COASTSim uses a first-order net-radiative model for each radiator:

.. math::

    Q_{net} = A\,\eta\,[\min(\epsilon\sigma(T_r^4 - T_s^4), C_d) - \alpha(S_0 f_{sun}E_{sun} + F_{earth} f_{earth}E_{earth})]

Where:

* :math:`S_0` is ``solar_constant_w_per_m2``
* :math:`F_{earth}` is ``earth_ir_flux_w_per_m2``
* :math:`E_{sun}, E_{earth}` are geometric exposure factors in [0, 1]
* :math:`f_{sun}, f_{earth}` are loading weights
* :math:`\alpha` is ``absorptivity`` and :math:`\epsilon` is ``emissivity``
* :math:`C_d` is ``dissipation_coefficient_w_per_m2`` (emission cap)
* :math:`\sigma` is the Stefan-Boltzmann constant
* :math:`A` is radiator area and :math:`\eta` is ``efficiency``

Positive :math:`Q_{net}` means net heat rejection (dumping heat).
Negative :math:`Q_{net}` means net absorbed external radiative load.

Earth Flux Model
^^^^^^^^^^^^^^^^

``earth_flux_model`` selects how the Earth loads a radiator.

With ``"uniform"``, the default, the Earth term is the one in the equation
above: ``earth_ir_flux_w_per_m2`` times the cosine exposure, at any distance
from the Earth, absorbed with ``absorptivity``.

With ``"view_factor"`` three things change:

* **Distance.** The Earth term is multiplied by :math:`(R_E / r)^2`, where
  :math:`R_E` is the Earth's mean radius and :math:`r` the distance from the
  Earth's centre at that step. This is the view factor from a small plate to a
  distant sphere. On an eccentric orbit the Earth load therefore falls between
  perigee and apogee.
* **Infrared absorption.** The Earth's infrared flux is absorbed with
  ``emissivity``, because a surface absorbs thermal infrared as well as it
  emits it. ``absorptivity`` is the solar value and applies to sunlight only.
* **Albedo.** With ``earth_albedo`` above zero, the radiator also absorbs
  sunlight reflected by the Earth.

.. math::

    Q_{earth} = A\,\eta\,f_{earth}\,E_{earth}\left(\frac{R_E}{r}\right)^2 \left[\epsilon F_{earth} + \alpha\,a\,S_0 \max(0, \cos\theta)\right]

Here :math:`a` is ``earth_albedo`` and :math:`\theta` is the angle at the
Earth's centre between the spacecraft and the Sun, so the albedo term is
largest above the subsolar point and zero over the night side.

``earth_loading_factor`` still multiplies the Earth terms, and its default is
0.3. Set it to 1.0 to use ``earth_ir_flux_w_per_m2`` and ``earth_albedo``
unscaled.

The model is approximate close to the Earth: it treats the Earth as small
compared with the distance, so it does not account for the part of the Earth's
disc that a tilted radiator cannot see.

The telemetry field ``radiator_earth_exposure`` and the scheduler's radiator
exposure weights use the cosine exposure with either model.

``RadiatorConfiguration.exposure_metrics()`` reports both for each radiator:
``earth_exposure`` is the cosine exposure, and ``earth_ir_exposure`` and
``albedo_exposure`` are the exposures that the heat model uses.

Radiator Thermal Mass
^^^^^^^^^^^^^^^^^^^^^

By default a radiator stays at ``radiator_temperature_k`` for the whole run, so
the model above describes heat flow only. Setting ``thermal_mass_j_per_k`` makes
the radiator a single thermal node with that heat capacity. Its temperature
:math:`T_r` then changes during the run according to the energy balance:

.. math::

    C\,\frac{dT_r}{dt} = Q_{int} + A\,\eta\,\alpha(S_0 f_{sun}E_{sun} + F_{earth} f_{earth}E_{earth}) - A\,\eta\,\epsilon\sigma(T_r^4 - T_s^4)

Where:

* :math:`C` is ``thermal_mass_j_per_k``
* :math:`Q_{int}` is the internal heat: ``heat_load_w`` plus
  ``subsystem_power_fraction`` times the electrical power that the radiator's
  ``subsystem`` draws at that step. The bus power includes its heater, and the
  payload power includes the instrument heaters
* the other symbols are those of `Radiator Net Heat Model`_. With
  ``earth_flux_model="view_factor"`` the Earth term is the one in
  `Earth Flux Model`_

The thermal mass is the product of mass and specific heat of everything that
follows the radiator temperature. For example, 20 kg of aluminium at
900 J/(kg K) is 18,000 J/K.

What changes for a radiator that has a thermal mass:

* ``radiator_temperature_k`` is the temperature at the start of the run.
* The emission cap ``dissipation_coefficient_w_per_m2`` is not applied. The cap
  holds the emitted flux constant above a certain temperature, and a node with
  a constant emitted flux has no equilibrium temperature.
* The temperature is recorded at every step in the telemetry field
  ``radiator_temperatures_k``, a mapping from radiator name to Kelvin. Radiator
  names must therefore be unique when any radiator has a thermal mass.
* ``radiator_heat_dissipation_w`` is computed at the current temperature.

The inputs of each simulation step (exposures and subsystem power) are held
constant until the next step. The integration is stable for any step length:
within a step the temperature approaches the equilibrium temperature of those
inputs and does not pass it.

``subsystem`` may be ``"spacecraft_bus"``, ``"payload"`` or the name of one
instrument, in which case only that instrument's power in its current mode
counts. A name that matches none of these raises an error when the run starts.

The temperatures belong to the run, not to the configuration, so two
simulations that share one ``MissionConfig`` do not affect each other.

The temperature is reported only. It does not affect scheduling, heater power
or fault management.

.. code-block:: python

   from conops.config import Radiator, RadiatorConfiguration, RadiatorOrientation

   config.spacecraft_bus.radiators = RadiatorConfiguration(
       radiators=[
           Radiator(
               name="BusRad-Y",
               width_m=1.2,
               height_m=0.8,
               orientation=RadiatorOrientation(normal=(0.0, -1.0, 0.0)),
               subsystem="spacecraft_bus",
               radiator_temperature_k=285.0,  # at the start of the run
               thermal_mass_j_per_k=18_000.0,
               subsystem_power_fraction=0.6,  # 60% of bus power leaves here
           )
       ]
   )

   # After the run
   temperatures = [
       sample["BusRad-Y"] for sample in ditl.telemetry.housekeeping.radiator_temperatures_k
   ]

Thermal Nodes and Couplings
^^^^^^^^^^^^^^^^^^^^^^^^^^^

A radiator with a thermal mass is a thermal node on the outside of the
spacecraft. ``spacecraft_bus.thermal`` (:class:`~conops.config.ThermalNetwork`)
adds nodes inside it and the conductive paths that join nodes.

**ThermalNetwork Attributes:**

* ``nodes`` (list[:class:`~conops.config.ThermalNode`]): Interior nodes
* ``couplings`` (list[:class:`~conops.config.ThermalCoupling`]): Conductive paths
* ``start_at_equilibrium`` (bool): Start the run at steady temperatures; see below. Default ``False``

**ThermalNode Attributes:**

An interior node has a heat capacity and one temperature. It does not absorb
Sun or Earth flux and does not radiate to space; it gains and loses heat only
through its own heat sources and its couplings. Examples are a mirror, a
metering structure or an instrument.

* ``name`` (str): Unique among nodes and radiators that have a thermal mass
* ``thermal_mass_j_per_k`` (float): Heat capacity (J/K)
* ``temperature_k`` (float): Temperature at the start of the run (K). Default 293
* ``heat_load_w`` (float): Constant heat generated in the node (W). Default 0
* ``subsystem`` (str, optional): ``"spacecraft_bus"``, ``"payload"`` or the name of one instrument
* ``subsystem_power_fraction`` (float): Fraction [0, 1] of that subsystem's electrical power that becomes heat in the node. Default 0

**ThermalCoupling Attributes:**

* ``between`` (tuple[str, str]): Names of the two nodes joined. Each is a ``ThermalNode`` or a radiator that has a thermal mass
* ``conductance_w_per_k`` (float): Conductance of the path (W/K)

The heat flow from node *i* to node *j* is :math:`G_{ij}(T_i - T_j)`, so each
node obeys:

.. math::

    C_i\,\frac{dT_i}{dt} = Q_{int,i} + Q_{abs,i} - Q_{emit,i}(T_i) + \sum_j G_{ij}(T_j - T_i)

The absorbed and emitted terms are zero for an interior node. Heat is conserved
across a coupling: what one node loses through it the other gains.

A radiator that is coupled to nothing is integrated as described in
`Radiator Thermal Mass`_. Nodes that are coupled are integrated together with
the backward Euler method. That method is stable for any step length and any
conductance, including a conductance large enough that two nodes are
effectively one. It is first-order accurate, so each simulation step is split
into as many as 64 parts, chosen so that no part is longer than a quarter of
the shortest time constant among the coupled nodes.

**Starting temperatures.** By default each node starts at its configured
temperature (``radiator_temperature_k`` or ``temperature_k``). A node with a
long time constant then spends the first part of the run moving from that value
toward the temperatures the run would produce. With
``start_at_equilibrium=True`` the run starts instead at the steady temperatures
for the attitude and power of the first step. A group of coupled nodes that
contains no radiator able to emit has no steady temperature, and keeps its
configured temperatures.

**Telemetry.** Interior node temperatures are recorded at every step in
``thermal_node_temperatures_k``, a mapping from node name to Kelvin. Radiator
temperatures remain in ``radiator_temperatures_k``.

.. code-block:: python

   from conops.config import (
       Radiator,
       RadiatorConfiguration,
       ThermalCoupling,
       ThermalNetwork,
       ThermalNode,
   )

   config.spacecraft_bus.radiators = RadiatorConfiguration(
       radiators=[
           Radiator(
               name="Payload radiator",
               subsystem="payload",
               thermal_mass_j_per_k=9_000.0,
               earth_flux_model="view_factor",
               earth_loading_factor=1.0,
               earth_albedo=0.3,
           )
       ]
   )
   config.spacecraft_bus.thermal = ThermalNetwork(
       nodes=[
           # The detector is heated by the camera's own power draw
           ThermalNode(
               name="Detector",
               thermal_mass_j_per_k=1_500.0,
               subsystem="camera",
               subsystem_power_fraction=0.8,
           ),
           # The optical bench generates no heat
           ThermalNode(name="Optical bench", thermal_mass_j_per_k=60_000.0),
       ],
       couplings=[
           ThermalCoupling(
               between=("Detector", "Optical bench"), conductance_w_per_k=0.5
           ),
           ThermalCoupling(
               between=("Optical bench", "Payload radiator"), conductance_w_per_k=4.0
           ),
       ],
       start_at_equilibrium=True,
   )

payload
~~~~~~~

The :class:`~conops.config.Payload` contains the science instruments.

**Payload Attributes:**

* ``instruments`` (list[Instrument]): List of :class:`~conops.config.Instrument` (or subclass) instances
* ``concurrency`` (:class:`~conops.config.ConcurrencyRules`): What may observe at once: ``max_observing``, the most instruments one observation may use; ``required_guider``, an instrument every observation that uses any must also use; ``exclusive``, pairs that may not observe together. An instrument observes when a request names it in a mode that observes: any mode but ``IDLE``, unless the mode sets ``observing`` to ``False``, as a standby mode that draws its power without observing does. The guider rule applies to observations, which point, and not to scheduled activities. The rules are checked against the ``instrument_modes`` a target names, its own and each sequence step's, when it is made, against a Target of Opportunity when it is submitted and against a scheduled activity's modes. A request naming no modes uses every instrument with modes and is checked as that where it enters, when it is added to the dispatch queue or given to a scheduler, not when it is made, since the simulation builds pointings of its own, such as a charging attitude, that observe nothing

**Instrument Attributes:**

* ``name`` (str): Instrument identifier
* ``power_draw`` (:class:`~conops.config.PowerDraw`): Power consumption by ACS mode, for an instrument without modes
* ``modes`` (list[:class:`~conops.config.InstrumentMode`]): The instrument's operating modes, each a ``name``, a ``power_w`` and an optional ``eclipse_power_w``. With modes, the instrument draws its mode's power and ``power_draw`` is unused. During an observation it is in the mode the request names for it (``instrument_modes`` on the target), or ``SCIENCE`` when the request uses it without naming a mode; a request naming no modes uses the instrument it names, or every instrument with modes, in ``SCIENCE``. Outside the observation, and during an observation that does not use it, the instrument is in ``IDLE``, unless it defines a mode named like the ACS mode (``SAFE``, ``SLEWING``, ``PASS``, ``CHARGING``, ``DESAT``), which then applies. ``IDLE`` and ``SCIENCE`` must be defined when any mode is; other modes are free to add, and a mode's ``observing`` flag, ``True`` unless set, says whether the instrument counts as observing in it for the payload's concurrency rules. A mode's ``science_data`` is what the instrument generates while collecting in that mode (a full frame against a region of interest, say); a mode without it generates the instrument's ``data_generation`` science data, and an instrument with modes that an observation does not use generates nothing during it
* ``heater`` (:class:`~conops.config.Heater`): Optional thermal heater, by ACS mode
* ``data_generation`` (:class:`~conops.config.DataGeneration`): Science data the instrument generates while collecting, and its housekeeping data; targets can set their own science data for it by its ``name``. See :doc:`data_management`

.. code-block:: python

   from conops.config import (
       Payload, Instrument, InstrumentMode, PowerDraw, DataGeneration, ScienceData,
   )

   payload = Payload(
       instruments=[
           Instrument(
               name="X-ray Detector",
               power_draw=PowerDraw(
                   nominal_power=100.0,
                   peak_power=150.0,
                   power_mode={0: 120.0, 1: 80.0},
               ),
               data_generation=DataGeneration(
                   science=ScienceData(rate_gbps=0.001),  # 1 Mbps while collecting
               ),
           ),
           Instrument(
               name="Fine Guidance Sensor",
               power_draw=PowerDraw(nominal_power=15.0),
               data_generation=DataGeneration(
                   science=ScienceData(per_observation_gb=0.01),  # Fixed per observation
               ),
           ),
           Instrument(
               name="Spectrograph",
               modes=[
                   InstrumentMode(name="IDLE", power_w=20.0),
                   InstrumentMode(name="SCIENCE", power_w=150.0, eclipse_power_w=160.0),
                   InstrumentMode(name="SAFE", power_w=5.0),
               ],
           ),
       ]
   )

A request says which instruments it uses and in which mode, by name; the
spectrograph above draws 150 W during an observation whose
``instrument_modes`` is ``{"Spectrograph": "SCIENCE"}`` and 20 W during one that
leaves it out. See :doc:`planning`.

Observation Timing Budgets
^^^^^^^^^^^^^^^^^^^^^^^^^^

``payload.observation_timing`` reserves non-collection time inside each fixed
science task. All three values are finite, nonnegative seconds and default to
zero. ACS ``settle_time`` is already included in ``slewtime``; do not include it
again in these payload budgets.

A budget can be given as calibration steps instead of one number: ``setup_steps``
and ``cleanup_steps`` list :class:`~conops.config.BudgetStep` entries in order, each
with a ``name``, a ``duration_seconds``, the ``instrument_modes`` it puts the
instruments in while it runs (empty: the observation's own modes apply through it)
and a ``data_gb`` it puts on the recorder, such as its frames. The budget's seconds
are then the steps' sum. A target acquisition followed by a characterisation
frame before every observation, or a dark after it, is written this way; the
instruments draw the step's modes during it, the mode telemetry records them, and
the steps' data is counted with the observation's wherever its science data is,
in the simulation, the recorder ledger and the data budget. A step's modes are
checked against the payload when the configuration is made. A single target can
carry its own timing with ``own_timing`` on the :class:`~conops.targets.Pointing`,
in place of its category's (see :doc:`planning`).

.. code-block:: yaml

   payload:
     observation_timing:
       setup_seconds: 30
       cleanup_seconds: 5
       handoff_seconds: 10

The task boundaries remain ``begin`` and ``end``. Useful collection starts at
``begin + slewtime + setup_seconds`` and stops at
``end - cleanup_seconds - handoff_seconds``. These are exported as
``collection_begin`` and ``collection_end``, including with zero budgets.
``ss_min``, ``ss_max``, requested exposure, and queue collection scoring refer
to useful collection, not setup or teardown. Charging and ground contacts do
not acquire these payload overheads.

Setup is a generic budget for any pre-collection activity: configuration,
calibration, acquisition, or another procedure. COAST does not prescribe how
that time is used.

An observation category can set its own budgets in ``observation_timing``, for
instruments whose setup differs; a category without them takes the payload's.
``MissionConfig.observation_timing_for(obsid)`` is the lookup the planners,
dispatch and execution all use, and a plan entry's ``observation_timing`` is its
own. Where the observation is not known, the planners bound its overheads by the
largest of each budget over the payload and every category.

``QueueDITL`` reserves the budgets before visibility, locked-attitude constraint,
pass, and simulation deadlines. For a pass with multiple tracking profiles, the
deadline is the earliest possible ingress trigger across those profiles, not
just the default pass attitude. Science cleanup and handoff finish before that
deadline; ingress constraints still determine which profile actually executes.
For ``CONSTRAINT_AVOIDING``, a path evaluated at admission may change before
ingress as constraints move. Admission therefore reserves a time-independent
upper bound: two rest-to-rest rotations of at most 180 degrees, using the
slowest configured rate and acceleration, plus one settling period, one second
of numerical rounding headroom, and the existing pass-trigger buffer.
Execution still evaluates the actual path and
constraints at ingress. This can reserve extra idle time, but cannot move
ingress ahead of the reserved cleanup deadline under the configured kinematic
limits. Quaternion admission continues to use the exact attitude-specific
duration. New slew algorithms must supply a duration bound before admission
can use them; extending the waypoint planner also requires updating its bound.
A pending recharge discovered by a timestep's
power integration also shortens the collection window before data is counted,
without delaying the charge command. If a later interruption cannot leave the
reserved cleanup/handoff time, generation fails instead of exporting a normal
observation with impossible timing. This can occur with unanticipated interrupts
or a cleanup/handoff budget longer than the available recharge warning time.

Charging and ground-contact interruptions end the current visit, not the target's
remaining integration allocation. A target with positive remaining ``exptime``
stays eligible for later visits, subject to visibility and ``ss_min``, which relaxes
to the remainder once the target has collected anything, in dispatch and in the
plans alike; a remainder shorter than the simulation step is rounding, not science,
and ends the target. Exhausted or explicitly completed targets are not reopened, and
integration budgets are not reset at day boundaries.

Locked-attitude validation includes the ephemeris samples bracketing the whole
planned interval, including the first sample at or after a fractional end time.
If that upper sample violates a constraint, the task is shortened to the previous
sample, with cleanup and handoff reserved before it; a visit too short for
``ss_min`` is rejected. This prevents an unchecked final partial cell from
crossing into a sampled keepout. It remains a sampled check, not proof against
an excursion that enters and leaves a keepout entirely between adjacent samples.

Housekeeping ``collection_seconds`` integrates the useful part of each timestep,
including partial steps. Data generation and remaining requested exposure use
this duration for both zero and nonzero budgets. Detailed phase reporting is
separate from this collection-window contract. ACS ``SCIENCE`` still describes pointing during setup and teardown;
its duration must not be used as useful exposure. Zero-budget plans also use
exact collection windows instead of whole-timestep exposure decrements; legacy
rounded exposure totals and observation boundaries can therefore change.
Collection telemetry includes executed time on attempts later dropped for not
meeting the minimum snapshot; it can exceed exposure in the delivered entries.
Power remains governed by the existing mode-dependent model. ``DITL`` replay
preserves serialized collection windows, deriving them from configuration only
when absent. Collection cannot begin before the executed slew and setup finish,
even if the slew takes longer than planned. A late start reduces collection;
it does not move the planned cutoff or rewrite the delivered plan.
``SequentialScheduler`` does not
support these budgets and rejects nonzero values; use ``QueueDITL`` to generate
budgeted plans.

These are planning budgets, not flight-procedure timeouts or a guarantee of
on-time return. The procedure must independently bound startup, handle settling
failure, and enforce the collection cutoff and cleanup deadline.

Telescope Instruments
^^^^^^^^^^^^^^^^^^^^^

:class:`~conops.config.Telescope` is a subclass of :class:`~conops.config.Instrument`
that adds optical configuration via a nested :class:`~conops.config.TelescopeConfig`.
A ``Telescope`` can be placed directly in ``Payload.instruments`` alongside any other
``Instrument``.

**Telescope Attributes** (in addition to Instrument fields):

* ``boresight`` (tuple[float, float, float]): Compatibility input and derived
  property giving instrument ``+X`` in spacecraft body coordinates. Defaults to
  ``(1, 0, 0)``. When supplied without ``mounting``, COAST normalizes the vector
  and derives a deterministic mounting. Assigning it later replaces the complete
  mounting atomically.
* ``mounting`` (:class:`~conops.config.InstrumentMounting`): Full rigid
  instrument-to-body rotation. The scalar-first Hamilton quaternion maps instrument
  vectors into spacecraft body coordinates. Instrument ``+X`` is the science
  boresight and instrument ``+Z`` is the zero-roll reference. This is the
  authoritative geometry. Mounting objects are immutable; replace the complete
  object to change the installation. A telescope given neither ``mounting`` nor
  ``boresight`` takes the bus's `Spacecraft frame`_.
* ``optics`` (:class:`~conops.config.TelescopeConfig`): Optical configuration

Science target RA/Dec and roll are defined in the selected telescope frame. COAST
converts them to the physical spacecraft attitude before evaluating body-mounted
panels, radiators, trackers, slew-axis limits, and executed-attitude constraints.
Telescope-local keep-outs must be roll-independent and are evaluated against the
science line of sight during target selection and against the transformed telescope
boresight during execution. Put roll-dependent constraints for body-mounted hardware
on the spacecraft constraint configuration, where spacecraft roll is defined.

**TelescopeConfig Attributes:**

* ``aperture_m`` (float | None): Clear aperture diameter in metres
* ``focal_length_m`` (float | None): Effective focal length in metres
* ``f_number`` (float | None): Focal ratio — auto-derived as ``focal_length_m / aperture_m``
  when both are provided and ``f_number`` is omitted; validated for consistency when all
  three are supplied
* ``telescope_type`` (:class:`~conops.config.TelescopeType`): Optical design family
* ``tube_length_m`` (float | None): Physical tube length in metres (useful for
  folded or catadioptric designs where tube length differs from focal length)

**TelescopeType values:**

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Enum member
     - Value
   * - ``NEWTONIAN``
     - ``"Newtonian"``
   * - ``CASSEGRAIN``
     - ``"Cassegrain"``
   * - ``RITCHEY_CHRETIEN``
     - ``"Ritchey-Chrétien"``
   * - ``SCHMIDT_CASSEGRAIN``
     - ``"Schmidt-Cassegrain"``
   * - ``MAKSUTOV_CASSEGRAIN``
     - ``"Maksutov-Cassegrain"``
   * - ``KORSCH``
     - ``"Korsch"``
   * - ``GREGORIAN``
     - ``"Gregorian"``
   * - ``DALL_KIRKHAM``
     - ``"Dall-Kirkham"``
   * - ``TMA``
     - ``"Three Mirror Anastigmat"``
   * - ``REFRACTOR``
     - ``"Refractor"``
   * - ``OTHER``
     - ``"Other"`` *(default)*

``TelescopeConfig`` also exposes a read-only ``plate_scale_arcsec_per_um`` property
(``206265 / focal_length_m_in_um``) for convenience, returning ``None`` when
``focal_length_m`` is not set.

.. code-block:: python

   from conops.config import (
       Payload,
       Instrument,
       InstrumentMounting,
       Telescope,
       TelescopeConfig,
       TelescopeType,
       PowerDraw,
       DataGeneration,
       ScienceData,
   )

   import math

   # f_number is derived automatically from aperture and focal length
   primary = Telescope(
       name="Primary Telescope",
       boresight=(1.0, 0.0, 0.0),         # aligned with spacecraft boresight (default)
       power_draw=PowerDraw(nominal_power=80.0, peak_power=120.0),
       data_generation=DataGeneration(science=ScienceData(rate_gbps=0.5)),
       optics=TelescopeConfig(
           aperture_m=0.5,
           focal_length_m=3.5,             # f_number → 7.0 (auto-derived)
           telescope_type=TelescopeType.RITCHEY_CHRETIEN,
           tube_length_m=1.2,
       ),
   )

   # Off-axis telescope: boresight 30° off spacecraft +X, rotated toward +Y
   off_axis_boresight = (math.cos(math.radians(30)), math.sin(math.radians(30)), 0.0)
   secondary = Telescope(
       name="Secondary Telescope",
       boresight=off_axis_boresight,
       optics=TelescopeConfig(aperture_m=0.15, focal_length_m=1.5),
   )

   # Full +Y mount with instrument +Z aligned to body +Z. A positive 90°
   # rotation about body +Z maps instrument +X onto body +Y.
   side_mounted = Telescope(
       name="Side-mounted Telescope",
       mounting=InstrumentMounting(
           body_from_instrument_quaternion_wxyz=(2**-0.5, 0.0, 0.0, 2**-0.5),
       ),
   )

   print(primary.optics.f_number)                     # 10.0
   print(primary.optics.plate_scale_arcsec_per_um)    # ~3.44e-5 arcsec/µm

   # Mix Telescope and plain Instrument in the same payload
   payload = Payload(
       instruments=[
           primary,
           Instrument(name="Fine Guidance Sensor", power_draw=PowerDraw(nominal_power=15.0)),
       ]
   )

JSON Configuration
^^^^^^^^^^^^^^^^^^

``Telescope`` serialises cleanly to/from JSON. The ``optics`` block maps directly
to the ``TelescopeConfig`` fields:

.. code-block:: json

   {
     "payload": {
       "instruments": [
         {
           "name": "Primary Telescope",
           "boresight": [1.0, 0.0, 0.0],
           "power_draw": { "nominal_power": 80.0, "peak_power": 120.0, "power_mode": {} },
           "data_generation": { "rate_gbps": 0.5, "per_observation_gb": 0.0 },
           "optics": {
             "aperture_m": 0.5,
             "focal_length_m": 3.5,
             "f_number": 7.0,
             "telescope_type": "Ritchey-Chrétien",
             "tube_length_m": 1.2
           }
         }
       ]
     }
   }

battery
~~~~~~~

The :class:`~conops.config.Battery` models the spacecraft battery system.

**Attributes:**

* ``name`` (str): Battery identifier
* ``amphour`` (float): Battery capacity in amp-hours
* ``voltage`` (float): Battery voltage (Volts)
* ``watthour`` (float): Total energy capacity (Watt-hours, auto-calculated)
* ``max_depth_of_discharge`` (float): Maximum allowed DoD (0-1)
* ``recharge_threshold`` (float): SOC level that starts emergency recharge (0-1)
* ``recharge_clear_threshold`` (float): SOC level that clears emergency recharge
  (0-1, defaults to ``recharge_threshold + 0.005`` capped at 1.0)
* ``charge_level`` (float): Current charge in Watt-hours
* ``planning_level`` (float | None): Battery level fraction the schedulers keep a plan above, charging in idle sunlit time when they must. Defaults to the depth-of-discharge floor, ``1 - max_depth_of_discharge``; ``None`` plans without regard to the battery. See :doc:`planning`.
* ``planning_recharge_level`` (float): Battery level fraction a plan never assumes the battery above: charging, in a ``CHARGE`` entry or during an observation, is not counted past it (0-1, default 1.0, at least ``planning_level``)

.. code-block:: python

   from conops.config import Battery

   battery = Battery(
       name="Primary Battery",
       amphour=20.0,
       voltage=28.0,
       watthour=560.0,  # Optional, calculated from amphour * voltage
       max_depth_of_discharge=0.4,  # Allow 40% discharge
       recharge_threshold=0.95,     # Start emergency recharge below 95% SOC
       recharge_clear_threshold=0.955,  # Continue charging until 95.5% SOC
   )

constraint
~~~~~~~~~~

The :class:`~conops.config.Constraint` defines pointing constraints for the spacecraft.

**Attributes:**

* ``sun_constraint``: Minimum angle from the Sun
* ``anti_sun_constraint``: Maximum angle from anti-Sun direction
* ``moon_constraint``: Minimum angle from the Moon
* ``science_in_eclipse`` (bool, default ``True``): Whether observations may run
  in eclipse. Set ``False`` to restrict observing to sunlit intervals; an
  observation category can override this default. See `Science in eclipse`_.
* ``eclipse_intervals``: Intervals, each a ``(start, end)`` pair in Unix seconds, datetimes or ISO-8601 strings, during which the spacecraft is taken to be in eclipse whatever the ephemeris says, for a test of an eclipse the orbit does not give. The constraint's eclipse test, the solar panels, the bus and instrument eclipse power, the planners' battery ledger, the momentum sources' Sun, telemetry and the timeline plots all see them
* ``earth_constraint``: Minimum angle from Earth limb
* ``panel_constraint``: Solar panel pointing constraint
* ``ephem``: Ephemeris object (set at runtime, not serialized)

.. code-block:: python

   import rust_ephem
   from conops.config import Constraint

   constraint = Constraint(
       sun_constraint=rust_ephem.SunConstraint(min_angle=45.0),
       moon_constraint=rust_ephem.MoonConstraint(min_angle=20.0),
       earth_constraint=rust_ephem.EarthLimbConstraint(min_angle=15.0),
       panel_constraint=(
           rust_ephem.SunConstraint(min_angle=45.0, max_angle=135.0)
           & ~rust_ephem.EclipseConstraint()
       ),
   )

   # Set ephemeris at runtime
   constraint.ephem = ephemeris

Science in eclipse
^^^^^^^^^^^^^^^^^^

Set the policy before creating requests or binding a program:

.. code-block:: python

   from conops.config import ObservationCategory

   config.constraint.science_in_eclipse = False
   config.observation_categories.categories.append(
       ObservationCategory(
           name="Eclipse-capable follow-up", obsid_min=9000, obsid_max=9999,
           science_in_eclipse=True,
       )
   )

``ObservationCategory.science_in_eclipse=None`` inherits the mission default;
``True`` allows that category to observe during eclipse, and ``False`` forbids it.
The default mission value preserves existing behaviour. The resolved policy is
available through ``config.science_in_eclipse_for(obsid)`` and is shared by
request visibility, dispatch, all three planners and rolling replanning, including
Targets of Opportunity and moving targets. ``Constraint.in_science_constraint``,
``science_constraint_name`` and ``in_science_constraint_batch`` apply the mission
default unless given a policy: pass
``science_in_eclipse=config.science_in_eclipse_for(obsid)`` to check one request
as the planners do. Protected sequences must fit wholly
inside a permitted window. Setup and cleanup hold times also fit inside that
window; the slew into it may start earlier if the existing slew rules permit it.

Both the ephemeris's natural eclipses and ``eclipse_intervals`` apply. A natural
eclipse is the umbra only, as it is for the panel and radiator constraints: the
spacecraft counts as sunlit in the penumbra. Natural
window boundaries use rust-ephem's ephemeris resolution; injected intervals use
half-open bounds, including boundaries between simulation ticks. Science credit
and data collection are clipped before a forbidden interval. A saved plan that
violates the policy is rejected before execution: regenerate the plan after
changing its observing policy or eclipses.

This policy controls observation availability. Instrument standby modes and
``eclipse_power_w`` still come from the mission's load configuration. Scheduled
activities retain their explicit modes, and hardware keep-outs still apply to
slews and holds. Synthetic eclipse activities are no longer needed solely to
prohibit science; keep an activity when it represents a separate required
operation or a particular instrument mode.

Roll-dependent stray light
^^^^^^^^^^^^^^^^^^^^^^^^^^

A stray-light patch, a region beside the boresight into which a bright body scatters light, is written as a ``rust_ephem`` field-of-view polygon on ``science_constraint``: a :class:`~rust_ephem.constraints.BodyConstraint` for the Sun, Moon or Earth, or a :class:`~rust_ephem.constraints.BrightStarConstraint` for a list of stars, each with the patch as ``fov_polygon`` in the instrument frame (gnomonic degrees; at zero roll +v points north and +u east, and a roll is the position angle of +v east of north). Leave ``roll_deg`` unset so the roll in question is used. The patch turns with the instrument, so where it sits on the sky depends on the roll: the check is applied to science attitudes at their roll, named ``Science`` in the violation names, and the roll optimiser tests the candidate rolls in power order and takes the first that keeps the patch clear, or the power-optimal roll when none does. Charging, safe-mode and idle attitudes take the power-optimal roll regardless.

A :class:`~rust_ephem.constraints.StrayLightConstraint` (rust_ephem 0.18 or later) on ``science_constraint`` is roll-dependent in the same way: it is checked at each attitude's roll and steers the roll optimiser. Given no roll, rust_ephem evaluates it at one nominal attitude, so visibility windows leave it out; in an OR with other rules the other rules still shape the windows. Testing a roll takes a light integral, far more than a proximity rule. It cannot be used on a telescope-local constraint, which must be roll-independent.

.. code-block:: python

   from rust_ephem.constraints import BodyConstraint, BrightStarConstraint

   # A 10-degree patch 20 degrees from the boresight towards -u.
   patch = [(-26.0, -5.0), (-16.0, -5.0), (-16.0, 5.0), (-26.0, 5.0)]
   constraint = Constraint(
       sun_constraint=rust_ephem.SunConstraint(min_angle=45.0),
       science_constraint=(
           BodyConstraint(body="Sun", fov_polygon=patch)
           | BodyConstraint(body="Earth", fov_polygon=patch)
           | BrightStarConstraint(
               stars=[(101.287, -16.716), (279.235, 38.784)], fov_polygon=patch
           )
       ),
   )

Constraints for one target
^^^^^^^^^^^^^^^^^^^^^^^^^^

The constraints above apply to every target. A request (a ``Pointing``, a
``TOORequest`` or a request in a program) can also be given constraints of its
own, which apply only while that target is observed. There are three fields:

* ``science_constraint``: replaces the mission's ``constraint.science_constraint``
  for this target. It takes any ``rust_ephem`` constraint, or a combination of
  them written with ``|`` and ``&``, and may be stricter or looser than the
  mission's.
* ``extra_constraint``: a constraint or combination applied in addition to every
  other science constraint. The target is not observed where it is violated, so
  it can only narrow when the target is observed.
* ``constraint_overrides``: parameter values for this target, by ``rust_ephem``
  constraint ``type`` (``sun``, ``moon``, ``earth_limb``, ``stray_light`` and so
  on) and then by parameter name. Each value is set on every constraint of that
  type in the science constraint that applies to the target, wherever it sits in
  a combination. ``{"stray_light": {"max_ratio": 0.5}}`` gives one target its own
  stray-light limit while the :external+rust_ephem:py:class:`StrayLightConstraint`
  and its point-source transmittance table are written once, on the mission. A
  value may be stricter or looser than the mission's. A request is refused when
  it is made if no constraint of a named type applies to it, if the constraint
  has no parameter of that name, or if the value is not one the constraint
  accepts.

When more than one is set, ``science_constraint`` is taken first, the overrides
are then set in it, and ``extra_constraint`` is applied to the result. The
overrides do not reach into ``extra_constraint``, which is written for the target
already, or into the mission's Sun, Earth and Moon constraints. Those, with the
orbit, star-tracker, safety and hardware constraints, are the mission's for every
target, and so is a telescope's own constraint.

The target's constraints are used wherever the target is tested: its visibility
windows, the roll chosen for it, the attitude check of dispatch and of each
planner, and the check made at every step of a run. A slew to or from the
target, and any other mode, is checked against the mission's constraints only.
Violations are named ``Science``.

Each plan entry made for the target keeps these fields, and a saved plan
writes them, so a replayed plan is checked against the same limits. Targets with
equal constraints of their own share one set of constraint lookups; each
distinct value is evaluated separately.

.. code-block:: python

   from rust_ephem import EarthLimbConstraint
   from rust_ephem.constraints import StrayLightConstraint

   config.constraint.science_constraint = StrayLightConstraint(
       pst=pst, conversion_factor=3.0e-9, max_ratio=3.0
   )

   # A tighter limit for one target, and a looser one for another.
   faint = Pointing(
       config=config,
       obsid=1,
       ra=150.0,
       dec=2.0,
       constraint_overrides={"stray_light": {"max_ratio": 0.5}},
   )
   bright = Pointing(
       config=config,
       obsid=2,
       ra=83.6,
       dec=22.0,
       constraint_overrides={"stray_light": {"max_ratio": 20.0}},
   )
   # A wider Earth limb limit for a third, on top of everything else.
   limb = Pointing(
       config=config,
       obsid=3,
       ra=10.7,
       dec=41.3,
       extra_constraint=EarthLimbConstraint(min_angle=30.0),
   )

ground_stations
~~~~~~~~~~~~~~~

The :class:`~conops.config.GroundStationRegistry` contains all ground stations.

**GroundStationRegistry Methods:**

* ``add(station)``: Add a ground station
* ``get(code)``: Get station by code
* ``codes()``: List all station codes
* ``default()``: Get pre-populated registry

**GroundStation Attributes:**

* ``code`` (str): Short identifier (e.g., "MAL", "SGS")
* ``name`` (str): Human-readable name
* ``latitude_deg`` (float): Latitude in degrees
* ``longitude_deg`` (float): Longitude in degrees
* ``elevation_m`` (float): Elevation in meters
* ``min_elevation_deg`` (float): Minimum pass elevation
* ``schedule_probability`` (float): Probability of scheduling (0-1)
* ``bands`` (list[BandCapability]): Supported frequency bands
* ``gain_db`` (float | None): Antenna gain in dB

.. code-block:: python

   from conops.config import GroundStationRegistry, GroundStation, BandCapability

   ground_stations = GroundStationRegistry(
       stations=[
           GroundStation(
               code="MAL",
               name="Malindi",
               latitude_deg=-3.22,
               longitude_deg=40.12,
               elevation_m=0.0,
               min_elevation_deg=10.0,
               schedule_probability=1.0,
               bands=[
                   BandCapability(
                       band="S",
                       uplink_rate_mbps=2.0,
                       downlink_rate_mbps=10.0,
                   ),
               ],
           ),
           GroundStation(
               code="SGS",
               name="Svalbard",
               latitude_deg=78.229,
               longitude_deg=15.407,
               min_elevation_deg=5.0,
               schedule_probability=0.8,
               bands=[
                   BandCapability(band="X", downlink_rate_mbps=150.0),
               ],
           ),
       ]
   )

recorder
~~~~~~~~

The :class:`~conops.config.OnboardRecorder` simulates onboard data storage.

**Attributes:**

* ``name`` (str): Recorder identifier
* ``capacity_gb`` (float): Maximum capacity in Gigabits
* ``current_volume_gb`` (float): Current stored data in Gigabits
* ``yellow_threshold`` (float): Warning threshold (fraction, 0-1)
* ``red_threshold`` (float): Critical threshold (fraction, 0-1)
* ``planning_limit`` (float | None): Fraction of capacity the schedulers keep the recorder below, assuming every contact downlinks for its whole length. Defaults to ``red_threshold``, where the red alert fires; ``None`` plans without regard to the recorder. See :doc:`planning`.

.. code-block:: python

   from conops.config import OnboardRecorder

   recorder = OnboardRecorder(
       name="Solid State Recorder",
       capacity_gb=128.0,
       current_volume_gb=0.0,
       yellow_threshold=0.7,  # 70% full warning
       red_threshold=0.9,     # 90% full critical
       planning_limit=0.8,    # plans leave 20% for a missed contact
   )

fault_management
~~~~~~~~~~~~~~~~

The :class:`~conops.config.FaultManagement` monitors parameters and triggers safe mode.

**Attributes:**

* ``thresholds`` (list[FaultThreshold]): Parameter thresholds
* ``red_limit_constraints`` (list[FaultConstraint]): Pointing constraints
* ``safe_mode_on_red`` (bool): Trigger safe mode on RED conditions

**FaultThreshold Attributes:**

* ``name`` (str): Parameter name to monitor
* ``yellow`` (float): Yellow (warning) threshold
* ``red`` (float): Red (critical) threshold
* ``direction`` (str): "below" or "above"

.. code-block:: python

   from conops.config import FaultManagement, FaultThreshold
   import rust_ephem

   fault_management = FaultManagement(
       thresholds=[
           FaultThreshold(
               name="battery_level",
               yellow=0.5,
               red=0.4,
               direction="below",  # Alert when value drops below threshold
           ),
           FaultThreshold(
               name="recorder_fill_fraction",
               yellow=0.7,
               red=0.9,
               direction="above",  # Alert when value exceeds threshold
           ),
       ],
       safe_mode_on_red=True,
   )

   # Add red limit constraint for Sun avoidance
   fault_management.add_red_limit_constraint(
       name="Sun Avoidance",
       constraint=rust_ephem.SunConstraint(min_angle=20.0) & ~rust_ephem.EclipseConstraint(),
       time_threshold_seconds=120.0,
       description="Avoid pointing within 20° of Sun for more than 2 minutes",
   )

observation_categories
~~~~~~~~~~~~~~~~~~~~~~

The :class:`~conops.config.ObservationCategories` defines how observations are categorized
based on their target ID (obsid), for visualization and for the scheduling settings
the dynamic merit model reads (see `Dynamic Merit: Urgency, Cadence and Program Balance`_).

**Attributes:**

* ``categories`` (list[ObservationCategory]): Category definitions
* ``default_name`` (str): Default category name
* ``default_color`` (str): Default visualization color

Each :class:`~conops.config.ObservationCategory` also carries:

* ``program`` (str, optional): Program the targets count toward; defaults to the
  category name
* ``cadence_seconds`` (float, optional): Desired interval between visits
* ``time_share`` (float in ``[0, 1]``, optional): Allocated fraction of science time
* ``time_budget_seconds`` (float, optional): The most science the category's targets
  may collect over a run, counting what they had collected before it. Dispatch does
  not select a target of a category whose budget leaves less than its minimum
  snapshot, or a visit of its sequence, and sizes an observation to what is left; the
  planners cap each snapshot to what the plan leaves and place nothing once less than
  a minimum snapshot is left, a visit only whole; the long-range allocator gives the
  category's requests no more than the budget leaves; the category summary reports
  the budget and the fraction of it the run used
* ``observation_timing`` (:class:`~conops.config.ObservationTiming`, optional): The
  category's own setup, cleanup and handoff budgets, where they differ from
  ``payload.observation_timing`` (see `Observation Timing Budgets`_)
* ``antenna_repoints`` (``allowed``, ``reported`` or ``forbidden``, default ``allowed``):
  What an antenna repoint during one of the category's observations means; ``forbidden``
  keeps the category's snapshots between repoints (see :doc:`communications`)
* ``science_in_eclipse`` (bool or ``None``, default ``None``): Override the
  mission's eclipse observing policy, or inherit it with ``None`` (see
  `Science in eclipse`_)
* ``interruptible`` (bool, default ``True``): Whether a Target of Opportunity may cut
  short the category's observations (see :doc:`target_of_opportunity`)

Observation groups
~~~~~~~~~~~~~~~~~~

Beside the categories, ``observation_groups`` (:class:`~conops.config.ObservationGroups`)
lists named sets of targets observed under one window and one budget, and preferred
one after another: the targets of one redshift bin or one field. Each
:class:`~conops.config.ObservationGroup` has:

* ``name`` (str) and ``members`` (list of observation IDs); a target belongs to at most
  one group
* ``window_start`` and ``window_deadline`` (Unix seconds, a datetime or an ISO string,
  optional): the window in which the group's science may begin, which narrows each
  member's own earliest start and deadline
* ``time_budget_seconds`` (float, optional): the most science the group's targets may
  collect together over a run, counting what they had collected before it, applied
  beside their categories' budgets by dispatch, the planners and the allocator
* ``prefer_contiguous`` (bool, default ``True``): whether the group's targets are
  preferred one after another. Dispatch adds ``targets.group_contiguity_weight`` to a
  member's merit once another member has just been observed, so a member outranked
  by a target outside the group follows it anyway; the priority-first placement, which
  seeds the local-search and CP-SAT planners, goes on with the group once it has placed
  one of its targets. With the weight at 0 dispatch does not prefer them.

.. code-block:: python

   from conops.config import ObservationGroup, ObservationGroups

   config.observation_groups = ObservationGroups(groups=[
       ObservationGroup(
           name="bin 0.3-0.5",
           members=[10021, 10034, 10047],
           window_start="2029-03-10T00:00:00Z",
           window_deadline="2029-03-20T00:00:00Z",
           time_budget_seconds=6 * 3600,
       ),
   ])
   config.targets.group_contiguity_weight = 20.0

The category summary's companion, ``summary_by_group``, reports each group's targets,
those observed, its visits and science, and its budget and the fraction used (see
:doc:`visualization`, Reporting).

.. code-block:: python

   from conops.config import ObservationCategories, ObservationCategory

   categories = ObservationCategories(
       categories=[
           ObservationCategory(
               name="Science",
               obsid_min=10000,
               obsid_max=30000,
               color="tab:blue",
           ),
           ObservationCategory(
               name="Calibration",
               obsid_min=90000,
               obsid_max=91000,
               color="gray",
               interruptible=False,  # ToOs wait for calibrations to finish
           ),
           ObservationCategory(
               name="Monitoring",
               obsid_min=40000,
               obsid_max=50000,
               cadence_seconds=86400,  # daily visits
               time_share=0.2,
           ),
           ObservationCategory(
               name="TOO",
               obsid_min=30000,
               obsid_max=40000,
           ),
       ],
       default_name="Other",
       default_color="tab:purple",
   )

   # Or use defaults
   categories = ObservationCategories.default_categories()

requirements
~~~~~~~~~~~~

``MissionConfig.requirements`` is a list of mission requirements, such as slew
times by class and limits on telemetry quantities. They are checked against a
plan and a run and do not constrain either. See :doc:`requirements`.

scheduler
~~~~~~~~~

The :class:`~conops.config.SchedulerConfig` selects how a simulation built with
:func:`~conops.ditl.create_ditl` decides what to observe. The default is queue
dispatch, so configurations without this section behave as before.

**Attributes:**

* ``mode`` (str): ``dispatch`` (:class:`~conops.ditl.QueueDITL` picks each next
  target), ``planned`` (one plan built up front, executed by
  :class:`~conops.ditl.DITL`) or ``rolling`` (:class:`~conops.ditl.RollingHorizonDITL`
  rebuilds the plan as it runs)
* ``kind`` (str): the scheduler that builds plans in ``planned`` and ``rolling``
  modes: ``priority`` (the default), ``local_search`` or ``cp_sat`` (needs
  ``coast-sim[cpsat]``)
* ``include_passes`` (default true) and ``successor_retries`` (3 by default,
  ``unlimited`` to try every start; see :doc:`planning`), for every scheduler
* local search, for ``local_search`` and ``cp_sat``: ``seed`` (defaults to
  ``random_seed``, which the priority scheduler uses to break ties), ``time_limit``,
  ``max_iterations``, ``earliness_weight``, ``neighborhood``, ``history_length``
* CP-SAT, for ``cp_sat`` only: ``solver_time_limit``, ``solver_deterministic_time``
  (set it, with ``workers: 1`` and a ``seed``, for runs that repeat exactly),
  ``chunk_seconds``, ``workers``, ``max_candidates``
* ``replanning`` (:class:`~conops.config.ReplanSettings`): for ``rolling`` mode,
  ``horizon_seconds`` (default one day), ``replan_interval_seconds`` (default 12
  hours), ``commit_lead_time_seconds`` (default 0), ``rapid_replans`` and
  ``allow_interrupts`` (both default true)
* ``allocation`` (:class:`~conops.config.AllocationSettings`, unset by default): a
  long-range allocator for ``dispatch`` and ``rolling`` modes, with ``bin_seconds``
  (default one day), ``efficiency`` (default 0.75), ``reserve``, the fraction of
  each day kept free for ToOs (default 0.1), ``solver`` (``milp``, the default,
  which needs ``coast-sim[cpsat]``, or ``greedy``), ``time_limit_seconds`` for the
  MILP solver, HiGHS (default 10), and ``bonus``; not allowed in ``planned`` mode.

  ``bonus`` (default 0.5) is the fraction of a request's value its allocated time
  gains, in the bin it is allocated to, shown as the ``allocation`` merit term. It is
  how strongly scheduling follows the allocation: allocated time competes with all
  other work on merit, so a larger bonus keeps closer to the allocation, and
  ``bonus: 0`` ignores when a request was allocated.

Scheduler settings left unset use the scheduler's defaults; setting one that does
not apply to the chosen scheduler is an error. ``dispatch`` mode uses none of them.
See :doc:`planning` for what each mode and scheduler does.

.. code-block:: yaml

   scheduler:
     mode: rolling
     kind: cp_sat
     solver_time_limit: 10
     solver_deterministic_time: 20
     workers: 1
     seed: 7
     time_limit: 5
     replanning:
       horizon_seconds: 43200
       replan_interval_seconds: 21600
       commit_lead_time_seconds: 1800
     allocation:
       bin_seconds: 86400
       reserve: 0.1
       bonus: 0.5

.. code-block:: python

   from conops import create_ditl

   ditl = create_ditl(config, targets, begin, end)  # QueueDITL, DITL or RollingHorizonDITL
   ditl.calc()

visualization
~~~~~~~~~~~~~

The :class:`~conops.config.VisualizationConfig` controls plot appearance.
This field is excluded from JSON serialization.

**Attributes:**

* ``mode_colors`` (dict): Color of each ACS mode, by mode name. Every mode has a
  default color of its own, and a mode left out of a supplied mapping keeps its
  default
* ``font_family`` (str): Font for plots
* ``title_font_size`` (int): Title font size
* ``label_font_size`` (int): Axis label font size
* ``figsize`` (tuple): Default figure size
* ``timeline_figsize`` (tuple): DITL timeline figure size
* ``data_telemetry_figsize`` (tuple): Data management plot size

.. code-block:: python

   from conops.config import VisualizationConfig

   visualization = VisualizationConfig(
       mode_colors={
           "SCIENCE": "green",
           "SLEWING": "orange",
           "SAA": "purple",
           "PASS": "cyan",
           "CHARGING": "yellow",
           "SAFE": "red",
           "IDLE": "lightsteelblue",
           "DESAT": "magenta",
           "ACTIVITY": "saddlebrown",
       },
       font_family="DejaVu Sans",
       title_font_size=14,
       figsize=(16, 10),
   )

Complete Programmatic Example
-----------------------------

Here is a complete example of creating a ``MissionConfig`` programmatically:

.. code-block:: python

   from conops.config import (
       MissionConfig,
       SpacecraftBus,
       SolarPanelSet,
       SolarPanel,
       Payload,
       Instrument,
       Battery,
       Constraint,
       GroundStationRegistry,
       GroundStation,
       OnboardRecorder,
       FaultManagement,
       PowerDraw,
       DataGeneration,
       ScienceData,
       BandCapability,
       AttitudeControlSystem,
       Heater,
   )
   from conops.common import ACSMode
   import rust_ephem

   # Create fault management with custom thresholds
   fault_management = FaultManagement()
   fault_management.add_threshold("battery_level", yellow=0.5, red=0.4, direction="below")

   # Create the complete configuration
   config = MissionConfig(
       name="Example Observatory",
       spacecraft_bus=SpacecraftBus(
           name="Observatory Bus",
           power_draw=PowerDraw(
               nominal_power=50.0,
               peak_power=300.0,
               power_mode={0: 70.0, 1: 100.0},
               eclipse_power=75.0
           ),
           attitude_control=AttitudeControlSystem(
               slew_acceleration=0.01,
               max_slew_rate=0.3,
               slew_accuracy=0.01,
               settle_time=10.0
           ),
           heater=Heater(
               name="Bus Heaters",
               power_draw=PowerDraw(
                   nominal_power=25.0,
                   eclipse_power=75.0
               )
           )
       ),
       solar_panel=SolarPanelSet(
           name="Solar Array",
           panels=[
               SolarPanel(
                   name="Panel A",
                   gimbled=False,
                   sidemount=True,
                   max_power=500.0,
                   conversion_efficiency=0.94
               )
           ],
           conversion_efficiency=0.95
       ),
       payload=Payload(
           instruments=[
               Instrument(
                   name="Main Instrument",
                   power_draw=PowerDraw(nominal_power=100.0, peak_power=150.0),
                   data_generation=DataGeneration(science=ScienceData(rate_gbps=0.001))
               )
           ]
       ),
       battery=Battery(
           amphour=20.0,
           voltage=28.0,
           max_depth_of_discharge=0.4,
           recharge_threshold=0.95,
           recharge_clear_threshold=0.955,
       ),
       constraint=Constraint(
           sun_constraint=rust_ephem.SunConstraint(min_angle=45.0),
           moon_constraint=rust_ephem.MoonConstraint(min_angle=20.0),
           earth_constraint=rust_ephem.EarthLimbConstraint(min_angle=15.0)
       ),
       ground_stations=GroundStationRegistry(
           stations=[
               GroundStation(
                   code="GND",
                   name="Ground Station",
                   latitude_deg=35.0,
                   longitude_deg=-106.0,
                   min_elevation_deg=10.0,
                   bands=[BandCapability(band="S", downlink_rate_mbps=10.0)]
               )
           ]
       ),
       recorder=OnboardRecorder(
           capacity_gb=64.0,
           yellow_threshold=0.7,
           red_threshold=0.9
       ),
       fault_management=fault_management
   )

Automatic Fault Thresholds
--------------------------

When a ``MissionConfig`` is created, it automatically initializes default fault thresholds
based on the battery and recorder configuration:

1. **battery_level**: Yellow at ``1.0 - max_depth_of_discharge``, Red 10% below that
2. **recorder_fill_fraction**: Uses the recorder's ``yellow_threshold`` and ``red_threshold``
3. **star_tracker_functional_count**: When star trackers are configured, both yellow and red are set to
   ``num_trackers - 1`` with ``direction="below"``. This fires when any tracker enters a **soft**
   constraint zone (degraded pointing quality). ``star_tracker_functional_count`` is computed as
   ``num_trackers - soft_violation_count`` and is not affected by hard keepout violations.
4. **star_tracker_hard_violations**: When star trackers are configured, yellow and red are both set to
   ``0.5`` with ``direction="above"`` and ``triggers_safe_mode=False``. Any integer violation (≥ 1)
   immediately fires RED. Hard violations are tracked separately from ``star_tracker_functional_count``
   and always represent a health-and-safety event (tracker inside a HARD_KEEPOUT zone).
   No thresholds are added if no star trackers are configured.
5. **radiator_hard_violations**: When radiators are configured, yellow and red are both set to ``0.5``
   with ``direction="above"`` and ``triggers_safe_mode=False``. Any radiator entering a hard keepout
   zone immediately fires RED.
6. **telescope_hard_violations**: When a telescope hard constraint exists in the payload configuration,
   yellow and red are both set to ``0.5`` with ``direction="above"`` and ``triggers_safe_mode=False``.
   The field is 0 or 1 (single constraint); any violation fires RED immediately.

You can override these by adding custom thresholds to the ``FaultManagement`` instance before calling
``init_fault_management_defaults()`` (defaults are skipped if a threshold for that parameter already exists).

.. code-block:: python

   from conops.config import MissionConfig, FaultManagement
   from conops.common import ACSMode

   # Create config (automatically adds default thresholds on first use)
   config = MissionConfig()

   # Override the auto-configured battery threshold
   config.fault_management.add_threshold(
       "battery_level",
       yellow=0.35,
       red=0.25,
       direction="below",
   )

Using with DITL Simulation
--------------------------

Pass the configuration to DITL for simulation:

.. code-block:: python

   from conops.ditl import DITL, QueueDITL
   from datetime import datetime, timedelta

   # Create or load configuration
   config = MissionConfig.from_json_file("config.json")

   # Set ephemeris on constraint (required at runtime)
   config.constraint.ephem = ephemeris

   # Run simulation
   ditl = DITL(
       config=config,
       ephem=ephemeris,
       begin=datetime(2025, 1, 1),
       end=datetime(2025, 1, 2),
   )
   ditl.calc()

   # Or use QueueDITL for target-driven simulation
   queue_ditl = QueueDITL(
       config=config,
       ephem=ephemeris,
       begin=datetime(2025, 1, 1),
       end=datetime(2025, 1, 2),
   )
   queue_ditl.run()

API Reference
-------------

For detailed API documentation, see:

* :class:`~conops.config.MissionConfig`
* :class:`~conops.config.AttitudeConstraintScope`
* :class:`~conops.config.SpacecraftBus`
* :class:`~conops.config.SolarPanelSet`
* :class:`~conops.config.SolarPanel`
* :class:`~conops.config.Payload`
* :class:`~conops.config.Instrument`
* :class:`~conops.config.Telescope`
* :class:`~conops.config.TelescopeConfig`
* :class:`~conops.config.TelescopeType`
* :class:`~conops.config.Battery`
* :class:`~conops.config.Constraint`
* :class:`~conops.config.GroundStationRegistry`
* :class:`~conops.config.GroundStation`
* :class:`~conops.config.OnboardRecorder`
* :class:`~conops.config.FaultManagement`
* :class:`~conops.config.AttitudeControlSystem`
* :class:`~conops.config.PowerDraw`
* :class:`~conops.config.DataGeneration`
* :class:`~conops.config.CommunicationsSystem`
* :class:`~conops.config.ObservationCategories`
* :class:`~conops.config.VisualizationConfig`

.. _power-positive-fault-safe-mode:

Power-positive fault safe mode
------------------------------

``AttitudeControlSystem.safe_mode_attitude`` optionally takes the same
:class:`~conops.config.activity_attitude.ActivityAttitude` used by scheduled
holds. ``None`` preserves the existing guidance. For fixed body-mounted panels,
``ActivityAttitude(kind="power_positive")`` selects a feasible fixed pose with
positive net generation at every sunlit sample through the remaining ephemeris,
including the configured bus and payload SAFE loads. Ecliptic-pole preference
uses ``SpacecraftBus.frame`` to orient the declared boresight; it does not assume
body +X. A fixed request is also supported, with its full hold and ingress
checked for attitude safety, without a promise of positive power.

The chosen whole-hold pose is retained rather than replaced by the legacy
per-step charging heuristic. If no sampled pose and ingress qualify,
:class:`~conops.simulation.safe_hold.SafeHoldUnavailableError` is raised explicitly;
there is no unverified fallback. Fault SAFE remains latched and normal commands
remain rejected. This differs from ``ScheduledActivity(safe_hold=True)``, whose
SAFE interval ends with the activity. The power-positive policy supports fixed
body-mounted arrays, uses the ephemeris sampling, and permits battery draw in
eclipse; see :doc:`planning` for the candidate search and margin settings.
