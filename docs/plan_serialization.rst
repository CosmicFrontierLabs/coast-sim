Plan Serialisation
==================

COASTSim can save an observation plan produced by a DITL run to a portable JSON file and
reload it later. :class:`~conops.targets.Plan` and :class:`~conops.targets.PlanEntry`
are directly serializable `Pydantic v2`_ models. A completed DITL run also attaches
executed attitude and orbit-state timelines, which :meth:`~conops.targets.Plan.save`
writes as sibling JSON files.

Overview
--------

The primary models are:

* :class:`~conops.targets.PlanEntry` — a spacecraft activity, such as an observation or ground-station tracking.
* :class:`~conops.targets.Plan` — the top-level plan, including its entries, file metadata,
  and optional execution timeseries.

The former :class:`~conops.targets.plan_schema.PlanSchema` and
:class:`~conops.targets.plan_schema.PlanEntrySchema` names remain as compatibility exports.
``PlanSchema.from_plan(plan)`` also remains available for callers that need it, but new code
should use ``Plan`` and ``PlanEntry`` directly.

Quick Start
-----------

**Save a plan after a DITL run**

The simplest approach is to call :meth:`~conops.targets.Plan.save` directly on the plan:

.. code-block:: python

   # `ditl` is a QueueDITL (or similar) instance that has already been run
   saved_path = ditl.plan.save("plan_20251201.json")
   print(f"Saved to {saved_path}")

``Plan`` exposes its file metadata before writing:

.. code-block:: python

  print(f"Saving {ditl.plan.num_entries} entries (version {ditl.plan.version})")
  ditl.plan.save("plan_20251201.json")

**Load it back**

:meth:`~conops.targets.Plan.load` is a class method on :class:`~conops.targets.Plan` that
returns a :class:`~conops.targets.Plan` with its serialized metadata and entries:

.. code-block:: python

  from conops.targets import Plan

  plan = Plan.load("plan_20251201.json")
  print(plan.version)          # plan-file revision (integer)
  print(plan.num_entries)      # number of plan entries
  print(plan.entries[0].name)  # first target name

Runtime-only configuration and ephemeris references are intentionally absent from
the JSON. :class:`~conops.ditl.ditl.DITL` restores them when the loaded plan is
passed to the constructor or assigned before :meth:`~conops.ditl.ditl.DITL.calc`:

.. code-block:: python

  ditl = DITL(config=config, ephem=ephem, plan=plan)
  ditl.calc()

:class:`~conops.ditl.ditl.DITL` commands every entry when its ``begin`` is reached:
science entries (``PPT``, ``AT``, ``TOO``) slew to the target and collect until ``end``;
ground-station tracking entries (``GSP``) slew onto the pass tracking profile, start the contact at
``contact_begin`` and end it at ``end``; charging entries (``CHARGE``) charge until ``end``.
Passes are predicted from the configured ground stations and matched to ``GSP`` entries by
station and contact window; passes not in the plan are skipped.  Entries
of any other type are logged and skipped. Booked pass windows that require no
spacecraft tracking are stored in ``ground_contacts`` and used for downlink
without adding activities to the spacecraft timeline.

Executing a plan saved by :class:`~conops.ditl.queue_ditl.QueueDITL` with the same
configuration and ephemeris reproduces that run's timeline.  To list where execution differed
from the plan:

.. code-block:: python

  for mismatch in ditl.validate_plan_matches_execution():
      print(mismatch)

Unlike :class:`~conops.ditl.queue_ditl.QueueDITL`, which raises when its own plan does not
match its execution, ``DITL`` returns the mismatches without raising.

The compatibility ``PlanSchema`` class can still load a plan when preserving that type is
important to existing callers:

.. code-block:: python

   from conops.targets import PlanSchema

   legacy_schema = PlanSchema.load("plan_20251201.json")

**Round-trip via model_validate**

.. code-block:: python

  plan = Plan.model_validate(ditl.plan, from_attributes=True)

JSON File Format
----------------

The JSON file contains a metadata envelope followed by the entry list.

.. code-block:: json

   {
     "version": 3,
     "coast_sim_version": "0.1.3",
     "created_at": "2025-12-01T00:00:00+00:00",
     "start": "2025-12-01T00:00:00+00:00",
     "end": "2025-12-01T23:59:00+00:00",
     "num_entries": 42,
     "attitude_timeseries_file": "plan_20251201_attitude_timeseries.json",
     "orbit_state_timeseries_file": "plan_20251201_orbit_state_timeseries.json",
     "roll_axis": "+X",
     "roll_convention": "right_handed_body_rotation",
     "roll_reference_axis": "+Z",
     "roll_reference": "projected_celestial_north",
     "metadata": {
       "ephemeris": {
         "source": "TLE",
         "norad_id": 25544
       }
     },
     "entries": [
       {
         "name": "TEST_001",
         "ra": 83.82,
         "dec": -5.39,
         "roll": 0.0,
         "begin": "2025-12-01T00:00:00+00:00",
         "end": "2025-12-01T00:16:40+00:00",
         "merit": 95.0,
         "slewtime": 120,
         "insaa": 0,
         "obsid": 1001,
         "obstype": "AT",
         "slewdist": 10.3,
         "ss_min": 300.0,
         "ss_max": 1000000.0,
         "exptime": 880,
         "exporig": 1000,
         "isat": false,
         "done": true,
         "exposure": 880
       },
       {
         "name": "SGS_PASS",
         "ra": 120.0,
         "dec": 45.0,
         "roll": 0.0,
         "begin": "2025-12-01T00:18:00+00:00",
         "end": "2025-12-01T00:28:00+00:00",
         "merit": 101.0,
         "slewtime": 120,
         "insaa": 0,
         "obsid": 65535,
         "obstype": "GSP",
         "slewdist": 5.2,
         "ss_min": 45.0,
         "ss_max": 180.0,
         "exptime": 480,
         "exporig": 600,
         "isat": false,
         "done": true,
         "exposure": 480,
         "station": "SGS",
         "contact_begin": "2025-12-01T00:20:00+00:00",
         "contact_end": "2025-12-01T00:28:00+00:00",
         "track_start_ra": 120.0,
         "track_start_dec": 45.0,
         "track_end_ra": 231.67,
         "track_end_dec": -0.38
       }
     ]
   }

Metadata Fields
~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 20 15 65

   * - Field
     - Type
     - Description
   * - ``version``
     - int
     - Integer plan-file revision counter.  Starts at 0 and is incremented
       automatically each time a new plan is saved to the same directory for
       the same time window (see :ref:`auto-versioning` below).
   * - ``coast_sim_version``
     - string
     - COASTSim package version that produced the file (e.g. ``"0.1.3"``).
   * - ``created_at``
     - string
     - ISO-8601 UTC timestamp of when the :class:`~conops.targets.Plan` instance was created
       (not updated by :meth:`~conops.targets.Plan.save`).
   * - ``start``
     - string
     - ISO-8601 UTC timestamp of the first entry's ``begin`` time
       (``"1970-01-01T00:00:00+00:00"`` if the plan is empty).
   * - ``end``
     - string
     - ISO-8601 UTC timestamp of the last entry's ``end`` time
       (``"1970-01-01T00:00:00+00:00"`` if the plan is empty).
   * - ``num_entries``
     - int
     - Total number of entries in the file.
   * - ``ground_contacts``
     - array | null
     - Booked passes that require no spacecraft tracking, as
       ``[begin_unix_seconds, end_unix_seconds, station_code]`` rows. An empty
       array reserves no station time. If absent, bookings are predicted from
       the configuration. Saved bookings are replayed without a new scheduling draw.
   * - ``attitude_timeseries_file``
     - string | null
     - Filename (no path) of the sibling attitude-timeseries JSON file written alongside
       this plan, or ``null`` / absent when no timeseries was exported.
       See :ref:`attitude-timeseries` for the file format.
   * - ``orbit_state_timeseries_file``
     - string | null
     - Filename (no path) of the sibling GCRS orbit-state JSON file written alongside this
       plan, or ``null`` / absent when no orbit state was exported.
       See :ref:`orbit-state-timeseries` for the file format.
   * - ``roll_axis`` / ``roll_convention``
     - string
     - By default, plan roll is a right-handed physical spacecraft rotation about
       body ``+X``. A mounted science instrument overrides this per entry in
       ``target_attitude.pointing``.
   * - ``roll_reference_axis`` / ``roll_reference``
     - string
     - At zero roll, body ``+Z`` aligns with celestial north projected into the
       plane normal to the boresight. At a celestial pole, where that projection
       is undefined, COAST uses the analytical continuation of its RA/Dec Euler
       sequence.
   * - ``metadata``
     - object | null
     - Optional producer provenance. COASTSim reserves the ``ephemeris`` object for typed
       ephemeris details; callers may add their own JSON-compatible metadata keys.

Initialization State
~~~~~~~~~~~~~~~~~~~~

``metadata.ephemeris.initialization_state`` provides a single Cartesian state
for initializing an external simulation before plan execution. The block
includes an explicit UTC epoch, ``GCRS`` frame, Earth-center origin, position
in meters, velocity in meters per second, and the propagator, gravity model,
and SGP4 operation mode reported by the source ``TLEEphemeris``. Callers
cannot override those provenance fields. Producers should generate a dedicated
ephemeris sample at the requested initialization epoch instead of
extrapolating plan-start orbital elements.

Entry Fields
~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 20 15 65

   * - Field
     - Type
     - Description
   * - ``name``
     - string
     - Human-readable target name (e.g. ``"Crab Nebula"``).
   * - ``ra``
     - float
     - Science-target right ascension in degrees (J2000). For a mounted telescope,
       this is the instrument ``+X`` line of sight rather than spacecraft body ``+X``.
   * - ``dec``
     - float
     - Declination in degrees (J2000).
   * - ``roll``
     - float
     - Right-handed roll in degrees (``-1`` = unset). This is about spacecraft body
       ``+X`` for legacy/default pointing, or about the selected instrument ``+X``
       science boresight when ``instrument_name`` identifies a mounted telescope.
   * - ``instrument_name``
     - string | null
     - Telescope whose frame defines ``ra``, ``dec``, and ``roll``. Omitted for
       legacy body-``+X`` targets.
   * - ``spacecraft_attitude``
     - array[float, float, float] | null
     - Physical spacecraft body-``+X`` RA, Dec, and roll derived for a mounted
       science instrument. Omitted when it is identical to ``ra``/``dec``/``roll``.
   * - ``begin``
     - string
     - Start of the observation window (ISO-8601 UTC).
   * - ``end``
     - string
     - End of the observation window (ISO-8601 UTC).
   * - ``merit``
     - float
     - Scheduler merit/priority figure of merit.
   * - ``slewtime``
     - int
     - Slew duration in seconds.
   * - ``insaa``
     - int
     - Time spent in the South Atlantic Anomaly during the window (seconds).
   * - ``obsid``
     - int
     - Numeric observation identifier.
   * - ``obstype``
     - string
     - Observation type. Valid values: ``"AT"`` (Astronomical Target), ``"PPT"`` (Preprogrammed Target),
       ``"TOO"`` (Target of Opportunity), ``"SAFE"`` (Safe mode pointing), ``"CHARGE"`` (Emergency charging),
       ``"GSP"`` (Ground Station Pass).
   * - ``slewdist``
     - float
     - Angular slew distance in degrees.
   * - ``great_circle_deg``
     - float, optional
     - Great-circle angle between the pointings the slew joins, in degrees. Omitted where it
       was not recorded, and read as unknown from a file that omits it.
   * - ``ss_min``
     - float
     - Minimum Sun-spacecraft separation angle encountered (degrees).
   * - ``ss_max``
     - float
     - Maximum Sun-spacecraft separation angle encountered (degrees).
   * - ``exptime``
     - int
     - Exposure time in seconds (may be shorter than original if interrupted).
   * - ``exporig``
     - int
     - Originally requested exposure time in seconds.
   * - ``isat``
     - bool
     - ``true`` if the detector was saturated during the exposure.
   * - ``done``
     - bool
     - ``true`` if the observation completed successfully.
   * - ``exposure``
     - int
     - Net science exposure time in seconds. For ``AT``/``PPT``/``TOO`` entries:
       ``collection_end - collection_begin - insaa`` when collection bounds
       are present, otherwise ``end - begin - slewtime - insaa``.
       Collection bounds are optional ISO-8601 UTC timestamps; task ``end``
       still includes cleanup and handoff time. For ``GSP`` entries: the actual downlink
       contact duration, computed as ``contact_end − max(contact_begin, begin)``.
   * - ``station``
     - string | null
     - Ground station code for ``GSP`` (Ground Station Pass) entries. Only present for
       ``obstype="GSP"``. Identifies which station is used for the commanded pass.
   * - ``contact_begin``
     - string | null
     - ISO-8601 UTC timestamp of when the ground station contact window begins. Only present
       for ``obstype="GSP"``. This is the actual pass start time; ``begin`` is the reservation
       time (which may include slew preparation).
   * - ``contact_end``
     - string | null
     - ISO-8601 UTC timestamp of when the ground station contact window ends. Only present
       for ``obstype="GSP"``. Typically matches ``end``.
   * - ``track_start_ra``
     - float | null
     - Ground-station tracking right ascension at ``contact_begin`` in degrees. Only present
       for ``obstype="GSP"``. For GSP entries, ``ra`` uses the same pass-start convention.
   * - ``track_start_dec``
     - float | null
     - Ground-station tracking declination at ``contact_begin`` in degrees. Only present
       for ``obstype="GSP"``. For GSP entries, ``dec`` uses the same pass-start convention.
   * - ``track_start_roll``
     - float | null
     - Ground-station tracking roll at ``contact_begin`` in degrees. Only present
       for ``obstype="GSP"``. For GSP entries, ``roll`` uses the same pass-start convention.
   * - ``track_end_ra``
     - float | null
     - Ground-station tracking right ascension used by ACS at pass end, in degrees. This is
       derived from the final tracking sample and matches ``Pass.attitude_at(contact_end)``. Only
       present for ``obstype="GSP"``. Use this with ``track_end_dec`` when inspecting slews
       after a pass.
   * - ``track_end_dec``
     - float | null
     - Ground-station tracking declination used by ACS at pass end, in degrees. This is
       derived from the final tracking sample and matches ``Pass.attitude_at(contact_end)``. Only
       present for ``obstype="GSP"``. Use this with ``track_end_ra`` when inspecting slews
       after a pass.
   * - ``track_end_roll``
     - float | null
     - Ground-station tracking roll used by ACS at pass end, in degrees. This is derived
       from the final tracking sample and matches ``Pass.attitude_at(contact_end)``.
   * - ``station_lat_deg`` / ``station_lon_deg`` / ``station_alt_m``
     - float | null
     - Ground-station geodetic latitude and longitude in degrees, and altitude in metres.
       Present for exported ``GSP`` entries when the station definition provides them.
   * - ``target_attitude``
     - object | null
     - Commanded fixed target attitude for ``AT``, ``PPT``, and ``TOO`` entries. It contains
       a GCRS-to-COAST-body quaternion in ``wxyz`` order and the RA/Dec/roll inputs used to
       generate it. The rotation records ``quaternion_product: "hamilton"`` and
       ``vector_action: "q_v_q_conjugate"`` explicitly: an inertial vector ``v`` is
       transformed into body coordinates as ``q * v * conjugate(q)``. Consumers using
       ``conjugate(q) * v * q`` must conjugate the exported quaternion. It is ``null`` for
       dynamically tracked entries such as ``GSP``. The pointing metadata records
       ``roll_convention: "right_handed_body_rotation"``. For mounted instruments it
       also records ``instrument_name``, ``boresight_body``, and
       ``roll_reference_body``.

Ground Station Pass (GSP) Entries
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Ground station pass entries (``obstype="GSP"``) represent spacecraft tracking activities
with ground stations. Unlike science observations, these entries capture the reservation
and execution of data downlink passes.

**Key characteristics of GSP entries:**

* **Automatic creation**: Created by :class:`~conops.ditl.queue_ditl.QueueDITL` when the
  spacecraft enters a ground station visibility window.
* **Pass reservation**: The ``begin`` time marks when the spacecraft reserves the window
  (potentially including slew preparation), while ``contact_begin`` marks the actual start
  of the ground station contact.
* **Metadata fields**: The ``station``, ``contact_begin``, and ``contact_end`` fields are
  only present for GSP entries (``null`` or omitted for other observation types).
* **Tracking attitude**: GSP entries track the ground station through the contact. The
  generic ``ra``, ``dec``, and ``roll`` fields are the pass-start attitude, matching
  ``track_start_ra``, ``track_start_dec``, and ``track_start_roll``. Use ``track_end_ra``,
  ``track_end_dec``, and ``track_end_roll`` to inspect the spacecraft attitude at the end
  of the pass. The end fields are derived from the final tracking sample, matching ACS
  ``Pass.attitude_at(contact_end)`` behavior.
* **Deconfliction**: When multiple ground stations are visible simultaneously, COASTSim
  automatically selects the pass with the highest expected data volume (downlink rate × duration).
  Dropped overlapping opportunities are logged but not exported to the plan.
* **Visualization**: GSP entries are excluded from the science observation bands in
  :func:`~conops.visualization.mpl.ditl_timeline.plot_ditl_timeline` and
  :func:`~conops.visualization.plotly.ditl_timeline.plot_ditl_timeline`.
  Ground station passes are still shown in the timeline's dedicated "Ground Contact" row.
* **Safe mode**: No GSP entries are created when the spacecraft is in SAFE mode.

**Example GSP entry:**

.. code-block:: json

   {
     "name": "TRO_PASS",
     "obstype": "GSP",
     "station": "TRO",
     "begin": "2025-12-01T12:00:00+00:00",
     "contact_begin": "2025-12-01T12:02:00+00:00",
     "contact_end": "2025-12-01T12:12:00+00:00",
     "end": "2025-12-01T12:12:00+00:00",
     "track_start_ra": 120.0,
     "track_start_dec": 45.0,
     "track_start_roll": 12.4,
     "track_end_ra": 231.67,
     "track_end_dec": -0.38,
     "track_end_roll": 18.2,
     "slewtime": 120,
     "exptime": 600,
     "obsid": 65535
   }

In this example, the spacecraft begins reserving the pass window at 12:00:00 (``begin``),
uses 2 minutes for slew preparation (``slewtime``), and the actual ground station contact
runs from 12:02:00 to 12:12:00 (``contact_begin`` to ``contact_end``).

Plan Provenance
~~~~~~~~~~~~~~~

Use :func:`~conops.targets.attach_tle_plan_metadata` to store the TLE provenance used to
create a plan. The helper records the source, TLE filename and lines, epoch, NORAD ID, and
TLE mean elements under the plan's ``metadata.ephemeris`` object.

Use :func:`~conops.targets.attach_osculating_elements_metadata` separately to record
instantaneous osculating elements derived from the propagated GCRS position and velocity.
The requested epoch must match exactly one ephemeris timestamp. Both helpers preserve
metadata keys already present. :class:`~conops.ditl.ditl.DITL` and
:class:`~conops.ditl.queue_ditl.QueueDITL` call this helper automatically at the
simulation start epoch when attaching the orbit-state timeseries.

Orbit-state attachment also records ``metadata.ephemeris.earth_orientation``
provenance for the exact JPL EOP2 text loaded by rust-ephem's UT1 and
polar-motion providers. Each provider reports availability, source URL,
SHA-256, download/cache source, and whether stale-cache fallback was used.
Unused or unavailable providers remain explicit with ``available: false``.

rust-ephem refreshes its cached EOP2 file once it is a day old, and a refreshed
file moves ground-station positions in the inertial frame very slightly. To
repeat a run exactly on a later day, such as replaying a recorded plan, keep the
file the run loaded and point rust-ephem at it before the first ephemeris is
built:

.. code-block:: bash

   # A directory holding the run's copy of latest_eop2.short, never refreshed.
   export RUST_EPHEM_EOP_CACHE=/path/to/run/eop2
   export RUST_EPHEM_EOP_CACHE_TTL=3153600000

The recorded SHA-256 then confirms that the replay loaded the same file.

.. code-block:: python

   from conops.targets import attach_tle_plan_metadata

   # tle_record is the rust_ephem.TLERecord used to build the ephemeris.
   attach_tle_plan_metadata(
       ditl.plan,
       tle_record,
       tle_file="examples/example.tle",
   )
   ditl.plan.save("plan_20251201.json")

The resulting ``metadata.ephemeris`` object keeps the two element sets distinct:
``tle_mean_elements`` is associated with the TLE epoch, while ``osculating_elements``
includes the selected state epoch, ``frame: "GCRS"``, ``origin: "Earth center"``, and
the gravitational parameter used for the conversion. Element angles are normalized to
``[0, 360)`` degrees.

rust-ephem owns the Cartesian-state conversion and selection of the central-body
gravitational parameter; its current default is the WGS-72 Earth value used by SGP4.
Coast does not select or implement a gravity model. It serializes the exact value returned
by rust-ephem as ``GravitationalParameter_m3_s2`` so consumers can reproduce the
conversion.

For validation and programmatic construction, use
:class:`~conops.targets.PlanMetadata` and :class:`~conops.targets.EphemerisMetadata`.
``Plan.metadata`` itself remains a JSON-compatible dictionary so that mission tools can add
producer-specific provenance alongside the typed ``ephemeris`` object.

.. _auto-versioning:

Auto-versioning
~~~~~~~~~~~~~~~

When ``path`` is a directory (or ends with ``/``), :meth:`~conops.targets.Plan.save`
scans the directory for existing files matching
``plan_<start>_<end>_v<N>.json`` and sets ``version`` to ``max(N) + 1``
(or ``0`` if no matching files exist).  Saving to an explicit file path
leaves ``version`` unchanged.

.. _attitude-timeseries:

Attitude Timeseries
~~~~~~~~~~~~~~~~~~~

Both :class:`~conops.ditl.ditl.DITL` and :class:`~conops.ditl.queue_ditl.QueueDITL`
automatically attach the executed spacecraft attitude timeline to the plan at the end of
``calc()``/``run()``.  When the plan is then saved, this timeseries is written to a sibling
JSON file alongside the main plan file.

**File naming**: the sibling file is placed in the same directory as the plan and named
``<plan_stem>_attitude_timeseries.json``.  For example, if the plan is saved as
``plan_20251201T000000Z_20251201T235900Z_v3.json`` the attitude file is
``plan_20251201T000000Z_20251201T235900Z_v3_attitude_timeseries.json``.

The plan file records the sibling filename in the ``attitude_timeseries_file`` metadata
field so that consumers can locate it without scanning the directory.

**Attitude Timeseries File Format**

.. code-block:: json

   {
     "version": 0,
     "coast_sim_version": "0.6.1",
     "created_at": "2025-12-01T00:00:00+00:00",
     "plan_file": "plan_20251201T000000Z_20251201T235900Z_v3.json",
     "plan_version": 3,
     "plan_start": "2025-12-01T00:00:00+00:00",
     "plan_end": "2025-12-01T23:59:00+00:00",
     "frame": "GCRS",
     "body_frame": "COAST_BODY",
     "roll_axis": "+X",
     "roll_convention": "right_handed_body_rotation",
     "roll_reference_axis": "+Z",
     "roll_reference": "projected_celestial_north",
     "representation": "quaternion",
     "direction": "inertial_to_body",
     "order": "wxyz",
     "quaternion_product": "hamilton",
     "vector_action": "q_v_q_conjugate",
     "num_samples": 2,
     "samples": [
       {
         "utime": 1748736000.0,
         "timestamp": "2025-12-01T00:00:00+00:00",
         "ra": 83.82,
         "dec": -5.39,
         "roll": 0.0,
         "mode": "SCIENCE",
         "obsid": 1001,
         "quat_w": 0.9998,
         "quat_x": 0.0050,
         "quat_y": -0.0120,
         "quat_z": 0.0150
       },
       {
         "utime": 1748736060.0,
         "timestamp": "2025-12-01T00:01:00+00:00",
         "ra": 83.82,
         "dec": -5.39,
         "roll": 0.0,
         "mode": "SCIENCE",
         "obsid": 1001,
         "quat_w": 0.9998,
         "quat_x": 0.0051,
         "quat_y": -0.0121,
         "quat_z": 0.0151
       }
     ]
   }

**Attitude Timeseries Metadata Fields**

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Field
     - Type
     - Description
   * - ``version``
     - int
     - Schema format version (currently always ``0``).
   * - ``coast_sim_version``
     - string
     - COASTSim package version that produced the file.
   * - ``created_at``
     - string
     - ISO-8601 UTC timestamp of when the file was created.
   * - ``plan_file``
     - string | null
     - Filename of the associated plan JSON file.
   * - ``plan_version``
     - int | null
     - ``version`` value of the associated plan.
   * - ``plan_start``
     - string | null
     - ISO-8601 UTC timestamp matching the plan's ``start`` field.
   * - ``plan_end``
     - string | null
     - ISO-8601 UTC timestamp matching the plan's ``end`` field.
   * - ``frame`` / ``body_frame``
     - string
     - Source and destination frames for every sample quaternion: ``GCRS`` and
       ``COAST_BODY``.
   * - ``roll_axis`` / ``roll_convention``
     - string
     - Roll is a right-handed physical body rotation about ``+X``. At zero
       RA/Dec, ``+90`` degrees places body ``+Y`` along inertial ``+Z``.
   * - ``roll_reference_axis`` / ``roll_reference``
     - string
     - At zero roll, body ``+Z`` aligns with projected celestial north. The
       celestial-pole fallback follows the same RA/Dec Euler sequence as the
       exported quaternion.
   * - ``representation`` / ``direction`` / ``order``
     - string
     - Every sample uses an ``inertial_to_body`` quaternion in ``wxyz`` component order.
   * - ``quaternion_product`` / ``vector_action``
     - string
     - Every sample uses the Hamilton product and transforms inertial vectors into body
       coordinates as ``q * v * conjugate(q)``.
   * - ``num_samples``
     - int
     - Number of attitude samples in ``samples``.

**Attitude Sample Fields**

Each element of ``samples`` is an :class:`~conops.targets.plan_schema.AttitudeSampleSchema`:

.. list-table::
   :header-rows: 1
   :widths: 15 15 70

   * - Field
     - Type
     - Description
   * - ``utime``
     - float
     - Unix timestamp (seconds since epoch, UTC).
   * - ``timestamp``
     - string
     - ISO-8601 UTC timestamp — human-readable form of ``utime``.
   * - ``ra``
     - float | null
     - Right ascension of the spacecraft boresight in degrees (J2000).
   * - ``dec``
     - float | null
     - Declination of the spacecraft boresight in degrees (J2000).
   * - ``roll``
     - float | null
     - Right-handed physical spacecraft rotation about body ``+X``, in degrees.
   * - ``mode``
     - string | null
     - ACS mode name at this sample (e.g. ``"SCIENCE"``, ``"SLEWING"``, ``"PASS"``).
   * - ``obsid``
     - int | null
     - Observation ID active at this sample.
   * - ``quat_w``
     - float | null
     - Spacecraft attitude quaternion W component.
   * - ``quat_x``
     - float | null
     - Spacecraft attitude quaternion X component.
   * - ``quat_y``
     - float | null
     - Spacecraft attitude quaternion Y component.
   * - ``quat_z``
     - float | null
     - Spacecraft attitude quaternion Z component.

**Loading the Attitude Timeseries**

.. code-block:: python

   from conops.targets import AttitudeTimeseriesSchema, Plan
   from pathlib import Path

   plan = Plan.load("plan_20251201T000000Z_20251201T235900Z_v3.json")

   if plan.attitude_timeseries_file:
       plan_dir = Path("plan_20251201T000000Z_20251201T235900Z_v3.json").parent
       timeseries_path = plan_dir / plan.attitude_timeseries_file
       raw = __import__("json").loads(timeseries_path.read_text())
       timeseries = AttitudeTimeseriesSchema.model_validate(raw)
       print(f"Loaded {timeseries.num_samples} attitude samples")

.. _orbit-state-timeseries:

Orbit-State Timeseries
~~~~~~~~~~~~~~~~~~~~~~

When the ephemeris provides GCRS position and velocity samples, completed
:class:`~conops.ditl.ditl.DITL` and :class:`~conops.ditl.queue_ditl.QueueDITL` runs attach an
orbit-state timeline to the plan. :meth:`~conops.targets.Plan.save` writes it beside the plan
as ``<plan_stem>_orbit_state_timeseries.json`` and stores that basename in
``orbit_state_timeseries_file``.

The file has the same common metadata fields as the attitude sidecar (``version``,
``coast_sim_version``, ``created_at``, ``plan_file``, ``plan_version``, ``plan_start``,
``plan_end``, and ``num_samples``). It also declares its coordinate conventions:
``frame`` is ``"GCRS"``, ``origin`` is ``"Earth center"``, positions are in kilometres, and
velocities are in kilometres per second. Each sample contains:

.. code-block:: json

   {
     "utime": 1748736000.0,
     "timestamp": "2025-12-01T00:00:00+00:00",
     "position_km": [6524.834, 6862.875, 6448.296],
     "velocity_km_s": [4.902, 5.533, -1.976]
   }

Load the sidecar through :class:`~conops.targets.OrbitStateTimeseriesSchema`:

.. code-block:: python

   import json
   from pathlib import Path

   from conops.targets import OrbitStateTimeseriesSchema, Plan

   plan_path = Path("plan_20251201T000000Z_20251201T235900Z_v3.json")
   plan = Plan.load(plan_path)
   if plan.orbit_state_timeseries_file:
       raw = json.loads(
           (plan_path.parent / plan.orbit_state_timeseries_file).read_text()
       )
       orbit_states = OrbitStateTimeseriesSchema.model_validate(raw)
       print(f"Loaded {orbit_states.num_samples} orbit-state samples")

Programs
--------

A :class:`~conops.targets.Program` is what a run schedules, as a ``Plan`` is what a run
executed: one JSON file holding the request pool, the Targets of Opportunity with their
triggers, the scheduled activities and the observation groups, written for a window.

* ``requests``: the requests, each a :class:`~conops.targets.Pointing` or a
  :class:`~conops.targets.MovingPointing`, read back as its own class by its ``kind``.
  :meth:`~conops.targets.Program.save` writes a request without its execution fields
  (:attr:`~conops.targets.PlanEntry.EXECUTION_FIELDS`: ``begin``, ``end``, ``slewtime``,
  ``roll``, ``done`` and the rest a run fills in), so a request written is the request,
  not a run's state; a moving target's track is written when it was given or looked up
  before the save, and a body's with no track is looked up at the run.
* ``toos``: :class:`~conops.targets.TOORequest` records, each any request plus its
  ``submit_time``, ``deadline`` and whether it may ``interrupt``; the flat fields a ToO
  was once given still build a plain pointing. The ``executed`` flag is run state and is
  not written.
* ``activities``: the :class:`~conops.targets.ScheduledActivity` records;
  :func:`~conops.targets.periodic_activities` remains the way to build a series.
* ``observation_groups``: the :class:`~conops.config.ObservationGroups`; a group names
  request obsids and belongs to the program, and :meth:`~conops.targets.Program.bind`
  gives them to the configuration, where a run reads them.
* ``begin`` and ``end``: the window the program is written for; every time in the file is
  absolute (ISO-8601 on disk, Unix seconds in memory, as ``Plan`` writes them).
* ``version``, ``coast_sim_version``, ``created_at``, ``name``, ``description`` and the
  roll convention fields, as ``Plan`` has them.

.. code-block:: python

   from conops import create_ditl
   from conops.targets import Program

   program = Program(begin=begin, end=end, requests=requests, toos=toos,
                     activities=activities, observation_groups=groups)
   program.save("program.json")

   loaded = Program.load("program.json")
   ditl = create_ditl(config, program=loaded)   # binds, queues, submits the ToOs

``create_ditl(config, program=...)`` takes the place of ``targets=`` and ``activities=``
and registers the ToOs itself; a planned run refuses a program with ToOs, since a plan
cannot take them. ``QueueDITL.submit_too`` and ``RollingHorizonDITL.submit_too`` accept
a ``TOORequest`` as well as the flat fields.

Typed entries
~~~~~~~~~~~~~

Every entry carries a ``kind``: ``entry`` for a plain :class:`~conops.targets.PlanEntry`,
``pointing`` and ``moving_pointing`` for the request classes. ``Plan.load``,
``Program.load`` and ``TargetList`` read each entry as the class its ``kind`` names, so a
plan saved after a run reloads with its entries' classes and their request fields
(``visit_windows``, ``sequence``, ``earliest_start``, ``deadline``, ``roll_offset_deg``,
``protect_opening``, ``visits``, a moving target's ``body``), as a plan used as a start
plan needs. A plan file written before entries carried a ``kind`` holds plain entries.
A plan's ``start`` and ``end`` are taken from its scheduled entries; a request that was
never scheduled, with no ``begin`` or ``end``, does not set them.

Backward Compatibility
----------------------

:meth:`~conops.targets.Plan.save` creates any missing parent directories
automatically, so you can pass a nested path without creating it first.

:meth:`~conops.targets.Plan.load` accepts files written by older versions of
COASTSim. Fields not present in the file (e.g. ``created_at``,
``num_entries``) are filled with schema defaults; ``num_entries`` is always recomputed from
the actual entry list after loading.  Legacy files that store ``start``, ``end``, ``begin``,
or ``end`` as numeric Unix timestamps (float/int) are accepted and converted to
:class:`~datetime.datetime` objects internally — only the on-disk format changed to ISO-8601.
Legacy files that stored ``version`` as a semantic-version string (e.g. ``"0.1.3"``) are
coerced to ``0``.  Legacy files must already use the field names documented above (including
``exporig``); there is currently no automatic renaming or aliasing of deprecated keys.

The ``from_attributes=True`` model configuration means the schema can also validate against
any object that exposes the expected attributes, not just plain dicts.

API Reference
-------------

.. automethod:: conops.targets.plan.Plan.save

.. automethod:: conops.targets.plan.Plan.load

.. autoclass:: conops.targets.plan_schema.PlanEntrySchema
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: conops.targets.plan_schema.PlanSchema
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: conops.targets.plan_schema.AttitudeTimeseriesSchema
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: conops.targets.plan_schema.AttitudeSampleSchema
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: conops.targets.plan_schema.OrbitStateTimeseriesSchema
  :members:
  :undoc-members:
  :show-inheritance:

.. autoclass:: conops.targets.plan_schema.OrbitStateSampleSchema
  :members:
  :undoc-members:
  :show-inheritance:

.. _Pydantic v2: https://docs.pydantic.dev/latest/
