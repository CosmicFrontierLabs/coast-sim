Offline Planning
================

Overview
--------

COASTSim runs a scheduler in one of three ways:

* **Dispatch** (closed loop): :class:`~conops.ditl.queue_ditl.QueueDITL` asks a
  target queue for the next target each time the spacecraft is free. This is the
  default way to simulate a queue-scheduled mission.
* **Planning** (open loop): a scheduler builds a whole
  :class:`~conops.targets.Plan` up front, and :class:`~conops.ditl.ditl.DITL`
  executes it.
* **Rolling-horizon replanning** (closed loop):
  :class:`~conops.ditl.rolling_ditl.RollingHorizonDITL` follows a plan and rebuilds
  it from the spacecraft's actual state as time passes, as a ground-planned mission
  does. See `Rolling-horizon replanning`_.

Over runs of days to months, a long-range allocator can decide on which day each
request is observed, and dispatch or rolling replanning follow it (see
`Long-range allocation`_).

A mission configuration's ``scheduler`` section selects the mode and scheduler, and
:func:`~conops.ditl.create_ditl` builds the matching simulation (see
:doc:`configuration`). The classes below can also be used directly.

:class:`~conops.schedulers.PriorityScheduler` is the planning engine. It reserves
ground contacts first, then takes requests in priority order and places each
snapshot in the earliest slot that still fits, without moving anything already
placed. It is fast and deterministic, and its plans are traceable to the priority
order. Because placements are never revisited, an early placement can block a
better packing. :class:`~conops.schedulers.LocalSearchScheduler` starts from its plan
and improves it (see `Improving plans by local search`_), and
:class:`~conops.schedulers.CpSatScheduler` optimizes it with a constraint solver (see
`Optimizing plans with CP-SAT`_).

Runtime records and reporting
-----------------------------

Attitude states and trajectories, finite solar-array drive states, and category,
group and visit summaries are Pydantic models. Construct them with named fields.
Use ``model_copy(update={...})`` to derive another record and ``model_dump()``
to inspect its fields. Physical snapshots and report rows are frozen; attempts
to assign their fields raise Pydantic's ``ValidationError``. Existing physical
checks also run during model validation.

For example, reporting rows can be exported as JSON-compatible dictionaries::

    categories = [row.model_dump(mode="json")
                  for row in simulation.summary_by_category()]
    visits = [row.model_dump(mode="json")
              for row in simulation.visit_table(per_window=True)]

Taking or copying a record does not advance its executor or solar-array drive.

Building and executing a plan
-----------------------------

.. code-block:: python

   from datetime import datetime, timedelta, timezone

   from rust_ephem import TLEEphemeris

   from conops import DITL, MissionConfig, PriorityScheduler
   from conops.targets import Pointing

   begin = datetime(2025, 11, 1, tzinfo=timezone.utc)
   end = begin + timedelta(days=1)
   config = MissionConfig.from_json_file("examples/example_config.json")
   config.constraint.ephem = TLEEphemeris(
       tle="examples/example.tle", begin=begin, end=end, step_size=60
   )

   targets = []
   for obsid, (ra, dec, merit) in enumerate([(105, 10, 90), (30, 40, 60)], 10000):
       target = Pointing(
           config=config, obsid=obsid, ra=ra, dec=dec, merit=merit,
           ss_min=300, ss_max=1200,
       )
       target.exptime = 2400  # split into snapshots of up to ss_max
       targets.append(target)

   scheduler = PriorityScheduler(config, targets, begin, end)
   plan = scheduler.schedule()
   print(f"{len(plan)} entries; unplaced: {[t.obsid for t in scheduler.unplaced]}")

   ditl = DITL(config=config, plan=plan, begin=begin, end=end)
   ditl.step_size = scheduler.ctx.step_size
   ditl.calc()
   assert ditl.validate_plan_matches_execution() == []

Set ``config.constraint.science_in_eclipse=False`` to restrict observations to
sunlit windows, with an optional ``science_in_eclipse`` override per observation
category. Dispatch, priority, local-search and CP-SAT plans share this policy,
including rolling ToOs and whole sequence visits. Natural and injected eclipses
both apply. A stored plan that conflicts with the current policy must be rebuilt
before execution. See the science-in-eclipse policy in :doc:`configuration`.

A target's ``earliest_start`` and ``deadline`` (Unix seconds, a datetime or an
ISO-8601 string) limit when its science collection may begin.

The requests, the Targets of Opportunity, the scheduled activities and the observation
groups a run schedules can be kept together in one file as a
:class:`~conops.targets.Program` and given to ``create_ditl`` as ``program=`` (see
:doc:`plan_serialization`).

Factory-created dispatch runs copy the requests' observation histories and the
program's ToO wrappers. Execution updates the run's copies, preserving any
pre-existing history and leaving the supplied program's visit progress and ToO
execution flags unchanged. The same program can therefore be dispatched again
or saved and loaded without inheriting the previous run's completion state.

A target observed at set times is one request with ``visit_windows``: a list of
:class:`~conops.targets.VisitWindow`, each the earliest and latest time one
visit's collection may begin, in time order and not overlapping; a target with
windows does not also set ``earliest_start`` or ``deadline``, which bound any
snapshot's start where a window bounds one whole visit's. The target is visited
once per window, in order, each visit whole: one snapshot of ``ss_max``
seconds for a plain pointing (its ``ss_min`` is set to match), or one visit of its
sequence. Its exposure is its visits' science unless given. The helpers
:func:`~conops.targets.visit_windows` (windows opening at given times, each for a
slack) and :func:`~conops.targets.cadence_windows` (a fixed first epoch, an
interval and a count) build the list, so a star visited at log-spaced times and a
field revisited every six hours are each one request. The planners place each
visit within its window and skip a window no placement can meet; local search and
CP-SAT keep every visit in its window; dispatch selects the target only while an
unvisited window is open, and a window still to open counts as a request opening
for the look-ahead described under dispatch. A plan entry's ``visit`` says which
window it observes in, and the target records the windows its visits have
collected in, each visit credited to its entry's window, so a visit that runs past
the next window's start is still its own window's and windows need be spaced only
so that each visit can begin within its own.

A target that moves across the sky, a Solar System body, is a
:class:`~conops.targets.MovingPointing`: a pointing whose ``track`` is its position
at a series of times (:class:`~conops.targets.TrackPoint`, built with
:func:`~conops.targets.track_from_table` from a table of times, right ascensions and
declinations), interpolated between them, or whose ``body`` names a Solar System
body by name or NAIF id: its track is then looked up over the ephemeris through
rust_ephem, from JPL Horizons by default or from a SPICE kernel (``spice_kernel``,
``use_horizons=False``), when its visibility is first computed, and the looked-up
track travels with the pointing from then on. A program bound with
``refresh_tracks`` looks each body's track up again and keeps the track given where
the lookup fails, so a pasted track stands in when the service is down or refuses
the body; the tracks looked up are saved with the program. Its visibility is
computed along the track. Dispatch and the planners alike point it where the slew
to it ends: the slew is timed to its position at the start and then to the position
at that slew's end, and a planned entry carries that position, where the executor
takes up the track.
While it is observed the attitude follows the track at its rate, as a ground
contact's profile is followed, and comes to rest when the observation ends; the ACS
reports ``SCIENCE`` throughout, the plan validator expects the track's position at
each sample, and the planners' battery ledger counts the attitude along the track.
``Pointing.visibility_in(begin, end)`` returns the windows within one interval
without storing them, evaluating only the ephemeris samples inside it plus one
sample of halo on each side; the result equals the whole-ephemeris windows
clipped to the interval. Bounds accept UTC datetimes, ISO strings or Unix seconds.
Plan entries record the position at the slew's end and the track itself, which a
plan replay without the track observes as a fixed pointing.

The priority planner reserves the tracking endpoint and braking time before
planning the next slew. Sequence steps without coordinates follow the target's
track; steps with explicit coordinates observe a fixed reference.
``SequentialScheduler`` (and its ``DumbScheduler`` alias) rejects moving targets;
use ``PriorityScheduler`` or ``QueueDITL`` for these observations.

The planner's visibility prefilter evaluates positions along the track, rather
than treating the request's initial coordinates as a fixed target. Body tracks
are loaded before this check; an existing supplied track is reused.
Cached windows retain the track samples they were computed for. Replacing that
track invalidates its cached windows, and modifying a returned window list does
not modify the cache.

Numbered asteroids use their NAIF/SPK IDs, for example ``body="20000624"`` for
624 Hektor. COASTSim requires ``rust-ephem>=0.16.1`` so the Horizons adapter
resolves these IDs correctly; callers do not need a service-specific search
syntax. Bare ``624`` identifies a major-body satellite instead.

A window can give its visit a pointing and a roll request of its own: ``ra`` and
``dec`` where the visit points elsewhere than the target, as a moving target's
visits do, and ``roll_deg`` or ``roll_offset_deg`` in place of the target's
request. The visit is then observed at the window's pointing with the window's
roll, visible when that pointing is, in dispatch and in every planner, and a
sequence visit's steps are taken from it; a window that sets none observes the
target's own request. A visit cut short, by a target of opportunity or an emergency
dump, is taken again whole while its window is open: the window counts as visited
only once a whole visit's science has been collected in it, the science collected
before the cut still counts in the totals, and a window that closes before the
visit can be taken again is missed, logged by dispatch, and the target goes on to
its later windows.

A target's ``own_timing`` replaces its category's setup, cleanup and handoff
budgets for that target alone, calibration steps included: a long dark after one
deep field is a cleanup step of that target's own timing, with its mode and its
frames, while the other targets of the category keep the category's budgets. The
planners, dispatch and the executed plan all take it from the target, and the plan
records it on the entry.

A target's ``instrument_modes`` names the instruments its observation uses and
the mode each is in, by name, such as ``{"camera": "SCIENCE"}``; a sequence step
can name its own. Instruments not named idle for the observation. A target naming
none uses the instrument it names with ``instrument_name``, or every instrument
with modes, in ``SCIENCE``. The modes set what the payload draws while the target
is observed, in both DITLs and in the battery ledger the planners keep, so a
request that uses one instrument of several costs the battery less than one that
uses them all, and what it generates on the recorder: each instrument used
generates its mode's science data, or its own where the mode sets none, and an
instrument with modes that is not used generates nothing (see the instrument modes
under :doc:`configuration`). The modes a target
names, its own and each sequence step's, are checked against the payload when it
is made, with the payload's ``concurrency`` rules on what may observe at once (see
:doc:`configuration`); a target naming none is checked as using every instrument
with modes when it is added to the dispatch queue or given to a scheduler. The
plan records the modes on each entry. A Target of Opportunity names its modes with the ``instrument_modes``
argument of ``submit_too``.

A target is observed at the power-optimal instrument roll unless it asks for
another. Where the science constraint depends on the roll, as a stray-light patch
written as a field-of-view polygon does (see :doc:`configuration`), the optimum is
the best power roll that keeps it clear, when any roll does. Otherwise: ``roll_offset_deg`` is added to the power-optimal roll, and ``roll_deg`` is
the roll itself (``queue.add(..., roll_offset_deg=...)`` or ``roll_deg=`` for a
dispatch target). Dispatch and the planners observe the target at that roll where the
constraints allow it, and the plan entry's ``roll`` records it. The ACS's
``max_roll_from_optimum_deg`` bounds either: an offset beyond it is a configuration
error, and a target whose absolute roll is beyond it at a time is not selected or
placed then, but may be later as the optimal roll moves.

Execute the plan with the same configuration, ephemeris, horizon and step size it
was built with. The plan can also be saved and loaded (see :doc:`plan_serialization`)
before execution.

How a plan is built
-------------------

1. **Locked entries** (the ``locked`` argument) keep their collection windows and are
   placed first. Only the slews into them are recomputed. Use this to pin
   placements and re-plan around them.
2. **Ground passes** are predicted from the configured ground stations, with the
   configuration's random seed, so ``DITL`` predicts the same passes when it executes
   the plan. Each pass is reserved on the first tracking profile the spacecraft can
   reach safely. Pass ``include_passes=False`` to plan science only.
   **Scheduled activities** (the ``activities`` argument, a list of
   :class:`~conops.targets.ScheduledActivity`) are reserved the same way: each is a
   fixed block from its start for its duration, in ``ACTIVITY`` mode (``DESAT`` for a
   thruster momentum dump), so no science is placed across it. ``ACTIVITY`` takes the
   attitude constraint scopes, bus power and housekeeping rate configured for ``IDLE``
   unless it is given its own. An activity holds the attitude of whatever precedes it in the
   plan: the science before it ends at the block with no slew back, the block holds
   that science's attitude, and the science after it slews from there. A snapshot
   whose attitude cannot be held in that mode through the block, or from which the block
   after the activity cannot be reached, is not placed before it. With nothing
   before it, the activity holds the attitude the plan starts from, or the one the
   fixed block before it leaves; where that cannot be held through the activity and
   the idle time after it, the activity slews to the safe idle attitude of its start,
   the one the simulation holds before its first command. An activity overlapping
   a planning horizon is reserved for its intersection with that horizon, including
   when already underway. A maintenance window, a calibration that needs the
   spacecraft still or an engineering block is an activity; ``DITL`` commands the
   plan's activity entries, and the plan validator checks that no science, contact or
   charge ran during one. Mandatory activities reserve their windows before optional
   ground contacts; contacts are acquired later or omitted when they cannot fit.
   An unsafe inherited pose triggers a search for a safe stationary attitude and
   an ingress slew. The hold is checked through its complete reservation, including
   the tail beyond an internal horizon, up to the physical run and ephemeris ends.
   A sliding activity starts early enough to finish before the physical run ends
   where its window permits. Its hold duration is retained separately from ingress.
   Idle time before the first command is checked too: ingress must leave the
   initial attitude before its first keep-out violation, with a safe wait at the
   destination until the hold.
   If no safe, reachable reservation exists, planning raises
   :class:`~conops.schedulers.ActivitySchedulingError` with the activity and reason.
   Planned holds carry ``activity_requires_stationary``; execution validation then
   rejects slewing or unexpected safe mode during the hold. Legacy flexible holds
   retain their idle-safety recovery semantics. Dispatch takes the same list: it ends the observation under
   way when an activity begins, marking it interrupted so it is revisited, holds the
   attitude it has in ``ACTIVITY`` mode until the activity ends, and starts no observation
   whose slew or collection would run into the next activity. A slew under way when an
   activity is due, such as one into a charging attitude, delays the activity to the
   slew's end, and the activity then runs its full length from there; an activity that
   cannot move, such as a maintenance window, is ``fixed`` and begins at its start
   with the slew finishing inside it. An activity with ``slide_seconds`` may begin up
   to that long after its start: dispatch lets an observation under way, a target of
   opportunity's or an indivisible visit included, run on and begins the activity
   when it ends, or at the latest start, ending what is still under way then; an
   observation selected before the activity may run until its latest start, so a
   response whose slew would cross the activity's start is observed before it; nothing
   starts while the activity waits, and it keeps its length. The planners let the
   science before such an activity run into its window and hold the activity from
   when that science ends, within the window: the block is reserved at its latest
   start, settles to follow whatever is placed before it as the plan is built, and
   the time after its settled end is open to what follows. An activity due while another activity
   is under way, ``fixed`` or not, begins when that one ends and keeps its length:
   dispatch begins it then, and the planners reserve it after the activity already on
   the timeline and settle it back to its own start where that activity slid and
   ended sooner. Safe mode is never scheduled: it is
   entered through fault management alone. :func:`~conops.targets.activity.periodic_activities`
   builds a list of activities at a fixed interval from a first start, a count of them
   or as many as begin by a time, each with the same modes, data, ``fixed`` and slide.
   ``ScheduledActivity.attitude`` can request an explicit body pose with
   :class:`~conops.config.activity_attitude.ActivityAttitude`. Its default
   ``kind="inherited"`` keeps the existing inherited/safe-hold policy. A
   ``kind="fixed"`` pose supplies ``ra_deg``, ``dec_deg`` and ``roll_deg`` in the
   same GCRS physical body-attitude convention as plan entries. This fixes the
   pose; the separate ``fixed`` activity flag fixes its start time.
   Dispatch prepares the required ingress as its start window approaches. The
   planners reserve that ingress before the full hold, searching a sliding
   window for a feasible time at the requested pose. An unsafe required pose
   is reported explicitly rather than replaced with another attitude. Replans
   retain the validated pose and hold, and the next observation departs directly
   from it. Dispatch budgets the collection cutoff, cleanup/handoff and ingress
   together; it cancels a pending exposure or cuts only future collection while
   preserving science already taken. Inherited-attitude activities also wait for
   outstanding cleanup and handoff, including when collection has already ended;
   starting a hold never relabels those collected seconds as teardown.
   ``periodic_activities`` accepts the same ``attitude`` argument;
   ``Program`` JSON preserves it.
   A recoverable engineering safe hold sets ``safe_hold=True``. Its stationary
   part uses ACS ``SAFE`` power, constraint scopes and instrument modes; it
   returns to scheduling at its end without latching fault safe mode.
   With an inherited attitude, dispatch checks that the spacecraft can hold
   its current pose safely through the remaining activity before entering SAFE.
   ``periodic_activities`` accepts ``safe_hold`` too. To select a power-positive
   hold, use::

      attitude = ActivityAttitude(
          kind="power_positive", minimum_margin_w=100,
          prefer_ecliptic_poles=True,
      )
      hold = ScheduledActivity(
          name="Engineering safe hold", begin=start, duration_seconds=36000,
          safe_hold=True, attitude=attitude,
      )

   The selector tries the mean J2000 ecliptic poles for the declared spacecraft
   boresight, with one-degree rolls, followed by a deterministic coarse sky/roll
   grid. Candidates must clear the hold mode's constraints at every ephemeris
   sample, including eclipse, and generate more than the bus plus payload load
   and ``minimum_margin_w`` at every sunlit sample. Eclipse still drains the
   battery. An entirely shadowed hold cannot establish a sunlit power margin.
   This is a sampled candidate search, not a proof that no continuous solution
   exists. It currently supports fixed body-mounted arrays; finite panel drives
   are explicitly rejected because their ingress drive-state forecast is not
   yet included. The planners also check ingress and surrounding reservations;
   dispatch tries power-qualified poses until it finds a safe slew that arrives
   in time and a safe wait until the hold starts. For a sliding window, the
   selected pose must qualify over the union of possible hold intervals.
   Infeasibility raises ``ActivitySchedulingError`` rather than silently changing
   the requested policy or omitting the hold. Thruster firing poses remain
   inherited or fixed; the power-positive policy does not define thruster
   geometry.

   Activity entries store ``activity_hold_begin`` and ``activity_hold_end`` for
   that full hold, while ``begin`` and ``end`` bound the portion in this run.
   ``activity_partial`` reports missing time at either boundary;
   ``activity_finishes`` says whether the interval reaches the full hold's end.
   A resumed activity logs ``resumes`` and has no new ``fixed_data_gb``; its
   start data is not generated again. A hold cut short at the run end logs
   ``stops before completion``. A partial dump unloads the wheels only if its
   remaining hold reaches the full end, in execution and in both the planner's
   and rolling replan's momentum forecasts. Older plans without hold metadata
   continue to use their entry bounds as the full hold bounds.
   **Emergency recharge in dispatch.** A battery alert can wait for a block
   when a step-by-step forecast keeps the remaining hold, any eclipse wait,
   and the actual slew to useful charging above the physical discharge floor.
   The forecast includes the block's modes, panel generation, saturation and
   executed finite-drive state. It does not mutate the live drive or charging
   state. The alert threshold is distinct from this safety floor.

   If the block cannot finish safely and a valid emergency charging manoeuvre
   can be dispatched, dispatch closes its executed segment before that manoeuvre. Its ``activity_interruption`` records
   the time, reason ``emergency_recharge``, unexecuted seconds and disposition.
   Ordinary holds resume their remaining duration after the battery alert clears;
   a dump restarts its full firing duration so partial firing never resets the
   wheels. Resumed segments carry ``activity_resumed=True``, retain the original
   activity ID and do not generate the once-only data again. ``activity_partial``
   identifies the fragments; the final fragment can also have
   ``activity_finishes=True``.

   A block due during emergency charging waits with its full duration retained.
   A critically low battery is checked before beginning a new block or generating
   its start data. Deferral and resumption may exceed the original start window
   as a logged safety override. A paused block waits through an eclipse that
   ends charging early, until recharge has cleared the alert, and through a
   ground contact already under way. If the physical run ends first, interruption
   metadata retains the unfinished work; no zero-length execution entry is
   invented. Charging and its actual ingress are exported as separate ``CHARGE``
   entries, with their actual instrument modes. Saved execution plans replay
   those fragments and charges; planned runs continue to execute only their
   recorded commands rather than adding unplanned charges.

   A thruster momentum dump is an activity
   dispatch calls for itself, when the stored momentum reaches the planning level of
   the wheels' capacity (see the stored momentum under :doc:`configuration`), and
   the planners reserve where their forecast reaches it (see `Planning within the
   wheels`_); its entry is marked ``desaturation`` and the wheels are unloaded when
   it ends. An activity's ``instrument_modes`` names what it
   uses, such as a calibration lamp's instrument, and its draw is counted during the
   hold; an activity naming none draws every instrument's idle power. Its
   ``data_gb`` is what it puts on the recorder when it begins, such as its frames,
   reported as generated at that step and counted by the recorder ledger and the
   rolling replan's forecast as well.
3. **Requests** are sorted by merit value at the start of the horizon
   (base merit plus the urgency, cadence and completion-deficit terms; see
   :doc:`configuration`). Each request is split into snapshots of up to ``ss_max``
   seconds and never shorter than ``ss_min``, until its ``exptime`` is used or it no
   longer fits; once any of it is placed, or the target has collected anything, its
   remainder is placed however short, as dispatch finishes such a target, unless it is
   shorter than the simulation step, which is rounding and ends the request. A remainder
   shorter than ``ss_min`` is placed after every request that can still take a full
   snapshot, whatever its merit, so it uses only time that no full snapshot used: such a
   remainder costs a slew for little science. A remainder that fits directly after
   the snapshot of its own target just placed is placed there at once, because the
   spacecraft is already at the target. Requests for a span of allocated time are
   not reordered this way. A request whose deadline is close gains urgency and so is placed
   ahead of flexible requests with higher base merit. Cadence and completion deficit
   follow the plan as it is built (see below).
4. **Each snapshot** goes in the earliest slot where every check ``DITL`` and the plan
   validator will apply passes:

   * the slew starts on a simulation step, after the previous activity ends;
   * the slew path clears the ``SLEWING`` attitude-constraint scopes;
   * the target is visible when the slew starts (ACS will not start it otherwise),
     or, with ``slew_before_visible`` set in the ACS configuration, when the slew
     arrives;
   * the held attitude clears the ``SCIENCE`` scopes for the whole observation,
     including setup, cleanup and handoff time; an observation that would run into
     a constraint is shortened, but never below ``ss_min``;
   * any wait at the previous attitude clears the ``IDLE`` scopes;
   * collection starts no earlier than the target's ``earliest_start`` and by its
     ``deadline``;
   * the next activity can still be reached on time, with its own slew and wait
     checked the same way; a scheduled activity next is reached by no slew, and
     the snapshot's attitude must be one ``IDLE`` holds through it.

   **Moving snapshots later to make room.** A request whose snapshots straddle a time
   its target is hidden gets its next snapshot the moment the target rises. By
   default ACS starts a slew only once its target is visible, so the only way to be
   on the target then is to stay on it while it is hidden: anything else placed in
   that time would get there late. So if a snapshot would fit a gap but the science
   snapshot after it could then not be reached in time, that snapshot is moved later
   to make room, along with up to three more packed behind it, as long as the
   activity after them can still be reached. Moving a snapshot can cut it short
   where its target's visibility ends; that is allowed only if the new snapshot's
   value-weighted seconds exceed those lost. Exposure cut short is left for the
   request to plan elsewhere. The same move fills the time before a scheduled
   activity: the activity holds the attitude of whatever precedes it, so science
   placed before it changes where the science after it slews from, and under a
   long slew that science can no longer be reached in time; it is then
   moved later, and the activity holds the new snapshot's attitude. Ground passes
   and locked entries are never moved. A
   cadence target's visit never moves earlier than it was, and no later than leaves
   its next visit a cadence after it, so its visits stay a cadence apart; a visit in a
   window of its own moves only if it is the target's latest. A cadence visit placed
   at the opening of its visibility window is otherwise an anchor nothing can precede,
   since a slew into it from another attitude would start before the target is
   visible.

   **Slewing before a target is visible.** Setting ``slew_before_visible`` in the
   ACS configuration lets a slew start early enough to arrive as its target rises,
   rather than waiting for it to rise. That saves a slew's time each time a target
   rises, and the snapshot after a gap no longer needs to move to make room.

Requests left with at least ``ss_min`` of exposure unplanned are listed in
``scheduler.unplaced``. Every placement and rejection is logged to ``scheduler.log``.
The input targets are not modified.

**Planning faster when many requests cannot fit.** Most planning time in a crowded
horizon goes to requests that end up unplaced: a snapshot fits a gap, but the activity
after it cannot then be reached, so each later start in the gap is tried in turn, each
with a full search for the slew onward. ``successor_retries`` limits how many later
starts are tried after that happens before the gap is given up (3 by default). This
plans much faster in a crowded horizon, but can miss a fit late in a gap; set it to
None to try every start. Rolling replans use the default.

**What the gap search reuses.** A gap is searched for many requests, each from the
attitude held before it, and each request is tried from many starts a step apart.
The scheduling context keeps what repeats: where a held attitude first violates a
mode over a span, by the span; and, with the quaternion slew algorithm, the path of
each slew between two attitudes, predicted once and shifted to each new start.
A constraint-avoiding path is decided at the slew's start rounded to the
ephemeris step, so it is predicted once per pair of attitudes and step and retimed
within the step, and the samples along each arc it checks are evaluated in one call
to ``rust_ephem``, as the steps of a held attitude are when the context scans a hold.
A slew is built without validating the configuration it holds. The
context also keeps each target's visibility windows, and the scheduler those of each
candidate snapshot, by target, pointing and, where the roll enters them, roll, so the
constraints are evaluated over the ephemeris once per target rather than per
candidate, which matters most for a moving target. The battery ledger reads eclipse
at its grid steps from the horizon it samples once, remembers the bus's and payload's
draw by mode, eclipse and instrument modes, samples a slew's path at all of an
addition's steps together, as the constraint check along a slew does, and, where no
panel is driven, computes the panels' power at all of an addition's steps at once.
The local search decodes a trial plan for every change it tries, so these decide how
many changes a search of a given length tries. The CP-SAT scheduler computes the slew
table of a chunk's tasks for every pair at once, and decodes the rest of the
priority-first plan once per chunk, carrying the decoding to the next chunk while
chunks keep that plan.

A rolling run can start from a plan: ``RollingHorizonDITL(start_plan=...)``, or
``create_ditl(config, ..., start_plan=...)`` for a planned or rolling run, gives the
local-search or CP-SAT scheduler of each replan the entries of that plan inside the
horizon it plans, as a ``start_plan`` the scheduler improves on; a dispatch run's
executed plan is the natural one. Each replan record says how many entries seeded it
(``seed_entries``).

Cadence and program shares in plans
-----------------------------------

The cadence and completion-deficit merit terms depend on what has already been
observed, so the scheduler evaluates them against the plan as well as the science
already collected, as :class:`~conops.ditl.QueueDITL` does against what it has
executed:

* **Completion deficit.** With ``completion_deficit_weight`` set and programs with a
  ``time_share``, each program's share counts the science its targets have collected
  (``collected_seconds``) plus what the plan has given them so far. The scheduler
  re-ranks the requests after every snapshot, so a program falling behind its share
  moves up; local search values each snapshot by the shares in the plan before it;
  CP-SAT uses the shares at the start of each chunk.
* **Observation groups.** A target in a group (``observation_groups``, see
  :doc:`configuration`) has its earliest start and deadline narrowed by the group's
  window, its snapshots capped by the group's time budget beside its category's, and,
  where the group prefers contiguity, the priority-first placement goes on with the
  group's other targets once it has placed one, so they are planned one after another
  as dispatch observes them; the local-search and CP-SAT planners start from that
  order and keep the window and the budget. A group can also be consecutive (see
  `Consecutive groups`_).
* **Time budget.** A category with ``time_budget_seconds`` collects no more than
  that over the run: each snapshot is capped to what the plan leaves of it, counting
  what the category's targets had collected before the plan, and nothing is placed
  once less than a minimum snapshot is left; a visit of a sequence is placed only
  whole. Dispatch and the long-range allocator honour the same cap.
* **Cadence.** With ``cadence_weight`` set, a target in a category with
  ``cadence_seconds`` is visited no sooner than that long after its last visit,
  planned or collected (``last_collection_time``), so every visit has the full
  cadence value. Dispatch does not select such a target until a cadence after its
  last visit either, so it is not revisited as soon as nothing outranks it. The
  priority-first scheduler and local search place each visit at the
  earliest fit once it is due; CP-SAT keeps the same spacing between a target's
  candidates. With an explicit positive ``earliness_weight``, it discounts a visit
  for each cadence it waits
  after falling due, a cadence after the visit before it, up to ``earliness_weight``
  in all. The default applies no value discount.

When :class:`~conops.ditl.RollingHorizonDITL` replans, observations it has already
committed but not finished collecting count too: their exposure towards their
program's share (``reserved_seconds``) and their collection end as the target's last
visit (``reserved_visits``), so a new plan does not revisit a target straight after a
committed visit.

For requests with visit windows, the last still-committed window index also
travels with the boundary (``reserved_visit_windows``). Planners combine it
with completed visit history, so a later commanded visit is not placed a
second time merely because an earlier visit has already completed. Recorded
indices preserve the identity of a sequence whose calibration or slews run
past the next window's opening; subtracting science duration from its finish
cannot identify that window reliably. Standalone callers providing only
``reserved_visits`` retain the time-based fallback.
Only whole committed visits reserve a window: a pending attempt cut short
can still be followed by a whole retry. Passing an explicit empty window map
expresses that none of the committed attempts will complete a window.

When a ToO cuts a windowed visit, planning reopens that window for a whole
retry while it is still available. The partial science keeps its credit;
cleanup and handoff still finish before the replacement. A later replan made
before the cut flies keeps that pending retry. A proposed cut that is rejected
leaves the request history unchanged.

Accepted cuts appear in the request's and cut entry's ``interruptions`` only
when executed. Their timestamp is the science cutoff, which can precede the
end of cleanup. Planning a future interruption uses a separate request history
so the spacecraft's actual collected science and completion state stay accurate.

Without these weights, plans are built exactly as before.

Consecutive groups
^^^^^^^^^^^^^^^^^^

A group with ``consecutive`` set is observed as one run of requests:

* Its members are observed in the order of ``members``. A member does not begin
  until every member before it has no exposure left to collect.
* No science of a target outside the group is observed between the group's first
  observation and its last.
* Ground contacts, charging, thruster dumps and other scheduled activities may fall
  between two of the group's observations, and between two snapshots of one member.
  Time in which the next member is not visible is left idle.
* A member that is an observation sequence is still observed one whole visit at a
  time, with nothing inside the visit.

This differs from a single observation sequence, which is one indivisible visit: a
dump cannot be placed inside a sequence visit, but it can be placed between two
members of a consecutive group.

The group ends early at a member that can no longer be observed. The members after
it are then not observed, because they follow it in the order. Members that are not
among the run's targets are ignored when the order is applied.

A group with no window of its own does not begin where doing so would close a
time-bound request's window. A time-bound request is a target outside the group that
has visit windows still to visit, or a deadline. The group takes no other science
between its first observation and its last, so a request whose collection has to
begin during that time could not be observed. The group can begin later and the
request's window cannot be moved, so the group waits:

* The time the group takes is counted as the exposure its members still have to
  collect, the calibration steps and step slews of a member that is an observation
  sequence, and each member's setup and cleanup. This is a lower bound, because it
  leaves out the slews between members and time a member is not visible.
* The group waits where a request's window closes before the group would end and
  the request cannot be observed before the group begins.
* A planner leaves the request room for a whole visit, or its shortest snapshot,
  from when its window opens, and then for the longest slew to the group. A visit
  that begins by the end of its window may still be collecting after it, so the
  group does not begin just after the window has closed.
* The wait ends when the request has been observed or its window has closed.
* Where time-bound windows keep closing within the time the group takes, the group
  does not begin. Give such a group a ``window_start`` or a ``window_deadline``: a
  group with a window of its own is not held, because its window says when it runs.
* A group that has begun is not interrupted; the rule applies to its first
  observation only.
* A group under way does not wait for a request it holds back. Dispatch keeps no
  time for such a request, so a member that is one whole visit is not passed over
  because the request's latest start falls inside it. The request is observed
  after the group if its window is still open.

Dispatch applies the rule when it selects a target:

* A member is not selected while a member before it is unfinished. The group's first
  member competes on its own merit with every other target, and is held back while
  a time-bound request's window would close before the group ends (see above).
  Dispatch counts every unvisited window that is still open or yet to open, since at
  the time of selection the request has not been observed.
* Once any member has collected science, no target outside the group is selected
  until the group has finished. This includes a Target of Opportunity, which is
  queued and observed after the group. An observation of a member is not interrupted
  for one.
* The group ends where its current member cannot be selected again: its deadline or
  its group's window has passed, its budget has no room for it, or it is not visible
  again before the ephemeris ends. Dispatch logs the targets it holds back and why.

The planners place consecutive groups in a pass of their own, before any other
science, whatever the members' merit:

* A group's blocks need time that holds no other science, so they are placed while
  the timeline has only passes, activities, dumps and committed entries on it. Use
  the group's ``window_start`` to keep a group from the start of a plan.
* The first block of a group with no window is placed no earlier than the time-bound
  requests allow (see above). A request counts as observable before the group where
  the group begins at least one visit, or one shortest snapshot, after the request's
  window opens. The planners place the time-bound requests afterwards, in the time
  the group left before it.
* Each snapshot of a member goes after the group's last block and before the next
  committed science of another target.
* The group's first block goes where the time before the next committed science of
  another target is at least the time the group still takes, counted as above, or
  where no such science follows. This is a lower bound on the time the group takes, so
  a group can still end at committed science that follows it.
* A member that cannot be finished ends the group in that plan. The members after it
  are logged as not placed.
* If a plan leaves out a member that still needs exposure, for example because it
  cannot be observed during the plan's horizon, the plan also leaves out every member
  after it. Placing them would observe them before the earlier member, which breaks
  the group's order. The log names the member they are waiting for. In a rolling run,
  the next plan that can place that member places it and then the members after it.
* The other requests are then planned around the group. No planner places science in
  the gaps between the group's blocks, and local search and CP-SAT do not move or
  remove the group's blocks.
* A group that has begun, in an earlier plan of a rolling run or before the run, is
  placed first in the same way, so each replan goes on with it. A rolling run does not
  cut a member's observation for a Target of Opportunity.

Thruster dumps are reserved as for any plan (see `Planning within the wheels`_): a dump
called for inside the group goes between two of its observations, and the pass that
places the group again keeps the members already placed before the dump.

Skipping an activity whose instrument is not in use
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

An activity can serve one instrument, as a lamp calibration serves a spectrograph.
Holding it while that instrument observes nothing for a day or more costs time and
gives nothing. Such an activity names the instrument and an interval::

    ScheduledActivity(
        name="Lamp calibration",
        begin=start,
        duration_seconds=3900,
        for_instrument="Spectrograph",
        skip_if_unused_seconds=36 * 3600,
    )

The activity is skipped where its start falls inside a stretch of at least
``skip_if_unused_seconds`` in which ``for_instrument`` observes nothing. A skipped
activity reserves no time, is not held and puts no data on the recorder. An
observation uses an instrument where it names it, or where a step of its sequence
does.

Only a stretch that is known when the activity is decided counts, so the rule never
depends on science that has not been placed:

* The stretch begins at the instrument's last observation, or at the start of the
  run where it has made none.
* It ends at the end of a consecutive group under way that does not use the
  instrument, because no other science is observed until that group has finished.
  Where no such group is under way it ends now.

Dispatch decides at every step, so an activity inside a group is skipped as soon as
the group has begun and the stretch is long enough, before the group's next visit is
selected. The planners decide once the consecutive groups are on the timeline: an
activity inside a group that does not use its instrument is skipped where the group,
from its first block to its last, is long enough, and the timeline is then laid out
again without it. A group that began before the plan extends the stretch back to the
instrument's last observation (``StartState.instrument_last_used``, which a rolling
run fills in).

In a rolling run an activity that a plan skipped is not offered to the later plans
once its start window has closed.

A thruster dump or a safe hold cannot be skipped. ``skipped_activities`` on the run and on the
scheduler lists the activities skipped, and the log says when the instrument was
unused.

Activities taken beside an observation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

An activity that needs nothing of the sky, such as a lamp calibration behind a
closed shutter, need not hold the spacecraft. It can be taken while another
instrument observes::

    ScheduledActivity(
        name="Lamp calibration",
        begin=start,
        duration_seconds=3900,
        instrument_modes={"Spectrograph": "lamp"},
        for_instrument="Spectrograph",
        parallel_lead_seconds=12 * 3600,
        settled_seconds=40 * 60,
    )

The mode it puts ``for_instrument`` in must be one of that instrument's internal
modes (``InstrumentMode.internal``), and the activity holds the attitude it finds.
From ``parallel_lead_seconds`` before its start the activity is taken, a step at a
time, beside an observation that is collecting science, where ``for_instrument`` is
in a non-observing mode in that observation and the spacecraft has been at rest for
``settled_seconds`` since its last slew to an observation ended. The observation
keeps its science. Each stretch is recorded on the observation's plan entry
(``PlanEntry.parallel_activities``), the instrument's mode and power follow it, and
its share of the activity's data goes on the recorder. ``parallel_activities`` on
the run lists the stretches.

What is not taken this way is held as a block, shortened by what was taken, and
no block is held for an activity taken whole. In dispatch, an activity that is
also skippable is not taken beside an observation where it would be skipped.

Dispatch decides at every step. A rolling planned run plans the block as any
other, takes the activity beside the observations of its plan while the block is
still ahead, and, once the whole activity is taken, plans again at once (where
rapid replans are on) so that the block's time goes to science; a block a plan
had already committed is then not commanded. A block planned before part of the
activity was taken runs at its planned length. A run that follows one plan built
ahead holds the block. A thruster dump or a safe hold cannot be taken this way.

Planning within the recorder
----------------------------

Every scheduler keeps the onboard recorder below its planning limit,
``recorder.planning_limit`` as a fraction of ``capacity_gb`` (see
:doc:`data_management`). By default it is the recorder's ``red_threshold``, which
is where the red alert fires, so a plan stops just short of the red; set it lower
to keep margin, or to ``None`` to plan without regard to the recorder.

The recorder fills between ground contacts and empties during them, so its volume
is highest just before each contact and at the end of the horizon. The reserved
contacts cut the horizon into segments, and the plan is checked at every segment's
peak:

* each segment's peak is what was left after the contact before it, plus the
  housekeeping data generated in it, plus the science data of the snapshots placed
  in it: for each snapshot, each instrument's rate for its collection time plus its
  fixed per-observation amount, at the target's own rates where it sets them;
* each contact removes what its rate and length allow, and no more than is there,
  so what it cannot remove carries over to the segments after it;
* housekeeping is counted at the nominal rate throughout, and at the ``PASS`` rate
  during spacecraft tracking, since the plan does not know when the spacecraft will be in
  other modes. It is counted on the simulation's step grid, as the simulation
  generates it: each step counts whole at the rate of the mode it starts in;
* when a pass requires a spacecraft slew, ACS flies it in ``PASS`` mode too, adding the
  difference between the two rates for the steps it is under way. How long it is
  depends on where the spacecraft is before it, so the schedulers add it with the
  contact, as they add science, and recompute it whenever a snapshot placed before
  the contact changes the slew. CP-SAT counts each contact's slew as the plan it
  starts from has it, and a solution that lengthens one is checked when it is
  decoded;
* a contact downlinks for the part of its link inside the horizon, and what the
  step its link ends in generates after the link stays on the recorder, as the
  simulation stores it after the downlink.

Body-fixed tracking passes are booked by :class:`~conops.simulation.PassTimes`.
Omni and gimballed antennas instead use continuous network selection by default,
with whole-pass booking available through ``contact_policy="scheduled"``
(see :doc:`communications`). A contact requiring no spacecraft tracking does
not block science: its usable link spans downlink at the station's rate while
housekeeping stays at the nominal rate. A snapshot that does not fit before
such a pass is tried after it within the same timeline gap.
The schedulers and :class:`~conops.ditl.RollingHorizonDITL`
take the coverage from the configuration, or from ``coverage=`` where the caller
has it: a rolling run builds it once and gives it to every plan. Where the antenna is
re-pointed within contacts (see :doc:`communications`), a target whose category sets
``antenna_repoints: forbidden`` has its visibility windows cut at each repoint, so every
scheduler places its snapshots between repoints as it places them between constraint
violations, and dispatch starts such an observation only when its minimum snapshot
fits before the next repoint and ends it there.

The arithmetic is not particular to the recorder. Anything a spacecraft
accumulates between the events that remove it, and must keep within a limit
meanwhile, has the same shape. :class:`~conops.schedulers.ConsumableLedger` holds
that arithmetic (segments between removals, accrual, removals that take no more
than is there, and the check at every later peak),
:class:`~conops.schedulers.RecorderLedger` maps the recorder onto it, and
:class:`~conops.schedulers.BatteryLedger` the battery (see `Planning within the
battery`_). Stored momentum is the one exception: it is a vector whose build-up
depends on the attitude flown at every moment, so it is forecast along the plan
rather than booked by segment (see `Planning within the wheels`_).

Planning within the wheels
^^^^^^^^^^^^^^^^^^^^^^^^^^

Dispatch converts each sequence step's pointing and instrument roll through
that step's mounting into a physical spacecraft body attitude before forecasting
momentum. Predicted torques therefore use the attitude execution will command,
including visits that change instruments or use a different declared body frame.

Where the configuration tracks stored momentum (see the stored momentum under
:doc:`configuration`), every plan is forecast for it.
:class:`~conops.schedulers.momentum.MomentumForecast` integrates the configured
torque sources along the plan's timeline with the tracker the simulations use: each
slew along its path, each observation, contact, charge and activity at its attitude,
and the idle time between them at the attitude held, sampled at the ephemeris step
along a hold and at the configured attitude step along a slew, with each thruster
dump unloading the wheels as it ends. Where the forecast reaches the planning level
of the capacity and the spacecraft has thrusters, the planner reserves a dump, a
fixed desaturation activity holding the attitude of whatever precedes it, keeps the
science placed before the dump as it is, and plans on from there with the dumps so
far: the first slew start the pass lets go is where the next pass places from, since
nothing before it has changed. The dump goes between observations.
A configured fixed-attitude dump also waits between protected sequence visits.
Dispatch checks whether a whole visit fits without treating that firing time as
a mandatory visit cutoff. Fixed firing starts and bounded slide windows still
limit admission, as do calibration and maintenance deadlines.
A fixed firing attitude can be blocked when a dump is called for: the Earth's limb
crosses any inertial attitude once an orbit, for example. The dump then waits for
the attitude, and neither dispatch nor the planners stop. Dispatch moves the dump
to the first time the attitude can be held for the whole firing and observes until
then; if the slew or the firing is still not allowed at that time, the dump waits a
step and tries again. The planners reserve the firing at the first time the attitude
can be held for it, one longest slew later, so that the slew to the attitude is
flown while the attitude is allowed. Where the firing attitude cannot be reached
from what precedes the dump, because the spacecraft can neither stay where it is
nor wait at the firing attitude, the plan holds a safe attitude just before the
dump, as an entry named ``Hold before thruster dump`` at an attitude chosen as for
any activity that holds the attitude it finds. In safe mode no turn is made: a
dump, or any activity with a fixed attitude, that comes due in safe mode is held at
the attitude safe mode has.
Where the level is reached during an observation, the dump follows it, provided the
wheels stay within the capacity through the dump's own length; where they would not,
the dump goes before the observation, which then starts from empty wheels, provided
the observation alone fits within the capacity from empty. A visit that does not fit
from empty is left out of the plan, with the reason logged, since a visit is not
cut; a plain observation that does not fit has the dump at the crossing, and the next
pass places a shorter snapshot after it. Where the level is reached between
observations, in idle time, a slew or a contact, the dump goes at the crossing. A dump
found earlier than one already reserved replaces it and those after it. A pass
reserves a dump for every crossing the forecast reaches, each found with the wheels
unloaded at the dump before it, and the plan is built again once from the first; the
science after a dump moves a little when the plan is built with it, so the next pass
checks the dumps against the plan as built and replaces any that no longer answer its
forecast. A plan reserves fifty dumps at most. The passes share the spans of the
timeline integrated so far, each keyed on its times, its attitude or slew and the
momentum it starts from, so a pass integrates only from the dump it reserves onwards
and the plan before it is read back. Without thrusters the plan
stands and the log says where the forecast passes the capacity; with them, the log
says where the forecast still reaches it, if it does. A rolling-horizon run gives
each replan the stored momentum it will have when its horizon starts, the committed
entries and their dumps included, so the replan's forecast starts where the wheels
will be. The priority-first, local-search and CP-SAT planners all plan within the
wheels this way. Where ``slew_momentum_enabled`` counts the momentum the body
carries while it slews, the forecast checks what the wheels hold along each slew
against the capacity, and a slew in which they would reach it is flown slower, at
the next of ``slew_rate_fractions``, with the plan built again; at the slowest, a
dump goes before the observation where its slew fits from empty wheels, and the
observation is left out where it does not (see :doc:`momentum`, Slews).

A snapshot is placed only where every peak from its segment onwards stays within
the limit. It is never shortened to fit: a snapshot that does not fit before a
contact is placed after one, or not at all, and the log says so. The priority-first
scheduler places higher-merit requests first, so when data runs short it is the
lowest-merit science that waits, whatever its data rate; local search then trades
snapshots in and out on merit within the same limit; and CP-SAT has the recorder in
its model, so the solver trades high-data science against low-data science directly
(see `Optimizing plans with CP-SAT`_).

:class:`~conops.ditl.RollingHorizonDITL` starts each plan from the recorder's
actual volume, so a contact that downlinked less than planned is made up for at
the next replan. A plan takes effect after the commit lead time, so it starts from
what the committed activities leave on the recorder by then: what they go on to
generate, less what a committed contact downlinks.

Observation sequences
^^^^^^^^^^^^^^^^^^^^^

Some observations are a fixed series of steps rather than one pointing held for a
time: a reference star, then the target, then the reference again, each for its own
duration and perhaps with its own instrument, with calibration steps that take time
but collect no science. A :class:`~conops.targets.ObservationSequence` on a
:class:`~conops.targets.Pointing` lists the steps (``SequenceStep``: a name, a
duration, an optional pointing and instrument, whether it collects science, and
whether it pays the setup budget, and an optional ``roll_offset_deg`` on top of the
target's own roll), and ``visits`` says how many times the sequence is
wanted. A sequence target's snapshot is one visit's science, no more and no less, and
its exposure is its visits' science unless given.

Dispatch observes a visit step by step. The target is selected as any other, with the
visit's calibration, the slews between steps that point elsewhere and any step setup
counted in the time it needs; its first step is the observation admitted, paying the
payload's setup, and when a step's time is up the next starts at once, with a real
slew where it points elsewhere, no setup unless the step asks for it, and cleanup and
handoff after the last step only. A step at the pointing of the step before keeps the
power-optimal roll found there, as the planners do, so its roll offset is a roll-only
slew and the same offset leaves the attitude where it is. Nothing is inserted inside
a visit: a Target of Opportunity waits for it to end. A step that cannot be observed, because its pointing
is not visible throughout, its attitude or slew is constrained, or a ground pass
falls in it, cuts the visit short, as does any other termination of a step; the cut
is recorded on the target, which is revisited for the rest from its first step.
Each step is its own plan entry with the target's obsid, its ``step`` name and, for
a calibration step, ``calibration`` set; the target is credited the science steps'
collection and, separately, the calibration time.
Calibration steps generate housekeeping data but no science data, including no
fixed science readout amount.

The planners place a visit as one block of steps. The priority-first scheduler
builds the chain from a candidate start: the first step's collection begins its
setup after the slew in, each later step follows a slew where it points elsewhere
and the setup budget where it asks, and cleanup and handoff come after the last;
every step must be visible and allowed throughout and every slew between steps
allowed, else the start is tried later. The visit fits before the next activity or
not at all, the slew to that activity leaves from the last step's attitude, and the
plan lists the steps as entries, each in its step's instrument modes and with the
target's own timing where it has one. The recorder ledger counts the science steps'
data and the battery ledger the slews and holds of every step. A visit that would
run past the end of the horizon is not placed, and nothing of it is checked beyond
the horizon, which can end with the ephemeris. Local search moves a
visit as one block, and CP-SAT models it as one task whose length includes the
calibration, the slews between steps, pointing elsewhere or rolling at the same
pointing, and any step setup, arriving at the first
step's attitude and leaving from the last's. A rolling run credits each executed
step to its target, science or calibration, and ``DITL`` commands the steps as it
commands any science entries. Each planned step carries the same ``visit_begin``
time so rolling replans keep every remaining step once the visit is committed.
An urgent ToO waits for that visit to finish before it can begin.

Dispatch checks the complete visit again after its actual ingress is known.
Every step's grid-aligned slew, setup, collection and final cleanup must fit
before the next required activity and the run end. If a later step has an
inadmissible roll, the visit is rejected before collecting its first step;
an indivisible visit cannot be admitted as a partial chain.

Dispatch (:class:`~conops.ditl.queue_ditl.QueueDITL`) keeps within the recorder
too. When it selects the next target it works out how much the recorder can take
now: the most that keeps the volume under the planning limit at every contact's
start and at the run's end, carrying the recorder through the rest of the run, with
each contact removing what its station's rate downlinks for its length and never
below empty, so that a contact too short or too slow to empty the recorder leaves
the rest to the next and the housekeeping between has to fit as well. Housekeeping
is counted as the simulation generates it, for each whole
step at the rate of the mode the step starts in: at the waiting rate, the highest of
the nominal, ``IDLE``, ``CHARGING`` and ``SAA`` rates, since the dispatcher can spend
the time in any of those modes, and at the ``PASS`` rate for the slew into the
contact, which ACS flies in ``PASS`` mode, bounded as admission bounds it, where that
rate is higher. A candidate collects no more than that room holds of its science, at
its own rates, and of the housekeeping its own slew, the attitude-aware slew it will
fly, and science mode generate beyond the waiting rate; a mode that generates less
is not credited with the saving, since the spans are upper bounds. One that cannot
collect its minimum snapshot within it is passed over, and a snapshot shortened to
fit stays shortened through admission, which asks the room again with the slew it
flies. A Target of Opportunity admitted ahead of the observation under way, to start
once that observation's cleanup is over, is admitted against the volume projected to
then: the science the observation still collects and the housekeeping of the steps
between. Passes that require no spacecraft tracking have no ingress slew;
housekeeping stays at the waiting rate, and each usable link span downlinks at
its mean rate for its length.
The log says how many were passed over and how much room there was. A contact during the snapshot is not counted on. ``config.targets.data_volume_weight`` adds a price on top, in merit
points per gigabit of science data, so that high-data science gives way to low-data
science before the recorder is full rather than only once it is (see
:doc:`configuration`).

Dispatch also looks ahead to requests with a deadline, so that none is missed for
want of looking. A request with an ``earliest_start`` cannot be selected before it,
and one with a ``deadline`` must begin collecting by it. Dispatch keeps time for each
such request from its latest start: its deadline less a dispatch step, a worst-case
slew and its setup, no earlier than its opening (the first visibility from its
earliest start). A request not visible at its latest start is kept from the latest
earlier time it is visible for what it must collect, a whole visit or its minimum
snapshot, or, without one, from its first visibility after. When a request ranked
above a candidate must start before the candidate's snapshot would end, the
snapshot ends there instead, so a long observation does not make the request miss
its deadline; the request is then selected and slews from there. A request ranked
below the candidate ends the snapshot the same way where the candidate still meets
its own deadline after it: the candidate has no deadline, or its own latest start is
at or after the request's start plus a slew, the request's overheads and what it must
collect; so two timed requests that both fit are taken in order of their deadlines,
whatever their merits, and a candidate that cannot wait keeps its place by merit. Once
such a request's start has come, a candidate that can wait for it is passed over for it
while it is selectable. A
candidate whose minimum snapshot does not fit before then is passed over, for a
shorter candidate or, if none fits, for nothing. A request with slack therefore lets
the observation before it run on until its slack is used, and a request with no
deadline is not kept time for at all: it competes by merit once it is open, and gives
way to any timed request. A request that must
start at its opening, slack or not, says so with ``protect_opening``
(``queue.add(..., protect_opening=True)``): dispatch then keeps time for it from
its opening, as it does for a request with no slack. The log says when a snapshot
was shortened and how many candidates were passed over. The ranking is by base
merit, with any allocation bonus; a request's dynamic terms are not known before it
opens. Targets of opportunity join the queue when they are submitted, so nothing is
shortened ahead of them. An exposure therefore need not be split into short
snapshots to leave room for a timed request, and a timed request needs no slack
beyond its slew and setup.

Planning within the battery
---------------------------

Every scheduler keeps the battery above its planning level, ``battery.planning_level``
as a fraction of full (see :doc:`configuration`). By default it is the
depth-of-discharge floor, ``1 - max_depth_of_discharge``, so no plan takes the
battery past the discharge it is allowed; set it higher to keep margin, or to
``None`` to plan without regard to the battery. ``DITL`` does not charge on its own
while executing a plan, so the plan carries its own charging.

The battery is the second consumable on :class:`~conops.schedulers.ConsumableLedger`,
as the *deficit*: the energy below full, in watt-hours. Unlike data on the recorder,
which only comes off during a contact, energy comes back whenever the panels are
lit, whatever the spacecraft is doing, so :class:`~conops.schedulers.BatteryLedger`
orders a segment's additions in time and walks them, step by step as the simulation
drains and charges the battery, every span at the attitude the spacecraft holds
through it:

* a slew draws ``SLEWING`` power and generates along its path; a science snapshot
  draws ``SCIENCE`` power and generates at its attitude and the power-optimal roll
  the scheduler gives it, which the simulation flies; a contact draws ``PASS`` power
  from the start of its slew, which ACS runs in ``PASS`` mode, and generates along
  its tracking profile, then ``SLEWING`` power until the spacecraft is at rest after
  it; a charge draws ``CHARGING`` power and generates at the charging attitude;
* idle time draws the idle power and generates at the attitude the activity before
  it leaves the spacecraft in;
* a panel on a finite solar-array drive is carried along as the simulation carries
  it, tracking the Sun in the modes its control lists and holding its angle in the
  rest, so each activity is counted at the drive angles the plan reaches it with,
  and a plan's charges take the charging attitude for those angles; a rolling
  replan starts from where the drive is, the committed activities flown as ACS
  flies them, slews and the idle time between and after them included, until
  the plan takes over;
* the deficit never falls below zero: a surplus before a draw is lost, as a full
  battery wastes what its panels make; and generation is not counted past
  ``planning_recharge_level``, so a plan never assumes the battery above it (a
  deficit already below that floor is left where it is until something draws);
* the segments start at each sunrise, and the plan is checked at every segment's
  peak.

The scheduler reserves charging where the full battery forecast needs it. It
first evaluates the timeline with passive generation and the actual idle and
observing loads. Where that already stays within the limit, no discretionary
charging excursion is added. Otherwise, it considers idle sunlit stretches long
enough for a hold and its two slews: from the preceding activity to the charging
attitude and back to the following activity. Charges are removed or shortened
where the complete forecast still fits, including both turns, battery saturation
and finite array drives. A charge whose turn costs worsen the forecast can be
removed; explicitly supplied charges are preserved. A snapshot is placed only
where the deficit stays within the limit to the end of the horizon.
Where it does not, the scheduler tries the snapshot later in the same gap, after the
charging time its idle sunlit start then leaves, before moving to a later gap; it is
never shortened to fit, and the log says when a request waits for charge. The
finished plan carries its charges as ``CHARGE`` entries, which ``DITL`` executes as it
does contacts and :meth:`~conops.ditl.DITL.validate_plan_matches_execution` checks.

The ledger is the simulation's own arithmetic at the attitudes the simulation flies,
so a plan it accepts keeps the battery above the level when executed. A spacecraft
whose panels generate more than observing draws, such as a side-mounted array rolled
towards the Sun, charges only in the sunlit idle time it has anyway and fills the
day with science. One whose panels only generate pointing at the Sun reserves
the charging it needs and refuses science the battery cannot carry through
the following eclipse; it is then the lowest-merit science that waits, as with the
recorder. Local search decodes its sequences through the same check;
:class:`~conops.ditl.RollingHorizonDITL` starts each plan from the battery the
committed activities, charges included, leave by the time the plan takes over; and
CP-SAT has the battery in its model (see `Optimizing plans with CP-SAT`_).

Limitations
-----------

* **Urgency at the start of the horizon.** Urgency is evaluated once, when the plan is
  built; deadlines are kept as constraints and, in local search and CP-SAT, by the
  earliness discount.
* **Cadence as a minimum spacing.** A visit before its cadence is due is never
  planned, though dispatch may take one when nothing else is worth more. Spreading
  many visits through the day also leaves the scheduler more, smaller gaps to search,
  which lengthens planning.
* **Greedy.** Apart from moving a snapshot later to make room before it, placements
  are never revisited. If a flexible, high-merit request is placed first, it can take
  the only slot a lower-merit request with a short window could use, and that request
  goes unplaced. Urgency avoids this when it raises the short-window request above
  the flexible one, so it is placed first; local search can also recover it (see
  below).

Improving plans by local search
-------------------------------

Placing requests in priority order leaves gaps: a high-priority snapshot placed
early can strand time around it that nothing else fits into.
:class:`~conops.schedulers.LocalSearchScheduler` builds the priority-first plan and
then improves it.

The search works on the *order* of the plan's science snapshots. A decoder turns an
order into a timeline by placing each snapshot at the earliest time it fits after the
one before, with every check described above, so every plan it considers executes as
planned. Each snapshot starts out tied to the time and length the priority-first plan
gave it, so the starting point is that plan. The search then tries:

* **inserting** a snapshot of a request that still has exposure to place;
* **replacing** a snapshot with one of another request that still has exposure to
  place, which frees time that only a different target can use, such as the time the
  spacecraft would otherwise spend waiting on a hidden target until it rises;
* **releasing** a snapshot from its earlier time and length, letting it move earlier
  and run to its full ``ss_max``;
* **removing** a snapshot;
* **swapping** two nearby snapshots, or **moving** one a few positions.

A change is kept when it is no worse than the current plan, or than the plan of
``history_length`` evaluated changes ago (late-acceptance hill climbing), which
lets the search cross plateaus. A no-op consumes the attempt budget without
advancing or skipping a history slot. The objective is merit-weighted science
time, with each snapshot's
completion deficit taken from the program shares in the plan before it. By default,
science keeps its value throughout its allowed window; equal-valued plans prefer
earlier delivery. An explicit positive ``earliness_weight`` reduces a deadline
snapshot's value as its start moves later. The best plan found is returned.

Cadence visits keep their spacing, from each other and from locked visits, and each
plan entry's ``merit`` is the value its snapshot has where it is placed, as in the
priority-first scheduler.

After momentum reservations and sliding activities settle, local search and
CP-SAT make two deterministic placement passes. If a hold settled earlier, the
first tries rebuilding the remaining science while preserving committed science
and the settled hold times. The second fills unused time while retaining all
selected science collection windows and hold poses, reserving a return slew where
needed. A candidate must improve the finalized objective and pass the existing
recorder, battery, momentum, timing and safety checks. Rejected candidates leave
the selected plan and log unchanged. These are construction passes, separate from
the search iteration budget; their elapsed time is included in the whole schedule.

.. code-block:: python

   from conops import LocalSearchScheduler

   scheduler = LocalSearchScheduler(config, targets, begin, end, time_limit=30.0)
   plan = scheduler.schedule()
   print(scheduler.initial_score, "->", scheduler.score, f"after {scheduler.iterations} changes")

``LocalSearchScheduler`` takes the same arguments as ``PriorityScheduler``, plus:

* ``start_plan``: a plan to start from where it scores higher than the priority-first
  plan, such as the plan a dispatch run of the same requests executed: its science
  entries are decoded in time order, each at its own start, a visit's steps as one,
  and one that cannot be placed there is left out; the search then improves on the
  better of the two starts, so the plan returned scores at least as well as either.
  CP-SAT takes it the same way, each chunk's hint coming from it;
* ``time_limit``: seconds of search after the priority-first plan is built
  (default 10);
* ``max_iterations``: changes to try at most. A run limited only by time depends on
  machine speed; set ``max_iterations`` (and ``seed``) for reproducible plans;
* ``seed``: random seed, defaulting to the configuration's;
* ``neighborhood``: how many positions apart a swap or move can be (default 3);
* ``history_length``: length of the late-acceptance history (default 50);
* ``earliness_weight``: optional fraction of a deadline request's value lost if it starts at
  its deadline rather than at the start of the horizon, or at its earliest start if
  that is later (default 0.0). Values are in [0, 1]; values below 1 keep a late
  snapshot worth more than none. Primary science value ranks first; earlier
  delivery breaks ties.

Ground passes and locked entries stay where the priority-first plan put them.

``scheduler.search_iterations`` and ``scheduler.search_limits`` record every
local-search pass in the latest ``schedule()`` call, including momentum replans.
An ending is ``"iteration budget"``, ``"wall clock"`` or ``"disabled"`` (zero
time or zero requested changes). The scalar ``iterations`` reports only the
last pass; it cannot establish that all earlier passes completed their budgets.
These diagnostics also cover CP-SAT's optional local-search polishing.

**Limitations.** Only requests with a deadline are rewarded for starting early. Each
change is decoded from the point it touches, so a search of a few thousand changes
takes tens of seconds for a day with a few hundred targets.

The notebook ``examples/Local_Search_Scheduler_Example.ipynb`` compares the two schedulers
on a one-day plan, as the number of changes grows, and in rolling-horizon runs.

Optimizing plans with CP-SAT
----------------------------

:class:`~conops.schedulers.CpSatScheduler` builds plans with the CP-SAT constraint solver
from Google's OR-Tools, which is an optional dependency (see :doc:`installation`). It
optimizes the same objective as local search, but chooses which snapshots to observe
and in what order by solving a constraint model rather than by trying changes one at
a time.

The horizon is solved in consecutive ``chunk`` lengths (three hours by default). A
chunk holds the snapshots whose slews start in it; a snapshot may finish in the next.
For each chunk, a candidate is one snapshot of a request in one of its visibility
windows (as many per window as the exposure needs and the window holds), with an
optional arrival time and a collection length between its ``ss_min`` and ``ss_max``.
CP-SAT chooses candidates and their order:

* a circuit through the chosen candidates fixes the order;
* each slew starts on the first simulation step after the task before it ends, and
  once its target is visible; each snapshot finishes within its window;
* collection starts no earlier than the request's ``earliest_start`` and by its
  ``deadline``, though its slew may start before the earliest start;
* ground passes are fixed tasks that snapshots must leave room to slew to;
* a request's snapshots never add up to more than its remaining exposure;
* a cadence target's visits are at least its cadence apart, and after its last one;
* the recorder stays below its planning limit: each candidate's data (its rate for
  its collection, plus its fixed amount, at the observed target's rates, rounded up
  to whole kilobits so the model never counts less than the ledger) goes on the
  recorder in the segment, between contacts, where its collection starts; each
  segment's volume is what entered it after its contact, plus housekeeping and the
  science already planned there, plus the chunk's candidates; what a contact cannot
  remove carries over; and every segment from the chunk's to the end of the horizon
  is kept within the limit, so a candidate is traded against the room it takes from
  everything after it (see `Planning within the recorder`_);
* the objective is merit-weighted science, with the completion deficit at the chunk's
  start and the earliness discount for requests with a deadline and for cadence
  visits.

The battery is in the model too, where the battery limits the plan. The horizon
from the chunk's run to its end is cut into sunlit and eclipse runs. Each candidate
is in the run its arrival falls in, placed directly where its arrival domain spans
one run and by a boolean per run where it spans several, and adds to that run's
energy its net power, its mode's draw less what its panels generate at its
power-optimal roll, less the run's idle power, for its collection and overhead, plus
a typical slew in at the slewing power; what spills past the run's end is counted in
each run after it for the seconds it holds. A run's energy is then its idle power for
its whole length, charging in sunlight at the charging attitude and drawing in
eclipse, plus what the candidates and the already planned activities change; the
deficit carried into each run is bounded below by the previous run's, by zero, and
by the smaller of the recharge floor and the deficit entering the run, and every
run's end must stay within the limit. In an eclipse run everything draws,
so the run's end is its peak; in a sunlit run the deficit can rise and fall within
the run, and the model is linear, so the decoder, which walks the plan exactly, has
the last word: a chunk whose solution does not hold up keeps the priority-first
plan. The priority-first plan is hinted into the run and carry-over variables, so
the solver starts from a feasible solution.

The priority-first plan's snapshots in each chunk are the solver's starting hint,
adjusted where the model's approximate slews need it, so the solver starts from a
feasible solution. Each chunk finishes before the priority-first plan's next slew and
leaves the exposure that plan collects later to it, so the rest of that plan can
always follow. Because the model approximates slews (each target's roll is chosen
before solving), each chunk's order is decoded with the scheduler's exact checks, as in
local search. It is kept if, followed by the rest of the priority-first plan, it
scores at least as well as that plan does from the same point; otherwise, or if the
solver found no solution in its time, the priority-first plan's snapshots for the
chunk are kept. The next chunk is solved from where the kept snapshots leave the
spacecraft. Every plan therefore executes as planned and is never worse than the
priority-first plan; ``solver_chunks_used`` shows which chunks the solver improved.

When a dispatch seed decodes to a better starting plan, that decoded plan is
the incumbent for chunk hints and comparisons. Recorder and battery reservations
for later observations come from its continuation decoded from the current
prefix, rather than from the unrelated priority-first timeline. Recorder
reservations include the actual shortened collection, sequence calibration data,
and contact ingress changes, separately for each store. They subtract the old
current-chunk prefix so its optional replacements are not counted twice. Battery
reservations use the continuation's actual blocks and drive history. A snapshot
that exact decoding cannot place contributes no fixed science load. An accepted
chunk invalidates the old continuation, which is decoded again from the new
prefix before the next chunk.

The exact decoding also applies the rules the model leaves out: visits stay a cadence
clear of locked visits of the same target, ``slew_before_visible`` lets a slew start
before its target rises, and each plan entry's ``merit`` is the value its snapshot has
where it is placed.

.. code-block:: python

   from conops import CpSatScheduler

   scheduler = CpSatScheduler(config, targets, begin, end, solver_time_limit=20.0)
   plan = scheduler.schedule()
   print(scheduler.solver_statuses, scheduler.initial_score, "->", scheduler.score)

``solver_statuses`` is CP-SAT's status for each chunk, ``solver_chunks_used`` whether the
solver's snapshots were kept over the priority-first plan's, and ``solver_limits`` what
ended each chunk's search: ``optimal``, the ``deterministic budget``, the ``wall clock``
or the ``solver`` itself. A chunk model CP-SAT finds invalid is one the scheduler built
wrong, not a search that ran out of time: it raises a ``ValueError`` naming the model's
fault rather than falling back to the priority-first plan.

Limit endings are inferred from the solver's counters. An unfinished search near
both limits is reported conservatively as ``wall clock``, so a possible
load-dependent stop is not labelled deterministic. A completed optimality or
infeasibility proof keeps its solver-proven ending even near the limits.

These three lists describe the final momentum pass. To check every actual solver
call in the latest ``schedule()``, inspect ``solver_search_statuses`` and
``solver_search_limits``. They retain earlier passes even if a later pass finishes
optimally; chunks that need no model contribute no search record.

With one worker and a deterministic budget, a chunk whose compiled model and
solver parameters equal an earlier one's in the same ``schedule()`` reuses that
response instead of searching again. It is labelled ``"reused"`` in
``solver_limits``, counted in ``solver_reused_chunks`` and left out of the search
histories; wall-clock-ended searches are never reused.

``CpSatScheduler`` takes the arguments of ``LocalSearchScheduler``, plus:

* ``solver_time_limit``: seconds CP-SAT may search, shared across the chunks
  (default 20);
* ``solver_deterministic_time``: units of CP-SAT's deterministic time the search may
  take, shared across the chunks, so it ends at the same point every run whatever the
  machine's speed; the wall-clock limit still applies. Set it, with ``workers`` 1 and
  ``seed``, for runs that repeat exactly;
* ``chunk``: length of each chunk (default three hours);
* ``workers``: CP-SAT search workers (default 8);
* ``max_candidates``: candidates per chunk at most (default 120), those of the
  priority-first plan first, then in priority order.

``time_limit`` defaults to 0 here; set it to spend that many seconds improving the
solver's plan by local search afterwards. The plan's metadata records
``"scheduler": "cp_sat"``, and ``solver_score`` and ``solver_seconds`` give the score
and time of the solver's plan before any local search.

**Limitations.** Chunks are solved one after another. A chunk cannot borrow time or
exposure the priority-first plan uses later, so improvements that would need to
rearrange several chunks at once are left to local search. The model's slews are
approximate; the exact decoding corrects them but can drop or shorten a snapshot the
solver chose. With very short limits (well under a second per chunk) the solver may
find nothing, and the plan is the priority-first one.

The notebook ``examples/CP_SAT_Scheduler_Example.ipynb`` compares CP-SAT with local
search on a one-day plan, chunk by chunk, as the planning time grows, and in
rolling-horizon runs.

The scheduling context
----------------------

:class:`~conops.schedulers.SchedulingContext` answers the questions a scheduler asks,
using the models ``DITL`` executes with: slew durations and paths from the real
:class:`~conops.simulation.Slew`, scoped attitude-constraint checks as ``DITL``
records them, the attitude a fresh simulation idles at before its first command,
and the ground passes in the horizon. Future schedulers are built on the same
context so that their plans also execute as planned.

Rolling-horizon replanning
--------------------------

:class:`~conops.ditl.rolling_ditl.RollingHorizonDITL` simulates a mission that is
planned on the ground and replanned periodically. It runs like
:class:`~conops.ditl.ditl.DITL`, but builds its own plan with ``PriorityScheduler`` and
rebuilds it as the simulation runs:

1. **Initial plan.** At the start, a plan is built for the next ``horizon``.
2. **Scheduled replans.** Every ``replan_interval``, the plan is rebuilt. Everything
   already commanded, or due to start within ``commit_lead_time`` (the time a new
   plan takes to reach the spacecraft), is kept, and so are the remaining steps
   of a sequence visit under way at that cutoff, since a visit is taken whole. The
   rest is planned again from where the committed activities leave the
   spacecraft, using each target's remaining exposure.
3. **Targets of Opportunity.** A ToO submitted with
   :meth:`~conops.ditl.rolling_ditl.RollingHorizonDITL.submit_too` joins the target
   pool when it becomes active and goes into the next scheduled plan. If its
   ``deadline`` falls before that plan could start collecting it (its lead time plus a
   worst-case slew and the setup time), a **rapid replan** runs at once. In a rapid
   replan the observation running at the commit cutoff, started or not, is cut short
   there when ``allow_interrupts`` is set, the ToO allows it (``interrupt``, an
   argument of ``submit_too``), the observation's category is ``interruptible``, the
   ToO's value, evaluated now, beats the value frozen onto that observation, the
   ToO would not begin collecting by its deadline with the observation left whole,
   and the value frozen onto the ToO's first snapshot in the replacement plan beats
   the value frozen onto that observation. Both include any `long-range allocation`_'s
   bonus; the replacement plan accounts for the horizon's share of each bin and the
   allocation already collected or committed before valuing the snapshot.
   Otherwise the ToO can start only after the observation ends: the replan first plans
   the horizon with the observation whole, and a ToO that plan collects by its deadline
   waits for the observation, as it does in dispatch, so a cut, which costs the
   observation's slew, settling and setup again, is made only where the deadline needs
   it. A sequence visit is never cut: the ToO waits for it. Science an observation
   has already collected is kept, and its cleanup follows the cut. The cut is kept
   only if the new plan can collect the ToO. If several ToOs need a rapid replan at
   the same time, they are tried highest-ranked first, and the first that outranks
   the observation, needs the cut and can be placed interrupts it. A ToO that may not interrupt does not take the cut
   observation's place either, however it ranks: it is planned in after the
   interrupting ToO, or, if its deadline falls before that, in the next plan.

.. code-block:: python

   from datetime import timedelta

   from conops import RollingHorizonDITL

   ditl = RollingHorizonDITL(
       config,
       targets,
       begin=begin,
       end=end,
       horizon=timedelta(days=1),
       replan_interval=timedelta(hours=12),
       commit_lead_time=timedelta(hours=1),
   )
   ditl.submit_too(
       obsid=1000001, ra=105.0, dec=10.0, merit=500, exptime=900, name="GRB",
       submit_time=begin + timedelta(hours=5),
       deadline=begin + timedelta(hours=6),
   )
   ditl.calc()

   for replan in ditl.replans:
       print(replan.reason.value, replan.kept, replan.dropped, replan.added)
   print(ditl.too_response_times())       # seconds to first science, by obsid
   assert ditl.validate_plan_matches_execution() == []

Pass ``scheduler=LocalSearchScheduler`` or ``scheduler=CpSatScheduler`` (and, for example,
``scheduler_options={"time_limit": 10.0}`` or ``{"solver_time_limit": 10.0}``) to build
each plan by local search or with CP-SAT.

**Results**

* ``ditl.replans`` lists each replan as a
  :class:`~conops.ditl.rolling_ditl.ReplanRecord`: when and why it ran, the commit
  cutoff, how many entries were kept, dropped and added, how many targets did not
  fit, the planning time, any ToO that triggered it or observation it interrupted,
  and how many entries of the run's start plan seeded it. Solver and search
  diagnostics (``solver_statuses``, ``search_limits`` and so on) are on the
  scheduler, not the record.
* ``ditl.too_response_times()`` gives the seconds from each ToO's submission to its
  first science, or None if it was never observed.
* ``ditl.plan`` is the plan that was actually followed: the committed parts of
  every plan. ``validate_plan_matches_execution()`` checks the execution against it.
* Collected science is credited to the targets, so their remaining exposure
  (``exptime``) and ``collected_seconds`` reflect the run, as with a target queue.

Comparing a run with :class:`~conops.ditl.queue_ditl.QueueDITL` dispatch on the same
targets shows what planning ahead gains or costs in science time and ToO response.
A ``RollingHorizonDITL`` instance runs once; create a new one for each simulation.

Long-range allocation
---------------------

:class:`~conops.schedulers.LongRangeAllocator` is a long-range plan: it decides on
which day (or other period) each request should be observed, over a run of days to
months. The short-term scheduling, rolling replans or dispatch, then decides the order
within each day. This is the split between long-range and short-term planning that
observatories use.

It matters because the short-term scheduling looks only hours ahead. On its own, it
spends each day on the best targets available that day, so a target observable for
only part of the run, such as one the Sun will soon cover, or a request due beyond the
horizon, can miss its chance while time goes to targets that could have waited.

The allocator splits the run into bins (a day by default) and decides how much of
each request's remaining exposure to collect in which bin:

* each request can be allocated only the seconds its target is visible in a bin,
  between its earliest start and its deadline, from the same visibility windows the
  schedulers use;
* each bin is expected to hold ``efficiency`` (default 0.75) of its length in science,
  the rest going to slews, setup and ground passes;
* ``reserve`` (default 0.1) of that capacity is kept free for work that isn't known
  yet, such as ToOs. Planned requests are never allocated it. ToOs the simulation has
  received are allocated first and use the reserve before anything else, so a ToO
  that fits in the reserve doesn't push planned requests to later days;
* the allocation is solved as a mixed-integer program with HiGHS, which comes with
  OR-Tools (the optional ``cpsat`` extra; see :doc:`installation`), maximizing
  merit-weighted time. ToOs come first, and their allocation is fixed while the rest
  are solved, so they give up nothing for planned requests. Each level starts from a
  greedy allocation of its requests into the room left, and if the solver finds no
  solution in time, that level and any after it keep the greedy allocation. A request gets either nothing in a bin or at least its
  ``ss_min``, never more than its remaining exposure, and a request with a cadence no
  more than an even share per bin. Requests with a deadline are worth slightly more
  in earlier bins;
* the planned load is spread evenly over the bins as far as visibility allows, so
  every week keeps some slack. This is a tiebreak: it never costs a second of science for less than a
  thousand seconds of better balance;
* re-allocating keeps the previous allocation unless changing it gains something:
  keeping a request's seconds where they were is worth an extra 1%. A ToO that fits
  in the reserve leaves every planned request where it was;
* the data the run generates fits what its ground contacts can downlink. Each bin
  generates housekeeping, at the ``PASS`` rate during its contacts, plus the science
  data of the requests allocated to it: each target's rate for its allocated seconds
  and its fixed amount per observation, once per bin. Its contacts, from the same
  booked ground-station passes the schedulers use, take off what they can, and what they cannot
  is carried on the recorder into the next bin, where it must stay within the
  recorder's planning limit (see `Planning within the recorder`_). The allocation
  starts from what is on the recorder, so a run that begins with a full recorder
  allocates its first day no more data than that day downlinks. High-data science
  then gives way to low-data science where the contacts cannot keep up, rather than
  being allocated and refused day by day. There is no budget without a planning
  limit, or when no request generates data, and nothing is predicted for it then;
  :attr:`~conops.schedulers.Allocation.downlink`, ``housekeeping`` and ``science``
  by bin and :meth:`~conops.schedulers.Allocation.recorder_volumes` report it. A
  mission with named stores (see :doc:`data_management`) is budgeted store by
  store: each bin generates on each store what is routed to it, each store's
  contacts take off only its reserved share of the link, and each store stays
  within its own planning limit, so a request is allocated no more than every
  store it generates data on can take.
  :attr:`~conops.schedulers.Allocation.recorders` reports each store's budget by
  name, and the totals above sum them;
* ``solver="greedy"`` instead takes requests in order of merit, each into
  the bins with the least competing demand, under the same bounds: nothing in a
  bin or at least a snapshot, and no more than an even share of a cadence
  request in any bin. It is quicker but not optimal, is the MILP's starting
  point, and does not need OR-Tools.

The allocation says when each request should be observed, and short-term
scheduling follows it:

* a plan covering several bins plans each request's allocated seconds in the bin
  they are allocated to. Collection starting in the bin counts, up to the seconds
  allocated there; a bin the plan's end cuts short counts pro rata;
* allocated time is worth ``allocation_bonus`` (``bonus`` in the configuration,
  default 0.5) more of its request's value, shown as the ``allocation`` merit term.
  That is the only way the allocation steers scheduling: allocated time competes
  with everything else on merit, so a larger bonus follows the allocation more
  closely, and ``0`` ignores the allocation altogether, so no request is held to
  its bin;
* the rest of a request's exposure, and allocated seconds that don't fit their bin,
  are planned like unallocated requests, by merit, so a plan can work ahead where
  that is worth more than the allocated time it displaces;
* local search and CP-SAT score allocated time the same way, so they improve a plan
  without trading away what the allocation put in a bin;
* every scheduler freezes the value with the bonus onto the entry. Rolling
  replanning compares the ToO's first planned snapshot with the observation it
  would interrupt, using those frozen values (see `Targets of Opportunity`_ above);
* dispatch adds the same bonus to the requests allocated to the current bin, for
  the seconds allocated there that the bin has not yet collected: a snapshot
  only partly covered gets that part of the bonus, and once a request has
  collected its allocation the rest competes at its merit.

A request the allocator hasn't seen, such as a ToO submitted after the last
allocation, is treated as allocated throughout. Rolling runs re-allocate at every
replan and dispatch at the start of every bin, using the exposure still remaining.
A rolling run can instead follow a fixed allocation made elsewhere, such as a weekly
long-range plan (``allocation=``); each replan then counts what has been collected or
committed in each bin against its seconds.

.. code-block:: python

   from datetime import timedelta
   from conops import LongRangeAllocator, RollingHorizonDITL

   allocator = LongRangeAllocator(config, begin, end, bin_length=timedelta(days=1))
   ditl = RollingHorizonDITL(config, targets, begin=begin, end=end, allocator=allocator)
   ditl.calc()
   print(ditl.allocation.seconds[10042])   # seconds allocated to each bin

Pass the same ``allocator`` to :class:`~conops.ditl.QueueDITL` for dispatch, or set
``scheduler.allocation`` in the configuration (see :doc:`configuration`). Schedulers
take the steering as ``allocated``, the seconds each request has in each span of
time, from :meth:`~conops.schedulers.Allocation.allocated`:

.. code-block:: python

   allocation = allocator.allocate(targets, begin.timestamp())
   scheduler = PriorityScheduler(
       config, targets, begin, end,
       allocated=allocation.allocated(
           [t.obsid for t in targets], begin.timestamp(), end.timestamp()
       ),
   )

Comparing scheduling modes
--------------------------

:mod:`conops.benchmark` runs the same scenario through each scheduling mode and
measures them the same way, from telemetry. A
:class:`~conops.benchmark.BenchmarkScenario` provides factories for a fresh
configuration and target pool, since simulations change both, and lists the ToOs
that arrive during the run. The contenders are:

* :func:`~conops.benchmark.dispatch`: ``QueueDITL`` picks each next target;
* :func:`~conops.benchmark.planned`: one plan built up front by a scheduler and
  executed by ``DITL``. A plan built in advance cannot react to ToOs. With
  ``seeded_by_dispatch`` the scenario is first dispatched by the queue and the
  scheduler, a local-search or CP-SAT one, takes the plan that run executed as its
  ``start_plan``, with the scenario's ToOs as requests known in advance, so the plan
  it returns scores at least as well as the dispatch run in the planner's own terms;
  the table then shows both, the dispatch run as the bound the plan must meet;
* :func:`~conops.benchmark.rolling`: ``RollingHorizonDITL`` with a scheduler and
  replanning settings;
* :func:`~conops.benchmark.configured`: whatever the scenario configuration's
  ``scheduler`` section selects (see :doc:`configuration`), built with
  :func:`~conops.ditl.create_ditl`, so a configured run can be measured against
  the explicit modes.

Dispatch and rolling contenders can be steered by a long-range allocator
(``allocation``, the bin length, and ``allocation_reserve``), which their names show
as ``+alloc``.

.. code-block:: python

   from conops.benchmark import (
       configured, dispatch, format_results, planned, rolling, run_benchmark,
   )
   from conops.schedulers import LocalSearchScheduler, PriorityScheduler

   results = run_benchmark(scenario, [
       dispatch(),
       planned(PriorityScheduler),
       planned(LocalSearchScheduler, time_limit=10.0),
       rolling(LocalSearchScheduler, scheduler_options={"time_limit": 10.0}),
       configured(),
   ])
   print(format_results(results))

Each :class:`~conops.benchmark.BenchmarkResult` reports, measured the same way for every
contender:

* science time and merit-weighted science;
* time slewing, idle and in contact, and the number of observations;
* each ToO's response time, and how many started by their deadline;
* how many other requests with a deadline got their whole exposure;
* each program's share of the science collected;
* for targets with a cadence, how far the mean gap between visits missed the requested
  interval, and how many targets were revisited at all;
* planning and run time, and plan/execution mismatches.

A contender that fails is reported with its error instead of stopping the benchmark:
the table shows the error's type, and the full message is listed below it.

Standard scenarios
^^^^^^^^^^^^^^^^^^

:mod:`conops.benchmark.scenarios` provides seven scenarios, each stressing a different
part of scheduling. All use one low-Earth orbit from a TLE, Sun and Earth-limb
avoidance, the default ground stations, a battery that never limits operations (the
spacecraft has no solar panels, so the battery's recharge alerts are turned off rather
than letting it drain into emergency charging), and seeded random targets:

* ``baseline``: a day of 200 targets and one ToO with a one-hour deadline;
* ``too-heavy``: eight ToOs across the day, half urgent (merit 1000, deadlines of 30
  minutes to 2 hours) and half routine (merit 500, 4 to 12 hours);
* ``oversubscribed``: 600 targets requesting far more time than the day holds, a third
  of them with deadlines;
* ``cadence``: twelve monitoring targets wanting a visit every four hours, and two
  survey programs with equal time shares but different merit, with the cadence and
  completion-deficit merit terms switched on;
* ``multi-day``: three days, 400 targets and a ToO a day, for replanning over a long
  run;
* ``long-range``: a week of 300 targets, half with deadlines spread across it, two
  programs by the Sun's avoidance zone ("Early" targets that the Sun covers as the
  week goes on and "Late" ones it uncovers), and 10 ToOs arriving through the week,
  alternately due within hours and within days, for long-range allocation;
* ``program``: two days with the structure of an observing campaign: deep fields
  observed in resumable snapshots with per-category setup and cleanup budgets,
  campaign targets visited as sequences of steps in visit windows of their own and
  not interruptible, monitoring targets with a cadence, a pool of fillers, twice-daily
  calibration blocks that may slide, a fixed maintenance window and a ToO a day with a
  four-hour response, with base merits in bands wider than the dynamic merit terms
  and no ground stations. It is the scenario the dispatch-seeded plans are measured
  against the dispatch queue on.

``scripts/benchmark_schedulers.py`` runs the standard contenders on one scenario or all of
them, with rolling replans every six hours (or four times in a shorter run) and a
30-minute commit lead time. Runs of two days or more also compare dispatch and rolling
steered by an allocator with one-day bins::

   uv run python scripts/benchmark_schedulers.py --scenario all --time-limit 10


Cross-process dispatch verification
-----------------------------------

A seed alone does not establish repeatability. From the repository root, capture
identical inputs and run dispatch in fresh Python processes::

   PYTHONPATH=. .venv/bin/python scripts/check_program_repeatability.py \
       --config mission.yaml --program program.json --ephemeris orbit.e \
       --output out/repeatability --hash-seeds 2029 2029 1

The destination must be new, preserving earlier results. Initialize the cached
Earth-orientation provider before capture. Moving targets must already carry
saved tracks; this command does not refresh them. The first two workers load the
same saved program; subsequent workers save and reload it before execution.
The default uses analytic planetary models; supply ``--planetary-kernel`` for an
explicit SPICE kernel. Each worker records the loaded EOP data, source hashes,
dependency versions and actual input hashes. The runtime fingerprint also covers
the verification driver. Before execution, each worker checks the runtime and
inputs against the captured manifest; after execution it checks them again.
A checkout, dependency or input change fails verification even if all workers
otherwise agree. Changes detected after execution are retained in the failed
run record.

``conops.benchmark.reproducibility.execution_record`` retains exact entries,
decisions, telemetry, ToOs and science reports. ``compare_runs`` reports the
first differing value and event, without rounding away timestamps or attitudes.
Entry and ToO times are recorded as exact Unix seconds, not as the ISO strings
a saved plan holds, which resolve only microseconds. A program built in memory
can therefore differ from its saved and loaded copy where a time has more than
microsecond precision, since saving rounds it: compare two built programs, or
two loaded ones.
Equality passes only for complete, valid runs with identical provenance; two
identical failures do not pass. Exceptions retain their original diagnostic
state rather than replacing it with validation of an unfinished plan. This
checks dispatch and saved-program round trips; it does not establish planned-run
science quality or solver repeatability.
