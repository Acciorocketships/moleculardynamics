"""MD with staged protocol, dual-rate logging, live guards, walltime budget.

Positions are never wrapped -- wrapping corrupts MSD silently. Nothing here
calls a wrap/modulo function on positions during propagation; standard_cell()
normalizes the *input* structure once, before any dynamics step, and that is
the only wrap in the whole module (see tests/test_dynamics.py's
test_positions_never_wrapped for an empirical check of that invariant, not
just a comment claiming it).
"""
from __future__ import annotations
import json
import time
import numpy as np
import ase.io
from ase.calculators.calculator import PropertyNotImplementedError
from ase.constraints import FixCom
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.md.verlet import VelocityVerlet
from .guards import GuardConfig, GuardEngine
from .models import get_calculator, get_spec
from .relax import as_atoms
from .results import (Provenance, RunDir, RunFailure, SCALAR_FIELDS, Trajectory,
                      guard_scalar_row)
from .structure import (CellTooSmallError, ensure_min_image, standard_cell,
                        without_fixcom)
from .units import FS, KB, pressure_from_stress


class _Stop(Exception):
    """Raised inside an attached observer to abort a run() at the walltime
    budget. Caught only in md(); anything else keeps propagating."""


class _GuardStop(Exception):
    """Raised inside an attached observer when a guard trips mid-run."""

    def __init__(self, trip):
        self.trip = trip


def _scalar_row(step, time_fs, stage, atoms) -> dict:
    """Build one row matching SCALAR_FIELDS exactly (name and count).

    The guard-relevant fields (epot_ev, vol_A3, com_speed and the three
    cell angles) come from results.guard_scalar_row -- the single shared
    definition of what GuardEngine.check_scalars consumes. relax() builds
    its own guard row from that same function, so the two callers cannot
    drift apart on field names or on how com_speed is computed. This
    function adds the MD-only columns on top.

    Temperature MUST go through xtal.units.KB, never a hardcoded Boltzmann
    literal -- all physical constants live in units.py so nothing can drift
    out of sync with it. Pressure MUST go through units.pressure_from_stress
    for the same reason: duplicating "-mean(stress[:3])/GPa" inline here
    would be a second, independently-maintained copy of that formula.

    get_stress(include_ideal_gas=True), NOT the bare configurational stress:
    the calculator alone only reports the virial (potential) contribution.
    "Pressure" as any barostat (and any user checking whether NPT held their
    target) means the FULL instantaneous pressure, virial plus the kinetic
    (ideal-gas) term -- exactly what ase.md.melchionna.MelchionnaNPT itself
    balances against externalstress via its own
    stresscalculator() = atoms.get_stress(include_ideal_gas=True). Logging
    the configurational-only stress under-reports pressure by a systematic
    margin at any nonzero temperature (measured ~7% low at a 5 GPa target)
    -- silently answering "did NPT hold my target pressure?" with the wrong
    number. This affects every ensemble's logged press_GPa, not just NPT's:
    NVE/NVT have no target pressure to hold, but the same physical
    definition of pressure applies to their logged column too.
    """
    row = guard_scalar_row(atoms)
    ekin = float(atoms.get_kinetic_energy())
    try:
        press = pressure_from_stress(atoms.get_stress(include_ideal_gas=True))
    except PropertyNotImplementedError:
        press = float("nan")
    row.update(step=step, time_fs=time_fs, stage=stage, ekin_ev=ekin,
               temp_K=ekin / (1.5 * KB * len(atoms)), press_GPa=press)
    return row


class _Logger:
    """Streams scalars every step (buffered, crash-safe), frames every
    sample_interval, and runs guards. user_view converts running atoms back
    to the user's orientation (identity for NVE/NVT; npt_flip for NPT)."""

    def __init__(self, run_dir: RunDir, engine: GuardEngine, atoms, *,
                 timestep_fs, sample_interval, save_velocities, user_view,
                 deadline, flush_every=1000, flush_seconds=10.0):
        self.rd = run_dir
        self.engine = engine
        self.atoms = atoms
        self.dt = timestep_fs
        self.sample = sample_interval
        self.user_view = user_view
        self.deadline = deadline
        self.step = 0
        self.stage = 0
        self.buffer: list[str] = []
        self.flush_every = flush_every
        # Also flush on wall-clock, not just row count. With EMT, 1000 rows is
        # seconds; with an MLIP at ~7 s/step it is two hours during which
        # scalars.csv stays empty and there is no way to watch a run except
        # frames.traj. Measured on a real Cu(acac)2 run 2026-08-26.
        self.flush_seconds = flush_seconds
        self._last_flush = time.monotonic()
        self.save_velocities = save_velocities
        self.traj = ase.io.Trajectory(run_dir.frames_traj, "w")
        with open(run_dir.scalars_csv, "w") as fh:
            fh.write(",".join(SCALAR_FIELDS) + "\n")

    def flush(self):
        self._last_flush = time.monotonic()
        if self.buffer:
            with open(self.rd.scalars_csv, "a") as fh:
                fh.writelines(self.buffer)
            self.buffer.clear()

    def persist_frame(self, ua) -> None:
        """Strip FixCom and (if save_velocities is False) zero momenta,
        then write to the trajectory -- the exact treatment every
        persisted frame gets, whether written at normal sample cadence,
        as an in-run offending frame, or by md()'s own mandatory
        post-loop final check (review round 3). Factored out of __call__
        so all three call sites share one definition of "a persisted
        frame" rather than three copies of the same three lines.
        """
        frame = without_fixcom(ua)
        if not self.save_velocities:
            frame.set_momenta(np.zeros((len(frame), 3)))
        self.traj.write(frame)

    def observer(self, dyn):
        """Bind this logger to one Dynamics instance as an attach() target.

        ASE calls an interval=1 observer once before any step is taken
        (dyn.nsteps == 0) and once after every subsequent step, so
        dyn.run(N) fires the callback N+1 times -- confirmed empirically
        against this ASE version, not assumed from docs. The pre-step call
        reports a state this logger either already recorded (the previous
        stage's final call, for the production dyn created right after
        warmup) or never should record (the pristine post-init state, for
        which no MD step has occurred yet). Skipping it is what makes
        warmup_steps + steps produce exactly that many logged rows, with
        the stage boundary landing exactly at warmup_steps.
        """
        def _cb():
            if dyn.nsteps == 0:
                return
            self()
        return _cb

    def __call__(self):
        self.step += 1
        ua = self.user_view(self.atoms)
        row = _scalar_row(self.step, self.step * self.dt, self.stage, ua)
        # Iterate SCALAR_FIELDS explicitly -- Trajectory.scalars reads the
        # CSV header positionally, so column order is a hard contract, not
        # an accident of dict insertion order.
        self.buffer.append(",".join(f"{row[k]:.10g}" for k in SCALAR_FIELDS) + "\n")
        now = time.monotonic()
        if (len(self.buffer) >= self.flush_every
                or now - self._last_flush >= self.flush_seconds):
            self.flush()

        trip = self.engine.check_scalars(self.step, row)
        frame_written = False
        if trip is None and self.step % self.sample == 0:
            # persist_frame() both copies (so the live, still-running
            # self.atoms is never mutated) and strips any internal FixCom
            # constraint -- persisted frames must come back clean, since
            # Trajectory.last_atoms()/.frames() read straight from this
            # file and a stale FixCom would silently corrupt any later
            # atoms.set_velocities() call downstream of them.
            self.persist_frame(ua)
            frame_written = True
            trip = self.engine.check_frame(self.step, ua)
        if trip is not None:
            # Flush buffered scalars and save the offending frame BEFORE
            # raising, so a guard trip still leaves a readable partial
            # record on disk. If check_frame is what tripped, the frame
            # written immediately above (with save_velocities already
            # applied) IS the offending frame -- check_frame only inspects,
            # it never advances the dynamics, so the state hasn't changed
            # since that write. Writing again here would duplicate it
            # (inflating n_frames, making last_atoms() return a stale
            # duplicate) and, worse, bypass save_velocities entirely since
            # this second copy was never zeroed.
            self.flush()
            if not frame_written:
                self.persist_frame(self.user_view(self.atoms))
            raise _GuardStop(trip)

        if self.deadline is not None and time.monotonic() > self.deadline:
            self.flush()
            raise _Stop

    def close(self):
        self.flush()
        self.traj.close()


def md(x, model: str, *, ensemble: str = "NPT", T: float = 300.0, P: float = 0.0,
       steps: int = 50_000, timestep: float = 1.0, warmup_steps: int = 5_000,
       sample_interval: int = 100, save_velocities: bool = True, seed=None,
       name: str | None = None, runs_base="runs", max_walltime: float | None = None,
       guard_config: GuardConfig | None = None, ttime: float = 25.0,
       ptime: float = 100.0, bulk_modulus_guess: float = 30.0, d3: bool = False,
       device: str = "cpu", dtype: str = "float64",
       init_velocities: bool = True) -> Trajectory | RunFailure:
    """Staged MD: optional Langevin NVT warmup (stage 0), then NVE/NVT/NPT
    production (stage 1). Scalars are logged every step; configurations
    every sample_interval steps. Guards run live and can stop the run early
    (returns RunFailure); a wall-time budget can also stop it early (still
    returns a Trajectory, with summary()["stopped_reason"] == "walltime").

    check_frame (which includes the coordination guard) only ever runs at
    sample_interval cadence during the run itself -- so after the run loop
    exits normally or via a walltime stop (not a guard trip, which already
    has a definitive answer), the true final production geometry gets one
    more mandatory, unconditional check_frame call, exactly mirroring
    relax()'s own guaranteed final check. Without it, a change appearing
    only after the last sampled frame (a blind tail up to sample_interval
    steps long, or the WHOLE run if it produced zero or one sampled frames)
    would never be checked at all. That final call also overrides the
    coordination guard's persistence requirement to 1: persistence exists
    to filter flicker across FUTURE observations, and there is none coming
    after this one.

    md() never resizes the input. If the cell is too small for `model`'s
    interaction cutoff (minimum perpendicular width < 2*cutoff + 0.5 A), a
    RunFailure naming the `min_image` guard is returned instead -- the same
    refusal relax() gives on the same structure, and for the same reason:
    energy is extensive, so silently supercelling would silently change
    every extensive quantity in the result and make the reported cell
    parameters describe a different structure than the one passed in. To
    fix it, load with structure.load(path, cutoff=...) (which supercells at
    load time, where it is explicit and lands in provenance) or call
    structure.make_supercell(atoms, reps) yourself.

    ensemble="NPT" runs flexible-cell NPT (ase.md.npt.NPT, i.e. combined
    Nose-Hoover thermostat + Parrinello-Rahman barostat): both the size AND
    shape of the cell respond to the target pressure. Internally this runs
    on an upper-triangular flipped copy of `atoms` (see structure.npt_flip
    and _make_npt below); every scalar row and every stored frame is
    converted back to the user's orientation before it is written, so a, b,
    c keep their crystallographic identity throughout.
    """
    if ensemble not in ("NVE", "NVT", "NPT"):
        raise ValueError(f"unknown ensemble {ensemble!r}")

    atoms = standard_cell(as_atoms(x))
    # A prior md() call (init_velocities=True) may have left an active
    # FixCom on this exact structure -- Atoms.copy() and the trajectory/
    # extxyz round-trip both carry it forward. It must not survive into
    # THIS call: this call's own init_velocities setting decides whether a
    # FixCom gets (re-)applied below, not whatever the input happened to
    # be carrying.
    atoms = without_fixcom(atoms)
    spec = get_spec(model)
    cfg = guard_config or GuardConfig()
    seed = int(np.random.default_rng().integers(2**31)) if seed is None else int(seed)
    rng = np.random.default_rng(seed)

    provenance = Provenance.collect(
        atoms, model=model,
        params={"op": "md", "ensemble": ensemble, "T": T, "P": P, "steps": steps,
                "timestep": timestep, "warmup_steps": warmup_steps,
                "sample_interval": sample_interval, "ttime": ttime, "ptime": ptime,
                "bulk_modulus_guess": bulk_modulus_guess, "d3": d3,
                # These four all change what actually ran, and none of them
                # used to be recorded (review CRITICAL 3): init_velocities
                # decides whether there is a Maxwell-Boltzmann draw and a
                # FixCom at all -- materially different physics --
                # save_velocities decides whether the trajectory can ever
                # support VDOS/transport analysis, max_walltime decides
                # whether "the run ended" means "it finished", and
                # guard_config decides whether ANY of the correctness net
                # was armed.
                "init_velocities": init_velocities,
                "save_velocities": save_velocities,
                "max_walltime": max_walltime,
                "guard_config": cfg.to_provenance()},
        seed=seed, device=device, dtype=dtype)

    # md() does not resize the structure it is handed -- exactly like
    # relax() (see its docstring for the full argument: energy is
    # extensive, so a silent supercell silently changes every extensive
    # quantity in the result, and the reported cell parameters stop
    # describing the structure the caller passed in). This used to call
    # ensure_min_image with the default auto=True, so 32 atoms at 7.20 A
    # came back as a completed run with provenance natoms=256 and a
    # reported a = 14.400 A while relax() on the identical input refused.
    #
    # Gated on the min_image guard's own mode so the two paths stay
    # consistent: at "fail" (the default) refusing here is just the same
    # verdict the GuardEngine would reach, reached before doing thousands
    # of steps of pointless work; at "warn"/"off" the caller has
    # explicitly taken responsibility, so the run proceeds and the engine
    # handles it exactly as it does in relax().
    #
    # margin=cfg.min_width_margin, NOT ensure_min_image's own default
    # (0.5): GuardEngine.check_frame always computes its min-image
    # threshold as 2*cutoff + cfg.min_width_margin, so this entry check
    # must use the same effective margin or it can disagree with
    # check_frame (and with relax(), which only ever goes through
    # check_frame/check_final) on the exact same structure whenever a
    # caller sets a non-default min_width_margin.
    if cfg.mode_of("min_image") == "fail":
        try:
            ensure_min_image(atoms, spec.cutoff, margin=cfg.min_width_margin,
                             auto=False)
        except CellTooSmallError as exc:
            return RunFailure(
                guard="min_image", step=0,
                message=(f"{exc}. md() does not resize the structure you pass "
                         "it: load it with structure.load(path, cutoff=...) "
                         "(which supercells at load time, where it is explicit "
                         "and provenance-visible) or call "
                         "structure.make_supercell(atoms, reps) yourself."),
                atoms=atoms.copy(), provenance=provenance)

    run_dir = RunDir.create(name or f"md-{ensemble.lower()}", base=runs_base)
    provenance.write(run_dir.provenance_json)
    ase.io.write(str(run_dir.input_extxyz), atoms)

    atoms.calc = get_calculator(model, device=device, dtype=dtype, d3=d3)
    if init_velocities:
        MaxwellBoltzmannDistribution(atoms, temperature_K=T, rng=rng)
        Stationary(atoms)   # mandatory COM zeroing; NO ZeroRotation under PBC
                             # -- rigid rotation is not a free mode under PBC.
        # FixCom then holds that zero exactly for the rest of the run:
        # adjust_momenta zeroes COM velocity every step, and
        # adjust_positions recomputes the center of mass from the CURRENT
        # state each step and shifts new positions to match it -- not a
        # value cached once at attach time -- which nets out, over the
        # whole run, to pinning the COM at wherever it was the moment this
        # constraint was attached (checked against ASE's actual source,
        # not assumed). Needed alongside fixcm=False on the Langevin
        # thermostats below:
        # Stationary() only zeroes COM once, but Langevin's independent
        # per-atom random kicks are a real random walk in COM velocity
        # (measured: ~0.007 native-units COM speed over 5000 steps on the
        # shared Cu fixture without this constraint -- 36% of the guard
        # threshold, so it would NOT reliably trip the com_drift guard) and
        # VelocityVerlet then conserves whatever COM momentum it inherits
        # EXACTLY, so an uncaught drift compounds into genuine bulk
        # translation (a "flying ice cube") over a full production run --
        # exactly the failure Stationary() and the com_drift guard exist to
        # prevent. ASE's own recommended fix for fixcm=True's deprecation
        # is fixcm=False together with FixCom, not fixcm=False alone.
        #
        # Scoped to init_velocities=True only, deliberately: FixCom's
        # adjust_momenta actively zeroes whatever COM velocity currently
        # exists, every step. Applying it unconditionally would silently
        # erase a caller-supplied nonzero COM velocity (init_velocities=
        # False) before the com_drift guard -- or anything else -- ever
        # gets to see it, curing exactly the condition that guard exists to
        # catch instead of reporting it. A caller who explicitly supplies
        # velocities is asserting they know what they're doing with them.
        #
        # This scoping story is complete for NVE/NVT, but NOT for NPT:
        # ase.md.melchionna.MelchionnaNPT.__init__ calls its own
        # zero_center_of_mass_momentum() unconditionally, at integrator
        # construction time, regardless of FixCom or init_velocities. So
        # under ensemble="NPT" any initial COM velocity -- caller-supplied
        # or not -- is silently zeroed by ASE itself before the first
        # production step ever runs, and com_drift can never fire there
        # (pinned by tests/test_npt.py's test_npt_com_drift_guard_is_inert).
        # That is ASE's own COM handling for this specific integrator, not
        # something xtal works around or should: FixCom's scoping logic
        # above genuinely doesn't apply to NPT, it's just moot for it.
        #
        # set_constraint() REPLACES the whole constraint list (confirmed
        # against ASE source), not appends -- passing bare FixCom() here
        # would silently discard any other constraint already on this
        # structure (a user's FixAtoms, surviving the without_fixcom()
        # strip above precisely because it isn't a FixCom). Rebuild the
        # full list explicitly instead.
        atoms.set_constraint(atoms.constraints + [FixCom()])

    engine = GuardEngine(cfg, cutoff=spec.cutoff, temperature_K=T, atoms0=atoms)
    deadline = None if max_walltime is None else time.monotonic() + max_walltime
    logger = _Logger(run_dir, engine, atoms, timestep_fs=timestep,
                     sample_interval=sample_interval,
                     save_velocities=save_velocities,
                     user_view=lambda a: a, deadline=deadline)

    stopped_reason = None
    guard_trip = None
    try:
        try:
            if warmup_steps > 0:
                run_dir.log_event(f"warmup: Langevin NVT {warmup_steps} steps @ {T} K")
                # fixcm=False: ASE's fixcm=True re-centers every step, which
                # this ASE version's own FutureWarning says does not strictly
                # sample the correct NVT distribution and is deprecated. COM
                # zeroing already happened once, above, via Stationary(), and
                # is now also enforced continuously by the FixCom constraint
                # set above; any residual drift is the live com_drift guard's
                # job to catch, not a biased per-step correction's.
                warm = Langevin(atoms, timestep=timestep * FS, temperature_K=T,
                                friction=0.01 / FS, rng=rng, fixcm=False)
                warm.attach(logger.observer(warm), interval=1)
                warm.run(warmup_steps)

            logger.stage = 1
            engine.set_volume_reference(atoms.get_volume())
            # Arm the cell-shape guard here too, and only here: relax() must
            # not have it (a relaxation is supposed to change cell shape).
            # Reference is the post-warmup cell, so equilibration from the 0 K
            # structure is already absorbed and is not counted as distortion.
            engine.set_cell_reference(
                logger.user_view(logger.atoms).cell.cellpar())
            # Spec section 9 scopes the per-step |dE| > 0.05 eV/atom trip to
            # PRODUCTION; Langevin warmup's stochastic kicks are not the
            # fixed-timestep conservative dynamics that threshold describes.
            # Armed explicitly here rather than inferred from "_v0 is not
            # None" as it once was -- that coupling was accidental, and it
            # broke the moment relax() needed a volume reference without
            # the jump guard (see GuardEngine._energy_jump_armed).
            engine.arm_energy_jump()
            run_dir.log_event(f"production: {ensemble} {steps} steps")

            if ensemble == "NVE":
                dyn = VelocityVerlet(atoms, timestep=timestep * FS)
            elif ensemble == "NVT":
                dyn = Langevin(atoms, timestep=timestep * FS, temperature_K=T,
                               friction=0.01 / FS, rng=rng, fixcm=False)
            else:
                dyn = _make_npt(atoms, logger, T=T, P=P, timestep=timestep,
                                ttime=ttime, ptime=ptime,
                                bulk_modulus_guess=bulk_modulus_guess)
            dyn.attach(logger.observer(dyn), interval=1)
            dyn.run(steps)
        except _GuardStop as stop:
            guard_trip = stop.trip
        except _Stop:
            stopped_reason = "walltime"
            run_dir.log_event("stopped: walltime budget reached")

        if guard_trip is None:
            # check_frame above only ever ran at sample_interval cadence
            # (see _Logger.__call__) -- with the default sample_interval=
            # 100, a change first appearing anywhere in the last <100
            # production steps was previously invisible, and a run
            # producing zero or one sampled frames had NO coordination
            # enforcement at all. Mirrors relax()'s own mandatory final
            # check (xtal/relax.py, via GuardEngine.check_final -- see its
            # docstring for why persistence is bypassed here): the true
            # final geometry, whether the run finished normally or was cut
            # short by the walltime budget, must always be checked once,
            # unconditionally.
            final_atoms = logger.user_view(logger.atoms)
            final_trip = engine.check_final(logger.step, final_atoms)
            if final_trip is not None:
                guard_trip = final_trip
                # Review round 3: this final check lives outside
                # _Logger.__call__, so unlike an in-run trip (which
                # __call__ always persists before raising -- see I2 /
                # test_guard_trip_does_not_duplicate_frame_and_honors_
                # save_velocities) nothing had written this offending
                # frame to disk. frames.traj -- the crash-safe on-disk
                # record a caller inspects after a failure -- must end at
                # the SAME geometry this trip is reported against, not one
                # sample_interval short of it (exactly the class of trip
                # this round's final check newly makes detectable: ones
                # visible only in the previously-blind tail).
                #
                # Skip the write ONLY if a frame for this exact step
                # already exists: logger.step landing on a
                # sample_interval multiple means _Logger.__call__'s own
                # periodic write already persisted this identical geometry
                # during the run itself (unconditionally, before that same
                # call's own check_frame ever ran) -- writing it again
                # would duplicate it, exactly like the in-run path above
                # already guards against via `frame_written`. logger.step
                # == 0 can only happen if no observer call ever ran at all
                # (e.g. warmup_steps=steps=0), in which case no frame
                # exists yet regardless of the modulo.
                already_written = (logger.step > 0
                                   and logger.step % logger.sample == 0)
                if not already_written:
                    logger.persist_frame(final_atoms)
    finally:
        # Scalars are buffered (flush_every=1000) and the trajectory file
        # handle stays open for the whole run, so ANY exit path -- a guard
        # trip, a walltime stop, or a completely unexpected exception (e.g.
        # an unimplemented ensemble raising after a full warmup phase has
        # already run, as ensemble="NPT" itself used to before this task)
        # -- must flush the buffer and close the trajectory, or up to
        # flush_every rows of already-computed data are silently destroyed
        # rather than left as the crash-safe partial record the design spec
        # promises. Anything not a _GuardStop/_Stop still propagates
        # normally after this finally block runs.
        logger.close()

    if guard_trip is not None:
        run_dir.log_event(f"GUARD TRIP {guard_trip.guard}: {guard_trip.message}")
        run_dir.result_json.write_text(json.dumps(
            {"status": "failed", "guard": guard_trip.guard,
             "step": guard_trip.step, "message": guard_trip.message}))
        # logger.user_view(logger.atoms), NOT bare `atoms`: for NVE/NVT these
        # are the same object (user_view is identity, logger.atoms IS atoms),
        # but under NPT `atoms` stops propagating the moment _make_npt
        # returns -- logger.atoms is repointed at the flipped copy that
        # actually runs, and only logger.user_view converts its CURRENT
        # state back to the user's orientation. Returning bare `atoms` here
        # would silently hand back the pre-production (pristine, post-warmup)
        # state under NPT while claiming it's the structure that tripped the
        # guard -- e.g. a volume_drift trip reporting a returned structure
        # whose volume exactly equals the reference it supposedly drifted
        # from, actively misleading anyone inspecting RunFailure.atoms to
        # see what went wrong.
        return RunFailure(guard=guard_trip.guard, step=guard_trip.step,
                          message=guard_trip.message,
                          atoms=without_fixcom(logger.user_view(logger.atoms)),
                          provenance=provenance, run_dir=run_dir)

    for w in engine.warnings:
        run_dir.log_event(f"WARN {w}")
    run_dir.result_json.write_text(json.dumps(
        {"status": "completed", "stopped_reason": stopped_reason,
         "steps_done": logger.step}))
    return Trajectory(run_dir)


def _make_npt(atoms, logger, *, T, P, timestep, ttime, ptime, bulk_modulus_guess):
    """Build the flexible-cell NPT integrator and repoint `logger` at it.

    ase.md.npt.NPT (Melchionna's combined Nose-Hoover/Parrinello-Rahman
    dynamics) requires an upper-triangular cell (raises NotImplementedError
    at initialize() otherwise); rotating the user's structure to satisfy
    that would introduce floating-point error and scramble which axis is
    "a". Instead the integrator runs on structure.npt_flip(atoms) -- a
    bit-exact involution (axis relabel (a,b,c)->(c,b,a), coordinate
    relabel (x,y,z)->(z,y,x), pure index reversal, no arithmetic) -- and
    `logger` is repointed at that flipped copy with user_view set to
    npt_flip-derived conversion, so every logged scalar row and every
    stored frame is converted back to the user's orientation before it is
    written (see _npt_user_view below).

    `flipped` takes over `atoms`'s already-live calculator rather than
    getting a second one of its own: `atoms` is never evaluated again once
    this function returns (only `flipped` propagates through dyn.run()), so
    a second get_calculator(...) call here would just double model
    residency -- and, for GPU-resident MACE-class models, GPU memory -- for
    the whole production run with nothing ever using the first copy. A
    calculator instance holds no orientation-specific state (it computes
    energy/forces/stress from whatever Atoms it's asked about, validating
    that Atoms' current state itself), so handing the same instance over is
    correct, not just economical.
    """
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.md.npt import NPT as _ASE_NPT
    from .structure import npt_flip
    from .units import to_ase_pressure

    flipped = npt_flip(atoms)
    flipped.calc, atoms.calc = atoms.calc, None

    def _npt_user_view(a):
        """logger.user_view for NPT: flip the running (flipped) atoms back
        to the user's crystallographic orientation, and reattach the
        calculator results that flip loses.

        Empirically confirmed: ase.Atoms.copy() (which npt_flip uses
        internally) builds a bare new Atoms and never carries over .calc
        -- so without this, ua.get_potential_energy() in _scalar_row, and
        the force-max guard in GuardEngine.check_frame (which reads
        atoms.calc.results["forces"]), both raise "Atoms object has no
        calculator" on the very first logged production step. Forces are
        Cartesian vectors, so they flip exactly like positions/velocities
        (component reversal x<->z); the stress Voigt 6-vector
        [xx,yy,zz,yz,xz,xy] needs the matching index permutation for that
        axis swap: [zz,yy,xx,xy,xz,yz] (indices [2,1,0,5,4,3] -- verified
        against the full 3x3 tensor transform, not just asserted). Every
        quantity actually consumed downstream (epot, trace-based pressure,
        max|F|) happens to be invariant under any axis permutation anyway,
        but permuting properly here keeps this a general, correct
        contract rather than one that only works by accident.

        Stored stress is the bare configurational value (a.get_stress(),
        default include_ideal_gas=False), deliberately NOT the ideal-gas-
        inclusive one: _scalar_row calls ua.get_stress(include_ideal_gas=
        True) on the returned `ua`, and Atoms.get_stress adds the kinetic
        (ideal-gas) term itself, computed fresh from whatever momenta `ua`
        carries (which npt_flip already flipped consistently with
        positions). Storing the ideal-gas-inclusive value here too would
        double-count that kinetic contribution.
        """
        epot = float(a.get_potential_energy())
        forces = a.get_forces()
        kwargs = {"energy": epot, "forces": forces[:, ::-1]}
        try:
            kwargs["stress"] = a.get_stress()[[2, 1, 0, 5, 4, 3]]
        except PropertyNotImplementedError:
            pass
        ua = npt_flip(a)
        ua.calc = SinglePointCalculator(ua, **kwargs)
        return ua

    logger.atoms = flipped
    logger.user_view = _npt_user_view
    # MelchionnaNPT.__init__ (below the deprecated ase.md.npt.NPT alias)
    # calls its own zero_center_of_mass_momentum() unconditionally here, at
    # construction time -- regardless of FixCom or init_velocities. Any
    # initial COM velocity on `flipped` is silently zeroed by ASE itself
    # before the first production step runs, which means the com_drift
    # guard can never fire under NPT (pinned by
    # tests/test_npt.py::test_npt_com_drift_guard_is_inert): COM control
    # under this integrator is ASE's, not this module's, and that is not
    # something to work around here.
    return _ASE_NPT(flipped, timestep=timestep * FS, temperature_K=T,
                    externalstress=to_ase_pressure(P), ttime=ttime * FS,
                    pfactor=(ptime * FS) ** 2 * to_ase_pressure(bulk_modulus_guess))
