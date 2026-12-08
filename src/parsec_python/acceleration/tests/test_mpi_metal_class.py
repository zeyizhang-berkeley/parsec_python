"""The bulk-metal class rule on the MPI full-SCF runner (defect L1 of the paper measurements).

The runner dropped ``Mixing_Preconditioner: auto``'s class rule (``Mixer/metal_class.py``) because the rule's check
needs a second density of the states, the LDOS, and the runner's density command releases the orbitals of the solve
with the density it builds.  Since 2026-12-07 the SCF loop announces an iteration whose check will ask for one and
the ranks keep the orbitals through that density; so fcc Al without symmetry, which diverges with the plain mixer on
16 GPUs, takes Kerker's filter there as it does in one process.

The threaded protocol of ``test_mpi_scf`` stands for the ranks (no MPI, no CUDA).
"""

from __future__ import annotations

from dataclasses import replace
import os
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

from parsec_python.acceleration.experimental.mpi_scf import MPISCFError, MPISymmetryDensityBuilder
from parsec_python.acceleration.tests.test_mpi_scf import _Comm, _World, _make_solver
from parsec_python.Eigensolvers.eigval import EigvalSettings
from parsec_python.Mixer.ldos_preconditioner import hold_orbitals_for_ldos, release_held_orbitals
from parsec_python.Mixer.metal_class import BulkMetalClass, bulk_metal_mixer
from parsec_python.Mixer.preconditioner import PreconditionedMixer
from parsec_python.models import MixingSettings, SCFSettings
from parsec_python.tests.unit.test_metal_class import _Grid, _free_electron_levels


class _Mixer:
    """The plain mixer the rule wraps: it records the residuals it is given."""

    def __init__(self):
        self.steps = []
        self.resets = 0

    def mix(self, input_potential, output_potential, *, iteration=None):
        self.steps.append((np.asarray(input_potential).copy(), np.asarray(output_potential).copy()))
        return np.asarray(input_potential) + 0.3 * (np.asarray(output_potential) - np.asarray(input_potential))

    def reset(self):
        self.resets += 1


#: An Al-like free-electron metal in a cube (the fixture of ``tests/unit/test_metal_class.py``): its plain step is
#: unstable, so a check of it asks for an LDOS.
EDGE = 30.6
ELECTRONS = 768.0


def _cubic_grid(points=16, edge=EDGE):
    """A cubic bulk grid for the class rule (the ``_Grid`` of ``tests/unit/test_metal_class.py``)."""

    return _Grid(np.eye(3) * edge, (points, points, points))


class ClassRuleOnARunnerBuilderTests(unittest.TestCase):
    """``bulk_metal_mixer`` with a density builder that builds one density per solve."""

    def _system(self, builder, electrons=ELECTRONS):
        return SimpleNamespace(
            grid=_cubic_grid(),
            electron_count=electrons,
            orbital_density_builder=builder,
            input=SimpleNamespace(
                mixing=MixingSettings(preconditioner="none", class_rule="bulk_metal", parameter=0.3),
                scf=SCFSettings(fermi_temperature_kelvin=500.0, number_of_states=10),
            ),
        )

    def test_a_builder_that_can_keep_the_orbitals_gets_the_rule(self) -> None:
        plain = _Mixer()
        once = SimpleNamespace(builds_once_per_solve=True)
        keeps = SimpleNamespace(builds_once_per_solve=True, holds_orbitals_for_ldos=True)
        # Before: any builder with one density per solve kept the plain mixer.
        self.assertIs(bulk_metal_mixer(plain, self._system(once)), plain)
        wrapped = bulk_metal_mixer(plain, self._system(keeps))
        self.assertIsNot(wrapped, plain)
        self.assertIsInstance(wrapped.preconditioner, BulkMetalClass)
        self.assertIs(wrapped.inner, plain)
        # Two spin channels build one density per channel, which no loop announces: the plain mixer, as before.
        self.assertIs(bulk_metal_mixer(plain, self._system(keeps), channels=2), plain)
        # A builder of the ordinary routes is unaffected.
        self.assertIsNot(bulk_metal_mixer(plain, self._system(None)), plain)

    def test_the_loop_holds_the_orbitals_only_where_a_check_asks_for_an_ldos(self) -> None:
        builder = SimpleNamespace(builds_once_per_solve=True, holds_orbitals_for_ldos=True, keep_orbitals=False)
        wrapped = bulk_metal_mixer(_Mixer(), self._system(builder))
        target = wrapped.preconditioner
        # A metal cell: many levels at the Fermi level, so the plain step is unstable and the check needs an LDOS.
        levels, fermi, _ = _free_electron_levels(EDGE, ELECTRONS, cutoff=8)
        self.assertTrue(hold_orbitals_for_ldos(wrapped, builder, levels, fermi))
        self.assertTrue(builder.keep_orbitals)
        self.assertEqual(target.decisions, [], "the announcement must not decide anything")
        self.assertEqual(target._calls, 0)
        # A gapped cell: the plain step is stable, the check decides from the numbers alone.
        gap = np.concatenate([np.linspace(-1.0, -0.5, 384), np.linspace(0.5, 1.0, 384)])
        self.assertFalse(hold_orbitals_for_ldos(wrapped, builder, gap, 0.0))
        self.assertFalse(builder.keep_orbitals)
        # The announcement agrees with what state_weights then asks for.
        weights = target.state_weights(levels, fermi, None, multiply=True)
        self.assertIsNotNone(weights)
        self.assertEqual(len(target.decisions), 0)
        total = 2.0 * float(np.sum(weights)) / EDGE**3
        target.set_fields([np.full(target.size, total)])
        self.assertEqual(len(target.decisions), 1)
        self.assertIsNotNone(target.filter, "a homogeneous metal takes Kerker's filter")
        # Right after a check no other is due (RECHECK_SPACING), and the loop holds nothing.
        self.assertFalse(hold_orbitals_for_ldos(wrapped, builder, levels, fermi))
        self.assertIsNone(target.state_weights(levels, fermi))

    def test_an_ldos_preconditioner_holds_nothing_and_a_plain_mixer_neither(self) -> None:
        builder = SimpleNamespace(builds_once_per_solve=True, holds_orbitals_for_ldos=True, keep_orbitals=False)
        levels, fermi, _ = _free_electron_levels(EDGE, ELECTRONS, cutoff=8)
        self.assertFalse(hold_orbitals_for_ldos(_Mixer(), builder, levels, fermi))
        self.assertFalse(builder.keep_orbitals)
        # A preconditioner that reads an LDOS at every iteration has no wants_ldos: it is refused with such a
        # builder (Mixer/preconditioner.py), and nothing is held for it here.
        every = PreconditionedMixer(_Mixer(), SimpleNamespace(reads_ldos=True, set_fields=lambda fields: None))
        self.assertFalse(hold_orbitals_for_ldos(every, builder, levels, fermi))
        self.assertFalse(builder.keep_orbitals)
        # A builder of the ordinary routes is never told anything.
        release_held_orbitals(object())


class RunnerSecondDensityTests(unittest.TestCase):
    """The density command of the runner's context with the orbitals kept for a second density."""

    def run_protocol(self, size, root_action):
        """``size`` ranks in threads (the harness of ``test_mpi_scf``), the root running ``root_action``."""

        from concurrent.futures import ThreadPoolExecutor

        from parsec_python.acceleration.experimental.mpi_scf import MPISectorContext

        world = _World(size)

        def rank_main(rank):
            context = MPISectorContext(_Comm(world, rank))
            solver, local = _make_solver(context)
            if rank:
                context.worker_loop(solver, local)
                return solver
            result = root_action(solver, MPISymmetryDensityBuilder(local, context, solver))
            context.stop_workers()
            return result

        with ThreadPoolExecutor(max_workers=size) as pool:
            futures = [pool.submit(rank_main, rank) for rank in range(size)]
            return [future.result(timeout=25) for future in futures]

    def test_an_announced_iteration_gives_two_densities_of_one_solve(self) -> None:
        def root_action(solver, builder):
            first = solver(solver.full_operator, 5, settings=EigvalSettings(safety_buffer=1))
            occupations = np.array([1.0, 1.0, 0.8, 0.2, 0.0])
            ldos_weights = np.array([0.0, 0.1, 0.6, 0.4, 0.0])
            builder.keep_orbitals = True
            density = builder(first.vectors, occupations, 0.25)
            self.assertTrue(builder.held)
            # The second density of the same solve: the orbitals were kept for it.
            ldos = builder(first.vectors, ldos_weights, 0.25)
            self.assertFalse(builder.held)
            self.assertEqual(solver._mpi_latest_results, {})
            # Its field is that of the same orbitals with the other weights (every rank's share summed).
            self.assertEqual(ldos.values.shape, density.values.shape)
            self.assertTrue(np.all(ldos.values >= 0.0))
            self.assertFalse(np.allclose(ldos.values, density.values))
            return density.values, ldos.values

        for size in (1, 2, 4):
            with self.subTest(ranks=size):
                values = self.run_protocol(size, root_action)[0]
                if size == 1:
                    reference = values
                else:
                    np.testing.assert_array_equal(values[0], reference[0])
                    np.testing.assert_array_equal(values[1], reference[1])

    def test_an_unannounced_iteration_releases_the_orbitals_as_before(self) -> None:
        def root_action(solver, builder):
            first = solver(solver.full_operator, 5, settings=EigvalSettings(safety_buffer=1))
            occupations = np.array([1.0, 1.0, 0.8, 0.2, 0.0])
            self.assertFalse(builder.keep_orbitals)
            density = builder(first.vectors, occupations, 0.25)
            self.assertFalse(builder.held)
            self.assertEqual(solver._mpi_latest_results, {})
            release_held_orbitals(builder)  # nothing is held: no command
            return density.values

        for size in (1, 2, 4):
            with self.subTest(ranks=size):
                self.run_protocol(size, root_action)

    def test_a_check_that_asks_for_no_ldos_releases_what_was_held(self) -> None:
        def root_action(solver, builder):
            first = solver(solver.full_operator, 5, settings=EigvalSettings(safety_buffer=1))
            builder.keep_orbitals = True
            builder(first.vectors, np.array([1.0, 1.0, 0.8, 0.2, 0.0]), 0.25)
            self.assertTrue(builder.held)
            release_held_orbitals(builder)
            self.assertFalse(builder.held)
            self.assertFalse(builder.keep_orbitals)
            self.assertEqual(solver._mpi_latest_results, {})
            return True

        for size in (1, 2, 4):
            with self.subTest(ranks=size):
                self.run_protocol(size, root_action)


class SecondDensityWithoutOrbitalsTests(unittest.TestCase):
    """A second density of an iteration that was not announced: the ranks say so instead of a wrong field."""

    def test_every_rank_reports_the_released_orbitals(self) -> None:
        from concurrent.futures import ThreadPoolExecutor

        from parsec_python.acceleration.experimental.mpi_scf import MPISectorContext

        world, errors = _World(2), []

        def rank_main(rank):
            context = MPISectorContext(_Comm(world, rank))
            solver, local = _make_solver(context)
            if rank:
                context.worker_loop(solver, local)
                return
            builder = MPISymmetryDensityBuilder(local, context, solver)
            first = solver(solver.full_operator, 5, settings=EigvalSettings(safety_buffer=1))
            weights = np.array([1.0, 1.0, 0.8, 0.2, 0.0])
            builder(first.vectors, weights, 0.25)
            builder(first.vectors, weights, 0.25)

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(rank_main, rank) for rank in range(2)]
            for future in futures:
                try:
                    future.result(timeout=25)
                except MPISCFError as error:
                    errors.append(str(error))
        self.assertEqual(len(errors), 2)
        self.assertTrue(all("released before this density" in error for error in errors))


class RunnerKeepsTheRuleTests(unittest.TestCase):
    def test_the_runner_no_longer_removes_the_class_rule_from_its_input(self) -> None:
        import inspect

        from parsec_python.acceleration.benchmarks import mpi_full_scf

        source = inspect.getsource(mpi_full_scf)
        self.assertNotIn("class_rule='none'", source)
        self.assertIn("MPISymmetryDensityBuilder.keep_orbitals", source)


if __name__ == "__main__":
    unittest.main()


class SectorSnapshotReleaseTests(unittest.TestCase):
    """``PARSEC_CUPY_SECTOR_SNAPSHOT_RELEASE``: the alias of a replaced sector basis (M2 of the backlog).

    The previous global result keeps an alias of every sector's device state
    (``CuPySymmetryEigvalState.sector_states``, a snapshot that nothing reads).  A sector that is solved again from
    a new basis has dropped its own state, so that alias was the only reference left -- and it kept the old basis
    alive while the new one was allocated.  The release ran only in a process with several devices, so one rank per
    GPU (the launch of the paper's large runs) held both.
    """

    def _solver(self, snapshots=("A", "B", "C")):
        from parsec_python.acceleration.Eigensolvers.symmetry import (
            CuPySymmetryEigvalState,
            CuPySymmetrySCFEigensolver,
        )

        solver = object.__new__(CuPySymmetrySCFEigensolver)
        solver._state = CuPySymmetryEigvalState(
            requested_states=7,
            sector_state_counts=tuple(range(len(snapshots))),
            sector_states=tuple(snapshots),
            solves_completed=1,
        )
        return solver

    def test_one_alias_is_dropped_and_the_others_stay(self) -> None:
        solver = self._solver()
        solver._release_sector_snapshot(1)
        self.assertEqual(solver._state.sector_states, ("A", None, "C"))
        # Everything else of the state is untouched, and a second call is harmless.
        self.assertEqual(solver._state.requested_states, 7)
        self.assertEqual(solver._state.sector_state_counts, (0, 1, 2))
        self.assertEqual(solver._state.solves_completed, 1)
        solver._release_sector_snapshot(1)
        self.assertEqual(solver._state.sector_states, ("A", None, "C"))
        # A sector outside the tuple, a solver without a state and an empty snapshot are no-ops.
        solver._release_sector_snapshot(9)
        solver._release_sector_snapshot(-1)
        self.assertEqual(solver._state.sector_states, ("A", None, "C"))
        empty = self._solver(snapshots=())
        empty._release_sector_snapshot(0)
        self.assertEqual(empty._state.sector_states, ())
        bare = object.__new__(type(solver))
        bare._release_sector_snapshot(0)

    def test_the_whole_release_clears_every_alias(self) -> None:
        solver = self._solver()
        solver._state.release_sector_snapshots()
        self.assertEqual(solver._state.sector_states, (None, None, None))

    def test_the_switch_is_auto_by_default_and_refuses_other_values(self) -> None:
        from parsec_python.acceleration.Eigensolvers.symmetry import (
            SECTOR_SNAPSHOT_RELEASE_ENV,
            sector_snapshot_release_setting,
        )

        with patch.dict(os.environ, {k: v for k, v in os.environ.items()
                                     if k != SECTOR_SNAPSHOT_RELEASE_ENV}, clear=True):
            self.assertEqual(sector_snapshot_release_setting(), "auto")
        for value, expected in (("off", "off"), (" AUTO ", "auto"), ("", "auto")):
            with patch.dict(os.environ, {SECTOR_SNAPSHOT_RELEASE_ENV: value}):
                self.assertEqual(sector_snapshot_release_setting(), expected)
        with patch.dict(os.environ, {SECTOR_SNAPSHOT_RELEASE_ENV: "yes"}):
            with self.assertRaises(ValueError):
                sector_snapshot_release_setting()

    def test_a_sector_solved_again_releases_its_alias_and_the_root_releases_them_all(self) -> None:
        # The call sites: the local job of every rank (the workers of the MPI runner never reach the root's
        # solve path) and the root's own release, which no longer depends on the device count of the process.
        import inspect

        from parsec_python.acceleration.Eigensolvers import symmetry

        source = inspect.getsource(symmetry.CuPySymmetrySCFEigensolver._run_one_sector)
        self.assertIn("_release_sector_snapshot(representation)", source)
        self.assertIn("sector_snapshot_release_setting() != \"off\"", source)
        root = inspect.getsource(symmetry.CuPySymmetrySCFEigensolver)
        self.assertIn(
            "if previous and (len(self.device_ids) > 1 or sector_snapshot_release_setting() != \"off\"):", root
        )


class GrowthMarginNoteTests(unittest.TestCase):
    """The note that names the memory a sector solved again from a new basis would need (M2, design item 1)."""

    def _solver(self, counted, growth, spill=False, movable=None, largest_movable=None):
        from parsec_python.acceleration.Eigensolvers.symmetry import CuPySymmetrySCFEigensolver

        solver = object.__new__(CuPySymmetrySCFEigensolver)
        solver.state_fit_bytes = dict(counted)
        solver._state_growth_bytes = dict(growth)
        solver._host_spill_sector_states = spill
        solver._state_movable_bytes = dict(movable or {})
        solver._state_largest_movable_bytes = dict(largest_movable or {})
        return solver

    def test_the_margin_is_the_largest_sector_of_each_device(self) -> None:
        solver = self._solver({0: 40, 1: 30}, {0: 25, 1: 10})
        self.assertEqual(solver._growth_margin_bytes(), {0: 25, 1: 10})
        # A device the count does not know has no margin, and without a count there is none at all.
        self.assertEqual(self._solver({0: 5}, {0: 2, 7: 9})._growth_margin_bytes(), {0: 2})
        bare = self._solver({}, {})
        self.assertEqual(bare._growth_margin_bytes(), {})

    def test_the_note_comes_only_where_the_growth_would_not_fit(self) -> None:
        giga = 1024.0**3
        fits = self._solver({0: int(20 * giga)}, {0: int(10 * giga)})
        self.assertIsNone(fits._growth_margin_note({0: 79.2 * giga}))
        # The numbers of prod's 20^3 attempt: 42 GiB held and a block of 37 asked for again, of 79.2.
        tight = self._solver({0: int(42 * giga)}, {0: int(37 * giga)})
        note = tight._growth_margin_note({0: 78.0 * giga})
        self.assertIsNotNone(note)
        self.assertIn("79.0 GiB", note)
        self.assertIn("78.0 GiB", note)
        self.assertIn("would need", note)
        self.assertIn("PARSEC_CUPY_SECTOR_STATE_STORAGE=host", note)
        self.assertIsNone(self._solver({}, {})._growth_margin_note({0: 79.2 * giga}))

    def test_the_note_holds_what_is_really_resident_against_the_free_bytes(self) -> None:
        """What changed on 2026-12-07, and why.

        The note was guarded off for a run that spills its states, because the count it read is the sum over the
        sectors of a device and a spilling run holds them on the host.  That guard silenced the note for the
        class of run it was written for -- and the 64,000-atom cell that it was written for does not spill at
        all, so it printed the note and died in its second step anyway.  The guard is replaced by the quantity
        it was protecting: :meth:`_resident_fit_bytes`, the bytes that are really on a device under the route
        the rule chose.  A spilling run whose sectors are movable keeps only the largest of them, so its note
        comes only where that really does not fit; a run that keeps its states on its devices counts as before.
        The comparison is now with the free memory of the device where that was read, not with all of it.
        """

        giga = 1024.0**3
        # Three sectors of 14 GiB on one device, the states spilled: 42 GiB counted, 14 GiB resident.
        spilled = self._solver(
            {0: int(42 * giga)}, {0: int(14 * giga)}, spill=True,
            movable={0: int(42 * giga)}, largest_movable={0: int(14 * giga)},
        )
        self.assertEqual(spilled._resident_fit_bytes(), {0: int(14 * giga)})
        self.assertIsNone(spilled._growth_margin_note({0: 79.2 * giga}, {0: 78.6 * giga}))
        # The same run on a device that has 20 GiB free: 14 resident and 14 more for the growth do not fit.
        note = spilled._growth_margin_note({0: 79.2 * giga}, {0: 20.0 * giga})
        self.assertIn("28.0 GiB", note)
        self.assertIn("20.0 GiB free", note)
        # A basis that the MPI ranks of a group share is not moved by that route: it stays in the count.
        shared = self._solver(
            {0: int(79 * giga)}, {0: int(37 * giga)}, spill=True,
            movable={0: 0}, largest_movable={0: 0},
        )
        self.assertEqual(shared._resident_fit_bytes(), {0: int(79 * giga)})
        self.assertIsNotNone(shared._growth_margin_note({0: 79.2 * giga}, {0: 78.6 * giga}))
        # Without free bytes the comparison is with the memory of the device, as before.
        kept = self._solver({0: int(42 * giga)}, {0: int(37 * giga)})
        self.assertEqual(kept._resident_fit_bytes(), {0: int(42 * giga)})
        self.assertIsNotNone(kept._growth_margin_note({0: 78.0 * giga}))


class SectorMemoryRefusalTests(unittest.TestCase):
    """``PARSEC_CUPY_SECTOR_MEMORY_REFUSAL``: a run that cannot fit is refused with the numbers (M2).

    Two refusals, both of cases that ended in an out-of-memory after minutes of work: the states that a route
    keeps resident against the free memory of a device, before the first SCF step, and the new basis of a growth
    against what its device can still give, where the growth is decided.
    """

    def _solver(self, counted, spill=False, movable=None, largest_movable=None):
        from parsec_python.acceleration.Eigensolvers.symmetry import CuPySymmetrySCFEigensolver

        solver = object.__new__(CuPySymmetrySCFEigensolver)
        solver.state_fit_bytes = dict(counted)
        solver._state_growth_bytes = {}
        solver._host_spill_sector_states = spill
        solver._state_movable_bytes = dict(movable or {})
        solver._state_largest_movable_bytes = dict(largest_movable or {})
        return solver

    def test_the_setting_takes_auto_and_off_and_refuses_another_value(self) -> None:
        from parsec_python.acceleration.Eigensolvers.symmetry import (
            SECTOR_MEMORY_REFUSAL_ENV, sector_memory_refusal_setting,
        )

        for value, expected in (("off", "off"), (" AUTO ", "auto"), ("", "auto")):
            with patch.dict(os.environ, {SECTOR_MEMORY_REFUSAL_ENV: value}):
                self.assertEqual(sector_memory_refusal_setting(), expected)
        with patch.dict(os.environ, {SECTOR_MEMORY_REFUSAL_ENV: "yes"}):
            with self.assertRaises(ValueError):
                sector_memory_refusal_setting()

    def test_states_that_do_not_fit_any_route_are_named_before_the_first_step(self) -> None:
        """A note and not a refusal, with the reason written down.

        The counts of the storage rule decide where the states live; they are not a prediction of a peak, and
        the decision tests of ``test_multi_gpu`` hold configurations whose count lies far above the card (a
        sector of a cluster counted at 114 GiB of a 79.2 GiB card with the sharing forced off).  A device with
        a basis that devices or ranks share is left out of the note altogether, since there the count is the
        sharing rule's own (5,832 atoms counted 101.9 GB a rank and sampled 35.3 GiB).  The refusal of this
        patch is the one that reads the card itself, at a growth.
        """

        giga = 1024.0**3
        totals = {0: int(79.2 * giga), 1: int(79.2 * giga)}
        free = {0: int(78.6 * giga), 1: int(78.6 * giga)}
        # The vectors of a sector whose basis lies whole on one device: 89 GiB of a card of 79.2.
        tight = self._solver({0: int(60 * giga), 1: int(89 * giga)})
        note = tight._states_fit_note(totals, free)
        self.assertIn("cuda:1", note)
        self.assertIn("89.0 GiB", note)
        self.assertIn("78.6 GiB free", note)
        self.assertIn("need at least", note)
        # What fits says nothing, and so does a run that spills a sum which its devices never hold at once.
        self.assertIsNone(self._solver({0: int(70 * giga)})._states_fit_note(totals, free))
        self.assertIsNone(self._solver(
            {0: int(140 * giga)}, spill=True,
            movable={0: int(140 * giga)}, largest_movable={0: int(35 * giga)},
        )._states_fit_note(totals, free))
        # The buffers of a shared basis are counted as the widest slabs its budget allows, which can be more
        # than a step takes, so the note reads the vectors alone: a count that exceeds the card only by them
        # says nothing.
        buffered = self._solver({0: int(85 * giga)})
        buffered._state_vectors_bytes = {0: int(74 * giga)}
        self.assertIsNone(buffered._states_fit_note(totals, free))
        # And a device that holds a basis which devices or ranks share is left out, whatever its count says.
        shared = self._solver({0: int(114 * giga)})
        shared._state_estimated_bytes = {0: int(114 * giga)}
        self.assertIsNone(shared._states_fit_note(totals, free))
        # No count (a named storage route) says nothing.
        self.assertIsNone(self._solver({})._states_fit_note(totals, free))

    def test_a_growth_that_cannot_be_allocated_stops_with_the_numbers(self) -> None:
        from types import SimpleNamespace

        from parsec_python.acceleration.Eigensolvers import symmetry

        giga = 1024.0**3
        solver = self._solver({0: int(74 * giga)})
        solver._sector_device_ids = (0, 0, 0)
        # This rank's share of the basis of sector 2 at 4,011 states: the 20^3 cell's own numbers.
        solver._sector_block_bytes = lambda representation, count: 36_734_976_000

        def module(free_bytes, cached):
            class Device:
                def __init__(self, _id):
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *_exc):
                    return False

            return SimpleNamespace(
                get_default_memory_pool=lambda: SimpleNamespace(free_bytes=lambda: cached,
                                                               used_bytes=lambda: 41_869_865_984),
                cuda=SimpleNamespace(
                    Device=Device,
                    runtime=SimpleNamespace(memGetInfo=lambda: (free_bytes, 85_093_777_408)),
                ),
            )

        # The card of the failing run: 3.98 GB free and a pool with nothing cached.
        with patch.object(symmetry, "require_cupy", lambda: (module(3_975_872_512, 0), None)):
            with self.assertRaises(MemoryError) as raised:
                solver._refuse_growth_that_cannot_fit(2, 4011)
        message = str(raised.exception)
        self.assertIn("sector 2 is solved again from a new basis of 4011 states", message)
        self.assertIn("34.2 GiB on cuda:0", message)
        self.assertIn("3.7 GiB free", message)
        # The numbers a reader needs to tell a full card from a short allocation apart: what the pool holds and
        # what the replaced allocation offers.
        self.assertIn("39.0 GiB", message)
        self.assertIn("offers 0.0 GiB", message)
        self.assertIn("PARSEC_CUPY_SECTOR_STATE_STORAGE=host", message)
        # Where the card can give the block, nothing is refused -- free alone, or free with the pool's cache.
        with patch.object(symmetry, "require_cupy", lambda: (module(40_000_000_000, 0), None)):
            solver._refuse_growth_that_cannot_fit(2, 4011)
        with patch.object(symmetry, "require_cupy", lambda: (module(3_975_872_512, 40_000_000_000), None)):
            solver._refuse_growth_that_cannot_fit(2, 4011)
        # The switch keeps the out-of-memory, and a sector whose share is unknown refuses nothing.
        from parsec_python.acceleration.Eigensolvers.symmetry import SECTOR_MEMORY_REFUSAL_ENV

        with patch.dict(os.environ, {SECTOR_MEMORY_REFUSAL_ENV: "off"}), \
                patch.object(symmetry, "require_cupy", lambda: (module(3_975_872_512, 0), None)):
            solver._refuse_growth_that_cannot_fit(2, 4011)
        solver._sector_block_bytes = lambda representation, count: 0
        with patch.object(symmetry, "require_cupy", lambda: (module(3_975_872_512, 0), None)):
            solver._refuse_growth_that_cannot_fit(2, 4011)

    def test_the_share_of_a_sector_block_is_the_share_of_the_count(self) -> None:
        from types import SimpleNamespace

        from parsec_python.acceleration.Eigensolvers.symmetry import CuPySymmetrySCFEigensolver

        solver = object.__new__(CuPySymmetrySCFEigensolver)
        solver._solvers = (SimpleNamespace(settings=SimpleNamespace(initial_method="chebff")), None)
        solver._operators = (SimpleNamespace(_mpi_shared_group=SimpleNamespace(size=3)), None)
        solver.mpi_context = SimpleNamespace(divided_bases=True)
        solver._sector_rows = (3_456_000,)
        with patch.object(
            __import__("parsec_python.acceleration.Eigensolvers.symmetry", fromlist=["_solved_rows_of"]),
            "_solved_rows_of", lambda _solver, _representation: 3_456_000,
        ):
            # 4,011 states over three ranks: 1,337 columns of 3,456,000 rows.
            self.assertEqual(solver._sector_block_bytes(0, 4011), 36_965_376_000)
            # A sector without a solver has no block.
            self.assertEqual(solver._sector_block_bytes(1, 4011), 0)
            self.assertEqual(solver._sector_block_bytes(7, 4011), 0)
            # A basis that is not divided lies whole on its device.
            solver.mpi_context = SimpleNamespace(divided_bases=False)
            self.assertEqual(solver._sector_block_bytes(0, 4011), 3_456_000 * 4011 * 8)

    def test_nothing_is_offered_while_the_snapshot_aliases_are_kept(self) -> None:
        """``PARSEC_CUPY_SECTOR_SNAPSHOT_RELEASE=off`` keeps the previous global result's alias of the state, so
        the old basis is still named by an object when the new one would be written into its memory: the two
        switches are independent and the offer is not made."""

        from types import SimpleNamespace

        from parsec_python.acceleration.Eigensolvers.symmetry import (
            SECTOR_SNAPSHOT_RELEASE_ENV, CuPySymmetrySCFEigensolver,
        )

        offers = []
        solver = object.__new__(CuPySymmetrySCFEigensolver)
        group = SimpleNamespace(offer_basis_allocation=lambda block: offers.append(block) or 8)
        solver._operators = [SimpleNamespace(_mpi_shared_group=group)]
        state = SimpleNamespace(subspace=SimpleNamespace(vectors=SimpleNamespace(local=object())))
        sector_solver = SimpleNamespace(device_state=state)
        with patch.dict(os.environ, {SECTOR_SNAPSHOT_RELEASE_ENV: "off"}):
            self.assertEqual(solver._offer_basis_allocation(0, sector_solver), 0)
        self.assertEqual(offers, [])
        with patch.dict(os.environ, {SECTOR_SNAPSHOT_RELEASE_ENV: "auto"}):
            self.assertEqual(solver._offer_basis_allocation(0, sector_solver), 64)
            # Withdrawing the offer passes no block, and a sector without a group offers nothing.
            self.assertEqual(solver._offer_basis_allocation(0, None), 64)
            self.assertEqual(offers[-1], None)
            solver._operators = [SimpleNamespace()]
            self.assertEqual(solver._offer_basis_allocation(0, sector_solver), 0)
            self.assertEqual(solver._offer_basis_allocation(7, sector_solver), 0)

    def test_the_refusals_are_called_where_the_numbers_are_known(self) -> None:
        import inspect

        from parsec_python.acceleration.Eigensolvers import symmetry

        decision = inspect.getsource(
            symmetry.CuPySymmetrySCFEigensolver._configure_large_problem_allocator)
        self.assertIn("self.sector_states_fit = self._states_fit_note(totals, free_now)", decision)
        self.assertIn("self._growth_margin_note(totals, free_now)", decision)
        sector = inspect.getsource(symmetry.CuPySymmetrySCFEigensolver._run_one_sector)
        self.assertIn("self._refuse_growth_that_cannot_fit(representation, count, offered=reused)", sector)
        # And the offer of the replaced allocation is made before the state is dropped and withdrawn by the
        # solve that was to take it (PARSEC_CUPY_SECTOR_BASIS_REUSE).
        self.assertIn("reused = self._offer_basis_allocation(representation, solver)", sector)
        self.assertIn("self._offer_basis_allocation(representation, None)", sector)
        self.assertLess(sector.index("reused = self._offer_basis_allocation"),
                        sector.index("solver.stage_growth_start"))


class ScopedAllocatorTests(unittest.TestCase):
    """``PARSEC_CUPY_LARGE_PROBLEM_ALLOCATOR=scoped`` (M13 of the backlog).

    ``direct`` called ``cp.cuda.set_allocator(None)`` for the whole process and restored it only after the SCF, so
    everything that ran in between -- the exact exchange of a hybrid above all -- lost the pool of CuPy: the
    exchange build of the largest hybrid cluster took 5,572.6 s instead of 654.2 s with the pool kept (8.5x).
    ``scoped`` applies the direct allocator to the eigensolver's own calls alone, and it is **opt-in**: with the
    pool kept, that cluster runs out of memory in three runs -- the first (twelve PBE steps,
    then out of memory inside the exchange block filter, peak 78.8 of 79.25 GiB), the second entering the
    second Fock cycle (78.1 GiB), and its retry with a smaller exchange batch already in the first build
    (71.0 GiB) -- so ``auto`` keeps the process-wide form, which is what makes such a run fit at all.
    """

    def _solver(self, scoped):
        from parsec_python.acceleration.Eigensolvers.symmetry import CuPySymmetrySCFEigensolver

        solver = object.__new__(CuPySymmetrySCFEigensolver)
        solver._scoped_allocator = scoped
        solver._previous_memory_allocator = None
        return solver

    def test_the_scope_sets_and_restores_the_allocator(self) -> None:
        from parsec_python.acceleration.backends.cupy import cupy_available

        if not cupy_available():
            self.skipTest("CuPy CUDA device unavailable")
        import cupy as cp

        solver = self._solver(True)
        before = cp.cuda.get_allocator()
        with solver._sector_allocator():
            # set_allocator(None) leaves CuPy's raw malloc in place of the pool's
            self.assertIsNot(cp.cuda.get_allocator(), before)
        self.assertIs(cp.cuda.get_allocator(), before)
        # and it restores it when the body raises
        with self.assertRaises(RuntimeError):
            with solver._sector_allocator():
                raise RuntimeError("inside")
        self.assertIs(cp.cuda.get_allocator(), before)
        # a solver whose rule asked for the pool touches nothing
        plain = self._solver(False)
        with plain._sector_allocator():
            self.assertIs(cp.cuda.get_allocator(), before)
        self.assertIs(cp.cuda.get_allocator(), before)

    def test_the_switch_takes_the_fourth_value_and_refuses_others(self) -> None:
        import inspect

        from parsec_python.acceleration.Eigensolvers import symmetry

        source = inspect.getsource(symmetry.CuPySymmetrySCFEigensolver._configure_large_problem_allocator)
        self.assertIn('{"auto", "pool", "direct", "scoped"}', source)
        self.assertIn('must be auto, pool, direct, or scoped', source)
        # the scoped form is taken by its name alone: auto keeps the process-wide one (the hybrid has to fit),
        # and only a process-wide decision keeps a previous allocator to give back
        self.assertIn('scoped = policy == "scoped"', source)
        self.assertNotIn('scoped = policy == "scoped" or', source)
        self.assertIn('use_direct = policy in {"direct", "scoped"} or (policy == "auto" and too_small)', source)
        self.assertIn("if not scoped:\n            self._previous_memory_allocator = cp.cuda.get_allocator()", source)
        # the sector solve runs inside the scope
        self.assertIn(
            "with cp.cuda.Device(self._sector_device_ids[representation]), self._sector_allocator():",
            inspect.getsource(symmetry.CuPySymmetrySCFEigensolver._run_one_sector),
        )

    def test_the_restore_is_a_no_op_for_a_scoped_run(self) -> None:
        solver = self._solver(True)
        solver.restore_memory_allocator()  # nothing was taken process-wide
        self.assertIsNone(solver._previous_memory_allocator)


class ReplacedBasisDiagnosticTests(unittest.TestCase):
    """``PARSEC_CUPY_SECTOR_BASIS_DIAGNOSTIC=on``: the one run that is to name the holder of a replaced basis."""

    def _solver(self):
        from parsec_python.acceleration.Eigensolvers.symmetry import CuPySymmetrySCFEigensolver

        return object.__new__(CuPySymmetrySCFEigensolver)

    def test_off_by_default_and_silent(self) -> None:
        import io
        from contextlib import redirect_stderr

        solver = self._solver()
        held = {"vectors": object()}
        with patch.dict(os.environ, {k: v for k, v in os.environ.items()
                                     if k != "PARSEC_CUPY_SECTOR_BASIS_DIAGNOSTIC"}, clear=True):
            stream = io.StringIO()
            with redirect_stderr(stream):
                solver._report_replaced_basis(2, held["vectors"])
            self.assertEqual(stream.getvalue(), "")

    def test_on_it_names_the_pool_the_block_and_the_holders(self) -> None:
        import io
        import sys
        from contextlib import redirect_stderr
        from types import SimpleNamespace

        class Array:
            nbytes = 36_734_976_000

        class Basis:
            def __init__(self, array):
                self.local = array

        array = Array()
        basis = Basis(array)
        keeper = {"basis_of_the_group": basis}  # a dict that holds it, as a group or a result would
        solver = self._solver()
        solver.mpi_context = SimpleNamespace(rank=10)
        solver._sector_device_ids = (0, 0, 0)
        solver.state_fit_bytes = {0: 70_000_000_000}
        solver._state_growth_bytes = {0: 36_000_000_000}
        pool = SimpleNamespace(used_bytes=lambda: 42_259_548_672, total_bytes=lambda: 42_500_000_000,
                               free_all_blocks=lambda: None)
        module = SimpleNamespace(
            get_default_memory_pool=lambda: pool,
            cuda=SimpleNamespace(runtime=SimpleNamespace(memGetInfo=lambda: (5_000_000_000, 85_100_000_000))))
        from parsec_python.acceleration.Eigensolvers import symmetry

        with patch.dict(os.environ, {"PARSEC_CUPY_SECTOR_BASIS_DIAGNOSTIC": "on"}), \
                patch.object(symmetry, "require_cupy", lambda: (module, None)):
            stream = io.StringIO()
            with redirect_stderr(stream):
                solver._report_replaced_basis(2, basis)
            text = stream.getvalue()
        self.assertIn("BASIS DIAGNOSTIC sector=2 rank=10", text)
        self.assertIn("pool used 42259548672 -> 42259548672 B after free_all_blocks (pool holds 42500000000 B)", text)
        self.assertIn("block 36734976000 B", text)
        # The real occupancy, which the pool cannot see, and what the rule had counted
        self.assertIn("device free 5000000000 of 85100000000 B", text)
        self.assertIn("outside the pool 37840451328 B", text)
        self.assertIn("the rule counted 70000000000 B with a growth margin of 36000000000 B", text)
        self.assertIn("state held Basis x", text)
        self.assertIn("dict{basis_of_the_group}", text)
        self.assertIn("its array Array x", text)
        self.assertIn(str(len(keeper)), "1")

    def test_the_census_names_every_live_device_array_and_its_holder(self) -> None:
        """``census``: the arrays behind the bytes the pool cannot see, and the object that holds each."""

        import io
        from contextlib import redirect_stderr
        from types import SimpleNamespace

        class Block:
            def __init__(self, nbytes, pooled, ptr):
                self.nbytes = nbytes
                self.shape = (nbytes // 8, 1)
                self.size = nbytes // 8
                self.device = SimpleNamespace(id=0)
                self.data = SimpleNamespace(mem=(Pooled if pooled else Raw)(), ptr=ptr)

        class Pooled:
            pass

        class Raw:
            pass

        Pooled.__name__, Raw.__name__ = "PooledMemory", "Memory"

        class Basis:
            def __init__(self, array):
                self.local = array

        class Group:
            def __init__(self, arrays):
                self._round_buffers = list(arrays)

        from parsec_python.acceleration.Eigensolvers import symmetry

        module = SimpleNamespace(
            ndarray=Block,
            get_default_memory_pool=lambda: SimpleNamespace(
                used_bytes=lambda: 1, total_bytes=lambda: 1, free_all_blocks=lambda: None),
            cuda=SimpleNamespace(runtime=SimpleNamespace(memGetInfo=lambda: (1, 2)),
                                 get_allocator=lambda: Pooled()))
        basis = Basis(Block(36_734_976_000, pooled=True, ptr=140_000_000_000))
        group = Group([Block(18_770_000_000, pooled=False, ptr=150_000_000_000)])
        solver = self._solver()
        solver.mpi_context = SimpleNamespace(rank=10)
        solver._sector_device_ids = (0, 0, 0)
        solver.state_fit_bytes = {0: 1}
        solver._state_growth_bytes = {0: 1}
        with patch.dict(os.environ, {"PARSEC_CUPY_SECTOR_BASIS_DIAGNOSTIC": "census"}), \
                patch.object(symmetry, "require_cupy", lambda: (module, None)):
            stream = io.StringIO()
            with redirect_stderr(stream):
                # the marks of the blocks the solve replaces, read before its reset: the second of them is the
                # array the group still holds, so the census must mark that one and not the other
                solver._report_replaced_basis(2, basis, marks=((150_000_000_000, 18_770_000_000),))
            text = stream.getvalue()
            # once per process: the second growth adds nothing
            stream2 = io.StringIO()
            with redirect_stderr(stream2):
                solver._report_replaced_basis(1, basis)
        # the label says at which point of the run the census was taken (a growth, or after a solve)
        self.assertIn("ARRAY CENSUS at a growth sector=2 rank=10 device=0", text)
        # two aliases over one allocation would be two arrays and one block: the addresses are what counts
        self.assertIn("2 distinct addresses hold 55504976000 B", text)
        self.assertIn("the allocator in force is PooledMemory", text)
        # and what the card holds that no array of the census owns
        self.assertIn("big memory objects that are not arrays: none of a gibibyte or more", text)
        # the split the card's own figures ask for: what the pool holds and what it cannot see
        self.assertIn("36734976000 B from the pool and 18770000000 B straight from the driver", text)
        # the largest first, each with the object that holds it
        lines = [line for line in text.splitlines() if line.startswith("  ARRAY ")]
        self.assertEqual(len(lines), 2)
        self.assertIn("ARRAY 36734976000 B (4591872000, 1) PooledMemory at 140000000000: held by Basis.local",
                      lines[0])
        self.assertNotIn("THE REPLACED BASIS", lines[0])
        self.assertIn("ARRAY 18770000000 B", lines[1])
        self.assertIn("at 150000000000 THE REPLACED BASIS: held by", lines[1])
        self.assertIn("Group[]", lines[1])
        # and the cheap line says which blocks the solve had, so a run without the census can be read too
        self.assertIn("the blocks it had: 150000000000+18770000000B", text)
        self.assertNotIn("ARRAY CENSUS at a growth", stream2.getvalue())
        self.assertIn("BASIS DIAGNOSTIC sector=1", stream2.getvalue())
