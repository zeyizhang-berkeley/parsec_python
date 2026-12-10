"""A growth of the spectral bracket never asks for more states than the first solve of the run was given.

The counts of the sectors only fall while an SCF runs: every step keeps the states its active set needs and
trims the rest (``_trim_sector_states_like_parsec``), and the allocation of a basis stays as wide as the first
solve made it (``CuPyEigvalSolver.truncate_state`` takes leading-column views).  A sector that misses a state
at a later step is solved again from more columns -- half as many more where its margin was not cut for memory.
Taken from the TRIMMED count that step is unbounded from the first solve's point of view: the 26,269-atom
nanocrystal at h = 0.7 bohr on 16 A100 was trimmed to 7,917 states over twelve steps, missed one at the
thirteenth and asked for ``(3 * 7917 + 1) // 2 = 11,876``, which is 40 % past the 8,454 of its first solve.
That is 169 GiB of one rank's share on a card with 77.7 GiB free, and the run was refused there
(``_refuse_growth_that_cannot_fit``) instead of converging in 17 steps, as the run published for that
configuration did.  A trimmed sector is therefore grown back towards the count the devices were sized for
before it is grown past it, and the two other steps -- the bounded one of a cut margin and the half-growth of a
sector at its first count -- are left as they were.

These tests run on the host: they drive ``_ensure_spectral_bracket`` with eigenvalues of their own and read the
counts it decides.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from parsec_python.Eigensolvers.eigval import EigvalSettings
from parsec_python.acceleration.Eigensolvers.symmetry import (
    CuPySymmetrySCFEigensolver,
    regrown_count,
)


_ROWS = 1_910_086  # the rows of sector 0 of the nanocrystal, from the refusal of that run


def _result(values) -> SimpleNamespace:
    return SimpleNamespace(eigenvalues=np.asarray(values, dtype=np.float64), handover_step=None)


class _Growth:
    """One call of ``_ensure_spectral_bracket`` on counts and eigenvalues of the test's choosing.

    The sectors are solved by :meth:`_solve`, which returns a spectrum that brackets the cutoff, so that the
    loop of the method runs exactly one round and the counts it leaves are the first growth's.
    """

    def __init__(self, counts, first_counts, *, margin_cut=None, weights=None, missing=(0,)):
        self.counts = list(counts)
        self.solved = {}
        solver = object.__new__(CuPySymmetrySCFEigensolver)
        count = len(counts)
        solver.decomposition = SimpleNamespace(
            sector_size=lambda representation: _ROWS,
            sector_projected=None,
            reduction=SimpleNamespace(coset_count=1),
            representation_count=count,
            sector_weights=None if weights is None else list(weights),
        )
        solver._solvers = [None] * count
        solver._margin_cut = dict(margin_cut or {})
        solver._first_sector_counts = list(first_counts)
        solver._growth_increment = 6
        solver._global_order = self._global_order
        solver._leading_states = lambda representations, leading: int(leading)
        solver._run_sector_jobs = self._solve
        solver._record_filter_precision = lambda representation, result: None
        solver._record_handover = lambda representation, result: None
        self.solver = solver
        self.missing = tuple(missing)

    # The spectrum of the step: a sector in `missing` holds the lowest values of the run and ends below the
    # cutoff of the union (it misses states); the others lie above it and bracket the cutoff with room to
    # spare.  So the cutoff falls among the others' values and only `missing` is grown.
    def _spectrum(self, representation: int, count: int) -> np.ndarray:
        base = 0.0 if representation in self.missing else 10_000.0
        return base + np.arange(count, dtype=np.float64)

    def _global_order(self, results):
        values, representations = [], []
        for representation, result in enumerate(results):
            if result is None:
                continue
            values.append(np.asarray(result.eigenvalues, dtype=np.float64))
            representations.append(np.full(values[-1].size, representation, dtype=np.int64))
        values = np.concatenate(values)
        representations = np.concatenate(representations)
        order = np.argsort(values, kind="stable")
        return values[order], representations[order], order

    def _solve(self, representations, counts, settings, reset=False, **kwargs):
        # The growth's solve: the sectors asked for are recorded and come back bracketing the cutoff.
        grown = {}
        for representation in representations:
            count = int(counts[int(representation)])
            self.solved[int(representation)] = count
            # Reaching far above the cutoff, so that the round that follows this growth brackets it and the
            # method returns with the counts this one decided.
            grown[int(representation)] = _result(np.linspace(0.0, 1.0e6, count))
        return grown

    def run(self, requested_states: int = 12_000):
        # More states than any one sector holds, so that the cutoff of the union lies above the last value of
        # the sector in `missing` whatever its count is, and that sector is the one grown.
        results = [_result(self._spectrum(index, count)) for index, count in enumerate(self.counts)]
        grown, restarted, reasons = self.solver._ensure_spectral_bracket(
            results, self.counts, requested_states, EigvalSettings(safety_buffer=6))
        return restarted, reasons


class TrimmedSectorGrowthTests(unittest.TestCase):
    def test_a_trimmed_sector_grows_back_to_the_count_of_its_first_solve(self):
        # The nanocrystal's own numbers: 8,454 at the first solve, 7,917 after twelve steps of trimming.
        growth = _Growth([7917, 8454, 8454, 8454], [8454, 8454, 8454, 8454])
        restarted, reasons = growth.run()
        self.assertTrue(restarted)
        self.assertEqual(growth.counts[0], 8454)
        self.assertEqual(growth.solved[0], 8454)
        self.assertIn("8454 states of the first solve", reasons[0])

    def test_it_does_not_ask_for_the_11876_states_that_were_refused(self):
        growth = _Growth([7917, 8454, 8454, 8454], [8454, 8454, 8454, 8454])
        growth.run()
        self.assertNotEqual(growth.counts[0], (3 * 7917 + 1) // 2)
        self.assertLessEqual(growth.counts[0], 8454)

    def test_a_sector_at_its_first_count_still_grows_by_half(self):
        # The step of a sector that misses states at its first solve is unchanged: the published runs of the
        # nanodiamonds k14 and k15 take it.
        growth = _Growth([8454, 8454, 8454, 8454], [8454, 8454, 8454, 8454])
        restarted, reasons = growth.run()
        self.assertEqual(growth.counts[0], (3 * 8454 + 1) // 2)
        self.assertIn("half-growth", reasons[0])

    def test_a_deeply_trimmed_sector_takes_the_smaller_of_the_two_steps(self):
        # Half as many more is still under the allocation here, so that is what it asks for.
        growth = _Growth([4000, 8454, 8454, 8454], [8454, 8454, 8454, 8454])
        growth.run()
        self.assertEqual(growth.counts[0], (3 * 4000 + 1) // 2)

    def test_a_cut_margin_keeps_the_bounded_step(self):
        # A sector whose margin was cut for memory grows by at most 2 % per start (regrown_count), whether or
        # not it was trimmed: its reserve was sized for that step.
        growth = _Growth([7917, 8454, 8454, 8454], [8454, 8454, 8454, 8454], margin_cut={0: 0.3},
                         weights=[1, 1, 3, 3])
        restarted, reasons = growth.run()
        self.assertLessEqual(growth.counts[0], regrown_count(7917, 6))
        self.assertIn("bounded step", reasons[0])

    def test_a_run_without_the_record_grows_as_before(self):
        # A solver reconstructed without the first counts (an MPI worker takes the counts of a step from the
        # root) must not be held at the count it was handed.
        growth = _Growth([7917, 8454, 8454, 8454], [8454, 8454, 8454, 8454])
        growth.solver._first_sector_counts = None
        growth.run()
        self.assertEqual(growth.counts[0], (3 * 7917 + 1) // 2)

    def test_the_growth_is_at_least_the_subspace_buffer(self):
        # A trim of fewer states than the buffer still grows by the buffer, never by nothing.
        growth = _Growth([8452, 8454, 8454, 8454], [8454, 8454, 8454, 8454])
        growth.run()
        self.assertGreaterEqual(growth.counts[0], 8452 + 6)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
