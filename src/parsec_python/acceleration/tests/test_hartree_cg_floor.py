"""A Poisson CG that stalls at the accuracy of float64 (``PARSEC_HARTREE_CG_FLOOR``).

The host solver (``Hartree/poisson._conjugate_gradient``) ends such a solve with its best iterate and calls it
converged where the true residual of that iterate lies within ``8 eps |A|_inf ||x||``; the device CG of
``acceleration/Hartree/cupy_prepared.py`` reported it as not converged, and the caller of a cluster then raised
("the resident Hartree CG did not converge").  That is what stopped the nanodiamond C26469H3148 at h = 0.16 A on
64 A100 **in its second SCF step**, whose solve starts from the potential of the first one: a good starting vector
makes ``||r_0||`` small, so the relative target ``1e-7 ||r_0||`` lies below what the recurrence can reach on a grid
of 606 points across whose solution has a norm of 1e8, and no budget converges it.

These tests reproduce exactly that situation at a size that runs anywhere: solve once to the tolerance, then solve
again from that solution with a target below the attainable accuracy.  The class named ``CuPy...`` needs a CUDA
device and is skipped on a host without one.
"""

from __future__ import annotations

from dataclasses import replace
import os
import unittest
from unittest.mock import patch

import numpy as np

from parsec_python.acceleration.backends.cupy import cupy_available
from parsec_python.Grid import build_cluster_grid
from parsec_python.Hartree.poisson import (
    _BEST_ITERATE_WINDOW,
    _ROUND_OFF_FLOOR_FACTOR,
    _conjugate_gradient,
)
from parsec_python.Laplacian import build_negative_laplacian
from parsec_python.models import GridSettings, HartreeSettings

#: A large right-hand side, as a cluster of 29,617 atoms has it (its Hartree energy is 2.2e8 Ry): the attainable
#: residual of the solve scales with it, the relative target of a warm start does not.
SCALE = 1.0e8


def _problem(spacing=0.65, radius=5.2, order=8):
    grid = build_cluster_grid(GridSettings(spacing=spacing, radius=radius, expansion_order=order))
    operator = build_negative_laplacian(grid)
    points = grid.coordinates
    rhs = SCALE * np.exp(-0.35 * np.sum(points * points, axis=1))
    rhs = rhs - rhs.mean() + SCALE  # a source of one sign, as 8 pi rho is
    return grid, operator, np.ascontiguousarray(rhs)


def _floor(operator, solution) -> float:
    norm = float(abs(operator).sum(axis=1).max())
    return _ROUND_OFF_FLOOR_FACTOR * float(np.finfo(np.float64).eps) * norm * float(np.linalg.norm(solution))


class HostFloorTests(unittest.TestCase):
    """What the host solver does with a target below the attainable accuracy."""

    def test_a_warm_start_below_the_floor_ends_with_its_best_iterate(self) -> None:
        _grid, operator, rhs = _problem()
        loose = HartreeSettings(max_iterations=20_000)
        first = _conjugate_gradient(operator, rhs, np.zeros_like(rhs), loose)
        self.assertTrue(first[1], "the first solve must reach 1e-7 of its initial residual")
        solution = first[0]
        # The second solve of an SCF: the same operator, the previous potential as the starting vector, and a
        # target that floating point cannot reach (here by the tolerance, in the failing run by the warm start).
        tight = HartreeSettings(relative_tolerance=1.0e-16, max_iterations=60)
        stalled, converged, _iterations, _products, residual, initial = _conjugate_gradient(
            operator, rhs, solution, tight
        )
        target = tight.relative_tolerance * initial + tight.absolute_tolerance
        floor = _floor(operator, stalled)
        self.assertGreater(residual, target, "the target must be out of reach for this to be the stall")
        self.assertLessEqual(residual, floor, "the best iterate must lie within the round-off floor")
        self.assertTrue(converged, "the host solver accepts it")
        # And it is a solution: the same potential as the converged one to the accuracy the floor allows
        # (the difference is ||A^-1|| times a residual at the floor, 4.7e-9 of the potential here).
        self.assertLess(float(np.max(np.abs(stalled - solution))) / float(np.max(np.abs(solution))), 1.0e-7)

    def test_the_last_iterate_is_judged_where_no_best_one_was_kept(self) -> None:
        # A target far below the attainable accuracy never enters the window of the kept iterates
        # (1e3 x tolerance), so before 2026-12-07 the host solver reported such a solve as not converged too.
        _grid, operator, rhs = _problem()
        loose = HartreeSettings(max_iterations=20_000)
        solution = _conjugate_gradient(operator, rhs, np.zeros_like(rhs), loose)[0]
        tight = HartreeSettings(relative_tolerance=1.0e-16, max_iterations=60)
        _stalled, converged, _iterations, _products, residual, initial = _conjugate_gradient(
            operator, rhs, solution, tight
        )
        window = _BEST_ITERATE_WINDOW * (tight.relative_tolerance * initial + tight.absolute_tolerance)
        self.assertGreater(residual, window, "no iterate of this solve can have been kept")
        self.assertTrue(converged, "the last iterate is judged against the floor instead")

    def test_a_solve_far_from_the_tolerance_is_not_accepted(self) -> None:
        _grid, operator, rhs = _problem()
        few = HartreeSettings(max_iterations=3)
        _solution, converged, _iterations, _products, residual, initial = _conjugate_gradient(
            operator, rhs, np.zeros_like(rhs), few
        )
        self.assertFalse(converged)
        self.assertGreater(residual, _BEST_ITERATE_WINDOW * (1.0e-7 * initial + 1.0e-13))


@unittest.skipUnless(cupy_available(), "CuPy CUDA device unavailable")
class CuPyFloorTests(unittest.TestCase):
    """The same situation on the device CG, which refused it before 2026-12-07."""

    def backend(self, operator):
        from parsec_python.acceleration.Hartree.cupy_prepared import CuPyPreparedConjugateGradientBackend

        return CuPyPreparedConjugateGradientBackend(operator)

    def controls(self, settings, **extra):
        return dict(
            relative_tolerance=settings.relative_tolerance,
            absolute_tolerance=settings.absolute_tolerance,
            max_iterations=settings.max_iterations,
            **extra,
        )

    def setUp(self) -> None:
        self.environment = {
            name: value for name, value in os.environ.items() if name != "PARSEC_HARTREE_CG_FLOOR"
        }

    def test_the_device_accepts_the_stalled_solve_as_the_host_does(self) -> None:
        _grid, operator, rhs = _problem()
        backend = self.backend(operator)
        loose = HartreeSettings(max_iterations=20_000)
        with patch.dict(os.environ, self.environment, clear=True):
            first = backend.solve(rhs, np.zeros_like(rhs), **self.controls(loose))
            self.assertTrue(first["converged"])
            self.assertFalse(first["floor_accepted"])
            self.assertEqual(backend.floor_accepted_solves, 0)
            tight = HartreeSettings(relative_tolerance=1.0e-16, max_iterations=60)
            stalled = backend.solve(rhs, first["solution"], **self.controls(tight))
        self.assertTrue(stalled["converged"], "the device must accept it, as the host does")
        self.assertTrue(stalled["floor_accepted"])
        self.assertEqual(backend.floor_accepted_solves, 1)
        self.assertGreater(stalled["residual_norm"], stalled["tolerance"])
        self.assertLessEqual(stalled["residual_norm"], _floor(operator, stalled["solution"]))
        self.assertLess(
            float(np.max(np.abs(stalled["solution"] - first["solution"])))
            / float(np.max(np.abs(first["solution"]))),
            1.0e-7,
        )

    def test_the_switch_restores_the_refusal(self) -> None:
        _grid, operator, rhs = _problem()
        backend = self.backend(operator)
        loose = HartreeSettings(max_iterations=20_000)
        tight = HartreeSettings(relative_tolerance=1.0e-16, max_iterations=60)
        with patch.dict(os.environ, {**self.environment, "PARSEC_HARTREE_CG_FLOOR": "off"}, clear=True):
            first = backend.solve(rhs, np.zeros_like(rhs), **self.controls(loose))
            stalled = backend.solve(rhs, first["solution"], **self.controls(tight))
        self.assertFalse(stalled["converged"], "off is the behaviour before the fix")
        self.assertFalse(stalled["floor_accepted"])
        self.assertEqual(backend.floor_accepted_solves, 0)
        with patch.dict(os.environ, {**self.environment, "PARSEC_HARTREE_CG_FLOOR": "nonsense"}, clear=True):
            from parsec_python.acceleration.Hartree.cupy_prepared import hartree_cg_floor_setting

            with self.assertRaises(ValueError):
                hartree_cg_floor_setting()

    def test_a_solve_far_from_the_tolerance_still_fails(self) -> None:
        _grid, operator, rhs = _problem()
        backend = self.backend(operator)
        few = HartreeSettings(max_iterations=3)
        with patch.dict(os.environ, self.environment, clear=True):
            result = backend.solve(rhs, np.zeros_like(rhs), **self.controls(few))
        self.assertFalse(result["converged"])
        self.assertFalse(result["floor_accepted"])
        self.assertEqual(backend.floor_accepted_solves, 0)

    def test_a_converged_solve_is_bit_for_bit_what_it_was(self) -> None:
        _grid, operator, rhs = _problem()
        settings = HartreeSettings(max_iterations=20_000)
        start = np.zeros_like(rhs)
        results = {}
        for value in ("auto", "off"):
            backend = self.backend(operator)
            with patch.dict(os.environ, {**self.environment, "PARSEC_HARTREE_CG_FLOOR": value}, clear=True):
                results[value] = backend.solve(rhs, start, **self.controls(settings))
            self.assertTrue(results[value]["converged"])
            self.assertEqual(backend.floor_accepted_solves, 0)
        np.testing.assert_array_equal(results["auto"]["solution"], results["off"]["solution"])
        for key in ("iterations", "matrix_vector_products", "residual_norm", "initial_residual_norm", "tolerance"):
            self.assertEqual(results["auto"][key], results["off"][key], key)
        # A warm start that converges is unchanged too (the snapshot must not touch the recurrence).
        warm = replace(settings, relative_tolerance=1.0e-9)
        again = {}
        for value in ("auto", "off"):
            backend = self.backend(operator)
            with patch.dict(os.environ, {**self.environment, "PARSEC_HARTREE_CG_FLOOR": value}, clear=True):
                again[value] = backend.solve(rhs, results["auto"]["solution"], **self.controls(warm))
            self.assertTrue(again[value]["converged"])
        np.testing.assert_array_equal(again["auto"]["solution"], again["off"]["solution"])

    def test_the_operator_norm_is_the_largest_absolute_row_sum(self) -> None:
        _grid, operator, _rhs = _problem()
        backend = self.backend(operator)
        expected = float(abs(operator).sum(axis=1).max())
        self.assertAlmostEqual(backend.infinity_norm() / expected, 1.0, places=12)
        # and the floor scales with the norm of the iterate
        vector = backend.cp.asarray(np.full(operator.shape[0], 3.0))
        self.assertAlmostEqual(
            backend.round_off_floor(vector)
            / (_ROUND_OFF_FLOOR_FACTOR * np.finfo(np.float64).eps * expected * 3.0 * np.sqrt(operator.shape[0])),
            1.0,
            places=10,
        )


if __name__ == "__main__":
    unittest.main()
