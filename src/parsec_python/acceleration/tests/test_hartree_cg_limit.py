"""The limit of the Poisson CG of a cluster from its grid (``PARSEC_HARTREE_CG_LIMIT``, Hartree/poisson.py).

The default limit of 1600 matrix-vector products stopped the first Hartree solve of C26469H3148 at h = 0.16 A with
order 12 (116.7 million points, 606 points across the sphere) before its tolerance.  A cluster prepared with the
default limit now takes the classical CG bound of its grid where that is larger; a converged solve is unchanged.
The class named ``CuPy...`` needs a CUDA device and is skipped on a host without one.
"""

from __future__ import annotations

from dataclasses import replace
from math import factorial
import os
import unittest
from unittest.mock import patch

import numpy as np

import parsec_python.acceleration.driver as driver_module
from parsec_python.acceleration.backends.cupy import cupy_available
from parsec_python.acceleration.tests.test_hartree_boundary import (
    clean_environment,
    hydrogen_problem,
    sphere_grid,
    symmetric_density,
)
from parsec_python.Hartree import poisson as poisson_module
from parsec_python.acceleration.Hartree.poisson import build_hartree_problem
from parsec_python.Hartree.poisson import (
    HARTREE_CG_LIMIT_ENV,
    _conjugate_gradient,
    cg_iteration_bound,
    grid_hartree_settings,
    hartree_cg_limit_setting,
    stencil_spectral_radius,
)
from parsec_python.Laplacian import build_negative_laplacian
from parsec_python.models import HartreeSettings
from parsec_python.Output.parsec_output import hartree_cg_limit_lines
from parsec_python.SCF.single_point import prepare_single_point as prepare_reference

K20_POINTS = 116_673_584  # C26469H3148 at h = 0.16 A, order 12


def _without_switch() -> dict[str, str]:
    return {name: value for name, value in clean_environment().items() if name != HARTREE_CG_LIMIT_ENV}


class HartreeCGBoundTests(unittest.TestCase):
    def test_spectral_radius_is_the_closed_form_of_the_stencil(self) -> None:
        # The symbol is largest at theta = pi: 8 sum over odd j of (M!)^2 / (j^2 (M - j)! (M + j)!).
        for order in (2, 4, 8, 12, 16):
            half = order // 2
            closed = 8.0 * sum(
                factorial(half) ** 2 / (j * j * factorial(half - j) * factorial(half + j))
                for j in range(1, half + 1, 2)
            )
            self.assertAlmostEqual(stencil_spectral_radius(order), closed, places=12)
        self.assertAlmostEqual(stencil_spectral_radius(2), 4.0, places=14)
        self.assertLess(stencil_spectral_radius(20), np.pi**2)

    def test_bound_grows_with_the_diameter_and_the_tolerance(self) -> None:
        small = cg_iteration_bound(113_104, 12, 1.0e-7)
        large = cg_iteration_bound(K20_POINTS, 12, 1.0e-7)
        self.assertLess(small, HartreeSettings.max_iterations)
        # The cluster that stopped at 1600: its bound is 5110 products.
        self.assertEqual(large, 5110)
        self.assertGreater(cg_iteration_bound(K20_POINTS, 12, 1.0e-10), large)
        self.assertLess(cg_iteration_bound(K20_POINTS, 8, 1.0e-7), large)
        for points in (1, 0.5e6, 4e6, 6e7):
            self.assertLess(cg_iteration_bound(int(points), 12, 1e-7), cg_iteration_bound(int(2 * points), 12, 1e-7))
        for bad in ((0, 12, 1e-7), (10, 12, 0.0), (10, 12, 1.0), (10, 12, float("nan"))):
            with self.assertRaises(ValueError):
                cg_iteration_bound(*bad)

    def test_bound_lies_above_the_products_of_a_solve(self) -> None:
        grid = sphere_grid(spacing=0.4, radius=7.0, order=12)
        laplacian = build_negative_laplacian(grid)
        settings = HartreeSettings(max_iterations=100_000, atomic_tail="off", boundary_tolerance=None)
        rhs = build_hartree_problem(symmetric_density(grid), grid, settings)[0]
        _, converged, iterations, _, _, _ = _conjugate_gradient(laplacian, rhs, np.zeros_like(rhs), settings)
        self.assertTrue(converged)
        self.assertLess(iterations + 1, cg_iteration_bound(grid.size, 12, settings.relative_tolerance))

    def test_a_higher_limit_leaves_a_converged_solve_bit_for_bit(self) -> None:
        grid = sphere_grid(spacing=0.4, radius=7.0, order=12)
        laplacian = build_negative_laplacian(grid)
        base = HartreeSettings(atomic_tail="off", boundary_tolerance=None)
        rhs = build_hartree_problem(symmetric_density(grid), grid, base)[0]
        start = np.zeros_like(rhs)
        reference = _conjugate_gradient(laplacian, rhs, start, base)
        needed = reference[3] - 1  # the products before the final residual
        self.assertTrue(reference[1])
        for limit in (needed, 5110, 100_000):
            solution, converged, iterations, products, residual, initial = _conjugate_gradient(
                laplacian, rhs, start, replace(base, max_iterations=limit)
            )
            self.assertTrue(converged)
            np.testing.assert_array_equal(solution, reference[0])
            self.assertEqual((iterations, products, residual, initial), reference[2:])
        # One product fewer than the solve needs: not converged, as the default limit on the large grid.
        self.assertFalse(_conjugate_gradient(laplacian, rhs, start, replace(base, max_iterations=needed - 1))[1])


class HartreeCGLimitRuleTests(unittest.TestCase):
    def test_switch_is_grid_by_default_and_refuses_other_values(self) -> None:
        with patch.dict(os.environ, _without_switch(), clear=True):
            self.assertEqual(hartree_cg_limit_setting(), "grid")
        for value, expected in (("fixed", "fixed"), (" GRID ", "grid"), ("", "grid")):
            with patch.dict(os.environ, {HARTREE_CG_LIMIT_ENV: value}):
                self.assertEqual(hartree_cg_limit_setting(), expected)
        with patch.dict(os.environ, {HARTREE_CG_LIMIT_ENV: "auto"}):
            with self.assertRaises(ValueError):
                hartree_cg_limit_setting()

    def test_small_grid_keeps_its_settings_object(self) -> None:
        grid = sphere_grid()
        settings = HartreeSettings()
        with patch.dict(os.environ, _without_switch(), clear=True):
            self.assertIs(grid_hartree_settings(settings, grid), settings)

    def test_bound_above_the_default_limit_replaces_it(self) -> None:
        grid = sphere_grid()
        default = HartreeSettings()
        explicit = HartreeSettings(max_iterations=2400)
        with patch.object(poisson_module, "cg_iteration_bound", return_value=2000) as bound:
            with patch.dict(os.environ, _without_switch(), clear=True):
                raised = grid_hartree_settings(default, grid)
                self.assertEqual(raised, replace(default, max_iterations=2000))
                bound.assert_called_once_with(grid.size, 8, default.relative_tolerance)
                # A limit given explicitly (Hartree_CG_Tolerance: PARSEC 1.5's 2400) stays.
                self.assertIs(grid_hartree_settings(explicit, grid), explicit)
            with patch.dict(os.environ, {**_without_switch(), HARTREE_CG_LIMIT_ENV: "fixed"}, clear=True):
                self.assertIs(grid_hartree_settings(default, grid), default)

    def test_the_switch_enters_the_reference_cache_key_of_a_cluster(self) -> None:
        from parsec_python.acceleration.backends.selection import BackendSelection

        selection = BackendSelection(
            requested="scipy", selected="scipy", finite_difference_builder="reference", hartree_backend="scipy"
        )

        def key(**environment):
            with patch.dict(os.environ, {**_without_switch(), **environment}, clear=True):
                return driver_module._reference_cache_key(
                    hydrogen_problem(multipole_order=2), selection, defer_native_laplacian=False,
                    cache_directory=None,
                )

        # The prepared reference carries the limit, so a cached one must not serve the other value.
        self.assertNotEqual(key(), key(PARSEC_HARTREE_CG_LIMIT="fixed"))
        self.assertEqual(key(), key(PARSEC_HARTREE_CG_LIMIT="grid"))

    def test_prepared_cluster_carries_the_limit_and_says_so(self) -> None:
        problem = hydrogen_problem(multipole_order=2)
        with patch.dict(os.environ, _without_switch(), clear=True):
            plain = prepare_reference(problem)
            self.assertEqual(plain.input.hartree.max_iterations, 1600)
            self.assertEqual(hartree_cg_limit_lines(plain, problem.hartree), [])
            with patch.object(poisson_module, "cg_iteration_bound", return_value=2000):
                raised = prepare_reference(problem)
        self.assertEqual(raised.input.hartree.max_iterations, 2000)
        # Nothing else of the Hartree settings moves (the multipole order is that of the boundary plan).
        self.assertEqual(replace(raised.input.hartree, max_iterations=1600), plain.input.hartree)
        lines = hartree_cg_limit_lines(raised, problem.hartree)
        self.assertEqual(len(lines), 1)
        self.assertIn("Hartree CG limit = 2000 matrix-vector products", lines[0])
        self.assertIn(f"{raised.grid.size:,d} points", lines[0])
        self.assertIn("PARSEC_HARTREE_CG_LIMIT=fixed", lines[0])
        # The same density, the same potential: the limit is not reached on this grid.
        density = plain.initial_density
        np.testing.assert_array_equal(
            raised.solve_hartree(density).potential, plain.solve_hartree(density).potential
        )


@unittest.skipUnless(cupy_available(), "CuPy CUDA device unavailable")
class CuPyHartreeCGLimitTests(unittest.TestCase):
    def test_gpu_preparation_hands_the_limit_to_its_solvers(self) -> None:
        problem = hydrogen_problem(multipole_order=2)
        with patch.dict(os.environ, _without_switch(), clear=True):
            plain = driver_module.prepare_single_point(problem, backend="cupy", symmetry="off")
            with patch.object(poisson_module, "cg_iteration_bound", return_value=2000):
                raised = driver_module.prepare_single_point(problem, backend="cupy", symmetry="off")
            reference = getattr(raised, "reference", raised)
            self.assertEqual(reference.input.hartree.max_iterations, 2000)
            self.assertEqual(getattr(plain, "reference", plain).input.hartree.max_iterations, 1600)
            chain = getattr(raised.hartree_solver, "chain", None)
            if chain is not None:
                self.assertEqual(chain.settings.max_iterations, 2000)
            density = getattr(plain, "reference", plain).initial_density
            first = plain.solve_hartree(density)
            second = raised.solve_hartree(density)
            np.testing.assert_array_equal(np.asarray(second.potential), np.asarray(first.potential))
            self.assertEqual(second.matrix_vector_products, first.matrix_vector_products)


if __name__ == "__main__":
    unittest.main()
