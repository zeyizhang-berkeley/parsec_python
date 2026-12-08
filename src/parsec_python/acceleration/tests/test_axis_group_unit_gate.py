"""The plans of a group with an axis of order three or more (``PARSEC_ORBITAL_GROUP_UNIT_GATE``, CPU).

Such a group has representations of dimension two, which lie in no real one-dimensional sector of a subgroup that
holds the axis: the best plan of C3v is its mirror alone and costs what the abelian sectors cost, so
``PARSEC_ORBITAL_GROUP_MAX_COST`` refused it and the orbitals kept the abelian group of two operations (the route of
PARSEC 1.5, which takes a maximal abelian subgroup with real characters: ``PARSEC_ALGORITHM.md``, ``symmetries.f90``).
The units of the irreducible representations of the full group (``PARSEC_ORBITAL_IRREPS``,
``orbital_groups.irrep_units``) solve 2.25 times fewer rows x states there (C3v: A1 and A2 on the orbits of C3v
itself and one unit of weight two for the E levels, 0.2222 against 0.5 of the full grid), so the threshold is applied
to them; where a calculation does not take the units, the plan is taken for its full group alone, which averages the
density, potentials and forces over every operation and makes the partners of a degenerate level degenerate to the
digit.  The spectra of both routes are the full-grid spectrum, and the cubic groups keep their plans.
"""

from __future__ import annotations

import math
import os
import unittest
from unittest import mock

import numpy as np

from parsec_python.acceleration.Symmetry.axis_reflection import (
    PointGroupReduction,
    SignedPermutationReduction,
    detect_point_group_reduction,
    orbital_group_unit_gate_mode,
    orbital_group_unit_gate_setting,
)
from parsec_python.acceleration.Symmetry.representations import ReflectionRepresentationDecomposition
from parsec_python.models import Atom

A_BOHR = 3.567 / 0.529177210903
BASIS = [(0.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0)]


def _cluster(atoms, spacing=0.7, radius=5.0, order=4):
    """A cluster grid and a model Hamiltonian on it (Gaussian wells, as ``test_orbital_groups``)."""

    import scipy.sparse as sp

    from parsec_python.Grid import build_cluster_grid
    from parsec_python.Laplacian import build_negative_laplacian
    from parsec_python.models import GridSettings

    grid = build_cluster_grid(GridSettings(spacing=spacing, radius=radius, expansion_order=order, shift=(0.5,) * 3))
    coordinates = np.asarray(grid.coordinates)
    potential = np.zeros(coordinates.shape[0])
    for atom in atoms:
        difference = coordinates - np.asarray(atom.position)
        potential -= (2.5 if atom.symbol == "N" else 1.0) * np.exp(-np.sum(difference * difference, axis=1) / 0.9)
    return grid, (0.5 * build_negative_laplacian(grid) + sp.diags(potential)).tocsr()


def _permutation(order, signs=(1, 1, 1)):
    matrix = np.array([[1 if order[i] == j else 0 for j in range(3)] for i in range(3)], dtype=np.int64)
    return matrix * np.asarray(signs, dtype=np.int64)[:, None]


def _c3v_atoms(turn: bool = False):
    """N at the origin and three H at the cyclic images of ``(1, 1, -1)``: the six operations of C3v about [111] as
    signed permutations.  ``turn``: a ring that keeps the threefold axis alone (C3, no mirror)."""

    ring = [(1.3, 0.9, -1.0), (-1.0, 1.3, 0.9), (0.9, -1.0, 1.3)] if turn else [
        (1.1, 1.1, -1.1), (-1.1, 1.1, 1.1), (1.1, -1.1, 1.1)]
    return [Atom("N", (0.0, 0.0, 0.0))] + [Atom("H", position) for position in ring]


def _td_atoms():
    return [Atom("N", (0.0, 0.0, 0.0))] + [
        Atom("H", tuple(1.2 * np.asarray(signs, dtype=float)))
        for signs in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))
    ]


def _nv_cell(points=12):
    """A conventional diamond cell with a substitutional N at the origin and the vacancy at ``a/4 (1, 1, 1)``: the
    NV centre of the benchmark, C3v about [111] with no translation."""

    import scipy.sparse as sp

    from parsec_python.Grid.pbc import build_periodic_grid
    from parsec_python.Laplacian import build_negative_laplacian
    from parsec_python.models import PeriodicCell, PeriodicGridSettings

    coordinates = [((b[0] + shift) * A_BOHR, (b[1] + shift) * A_BOHR, (b[2] + shift) * A_BOHR)
                   for shift in (0.0, 0.25) for b in BASIS]
    atoms = []
    for index, position in enumerate(coordinates):
        if index == 4:   # the atom at a/4 (1, 1, 1): the vacancy
            continue
        atoms.append(Atom("N" if index == 0 else "C", position))
    cell = PeriodicCell(lattice_vectors=np.diag([A_BOHR] * 3))
    grid = build_periodic_grid(
        cell, PeriodicGridSettings(spacing=A_BOHR / points, expansion_order=4, shift=(0.5,) * 3))
    positions = np.asarray(grid.coordinates)
    potential = np.zeros(positions.shape[0])
    for atom in atoms:
        difference = positions - np.asarray(atom.position)
        difference -= A_BOHR * np.rint(difference / A_BOHR)
        potential -= (2.5 if atom.symbol == "N" else 2.0) * np.exp(-np.sum(difference * difference, axis=1) / 0.9)
    return grid, atoms, (0.5 * build_negative_laplacian(grid) + sp.diags(potential)).tocsr()


def _weighted_spectrum(decomposition, hamiltonian, count):
    """The levels of every sector or unit, each repeated by its weight, sorted (the lowest ``count``)."""

    levels = []
    for index, matrix in enumerate(decomposition.reduce_operators(hamiltonian)):
        dense = matrix.toarray()
        if decomposition.sector_projected(index):
            projector = decomposition.project_vectors(np.eye(dense.shape[0]), index)
            values, vectors = np.linalg.eigh(projector)
            dense = vectors[:, values > 0.5].T @ dense @ vectors[:, values > 0.5]
        levels.extend(np.repeat(np.linalg.eigvalsh(dense)[:count], int(decomposition.sector_weights[index])))
    return np.sort(levels)[:count]


def _rows_times_states(decomposition, rows: int) -> float:
    """The rows times states of the solved sectors or units in units of ``N M`` (even shares without units)."""

    sizes = np.asarray(decomposition.solved_sizes, dtype=np.float64)
    shares = decomposition.sector_shares
    if shares is None:
        shares = np.full(sizes.size, 1.0 / sizes.size)
    return float(np.sum(sizes * np.asarray(shares, dtype=np.float64)) / rows)


class SwitchTests(unittest.TestCase):
    def test_values(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PARSEC_ORBITAL_GROUP_UNIT_GATE", None)
            self.assertEqual(orbital_group_unit_gate_setting(), "auto")
            for value in ("auto", "units", "fields", "off", "AUTO", ""):
                os.environ["PARSEC_ORBITAL_GROUP_UNIT_GATE"] = value
                self.assertIn(orbital_group_unit_gate_setting(), ("auto", "units", "fields", "off"))
            os.environ["PARSEC_ORBITAL_GROUP_UNIT_GATE"] = "yes"
            with self.assertRaises(ValueError):
                orbital_group_unit_gate_setting()
            os.environ["PARSEC_ORBITAL_GROUP_UNIT_GATE"] = "0.3"
            with self.assertRaises(ValueError):
                orbital_group_unit_gate_setting()
            os.environ.pop("PARSEC_ORBITAL_GROUP_UNIT_GATE", None)
            self.assertEqual(orbital_group_unit_gate_mode(), "auto")


class C3vClusterTests(unittest.TestCase):
    """The three outcomes of the gate on one C3v cluster, and the spectrum of each."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.atoms = _c3v_atoms()
        cls.grid, cls.hamiltonian = _cluster(cls.atoms)
        cls.abelian = SignedPermutationReduction.detect(cls.grid, cls.atoms)
        cls.full = np.linalg.eigvalsh(cls.hamiltonian.toarray())[:24]

    def _reduction(self, gate: str, rescue: str | None):
        with mock.patch.dict(os.environ, {"PARSEC_ORBITAL_GROUP_UNIT_GATE": gate}):
            return detect_point_group_reduction(
                self.grid, self.atoms, self.abelian, irreps="off", irreps_rescue=rescue)

    def test_the_mirror_alone_is_the_abelian_group(self) -> None:
        self.assertEqual(self.abelian.group_order, 2)

    def test_off_keeps_the_abelian_group(self) -> None:
        reduction = self._reduction("off", "once")
        self.assertIs(reduction, self.abelian)

    def test_without_the_units_the_full_group_serves_the_fields(self) -> None:
        reduction = self._reduction("auto", None)
        self.assertIsInstance(reduction, PointGroupReduction)
        self.assertEqual(reduction.plan_admission, "fields")
        self.assertEqual((reduction.full_operations.shape[0], reduction.group_order), (6, 2))
        self.assertIsNone(reduction.sector_projected)
        decomposition = ReflectionRepresentationDecomposition.build(self.grid, reduction)
        self.assertEqual(decomposition.sector_weights.tolist(), [1, 1])
        # the sectors and their cost are those of the abelian route
        self.assertAlmostEqual(_rows_times_states(decomposition, self.grid.size), 0.5, places=6)
        np.testing.assert_allclose(
            _weighted_spectrum(decomposition, self.hamiltonian, 24), self.full, rtol=0.0, atol=1e-11)

    def test_the_units_are_taken_where_they_pass(self) -> None:
        reduction = self._reduction("auto", "once")
        self.assertIsInstance(reduction, PointGroupReduction)
        self.assertEqual(reduction.plan_admission, "units")
        self.assertEqual((reduction.full_operations.shape[0], reduction.group_order), (6, 2))
        decomposition = ReflectionRepresentationDecomposition.build(self.grid, reduction)
        self.assertEqual(decomposition.sector_weights.tolist(), [1, 1, 2])
        np.testing.assert_allclose(decomposition.sector_shares, [1 / 6, 1 / 6, 1 / 3], rtol=0.0, atol=1e-12)
        # two units on the orbits of C3v itself (PARSEC_ORBITAL_IRREP_ROWS=partner), the third on the mirror sector
        self.assertEqual([decomposition.partner_cosets(index) is not None for index in range(3)],
                         [True, True, False])
        cost = _rows_times_states(decomposition, self.grid.size)
        self.assertLess(cost, 0.75 * 0.5)
        self.assertAlmostEqual(cost, 0.2109, places=3)
        np.testing.assert_allclose(
            _weighted_spectrum(decomposition, self.hamiltonian, 24), self.full, rtol=0.0, atol=1e-11)

    def test_units_only_and_fields_only(self) -> None:
        self.assertEqual(self._reduction("units", "once").plan_admission, "units")
        self.assertEqual(self._reduction("fields", "once").plan_admission, "fields")
        # ``units`` without the units allowed keeps the abelian group
        self.assertIs(self._reduction("units", None), self.abelian)


    def test_the_abelian_policy_outranks_the_gate(self) -> None:
        with mock.patch.dict(os.environ, {"PARSEC_ORBITAL_GROUP": "abelian"}):
            self.assertIs(self._reduction("auto", "once"), self.abelian)


class ThreefoldWithoutMirrorTests(unittest.TestCase):
    """A ring that keeps the threefold axis alone: the units gain nothing (no subgroup of C3 has a plan), so the
    full group serves the fields and the orbitals stay on the full grid, as before."""

    def test_the_fields_take_the_threefold_axis(self) -> None:
        atoms = _c3v_atoms(turn=True)
        grid, hamiltonian = _cluster(atoms)
        abelian = SignedPermutationReduction.detect(grid, atoms)
        self.assertEqual(abelian.group_order, 1)
        with mock.patch.dict(os.environ, {"PARSEC_ORBITAL_GROUP_UNIT_GATE": "auto"}):
            reduction = detect_point_group_reduction(grid, atoms, abelian, irreps="off", irreps_rescue="once")
        self.assertIsInstance(reduction, PointGroupReduction)
        self.assertEqual(reduction.plan_admission, "fields")
        self.assertEqual((reduction.full_operations.shape[0], reduction.group_order), (3, 1))
        decomposition = ReflectionRepresentationDecomposition.build(grid, reduction)
        self.assertEqual(decomposition.sector_weights.tolist(), [1])
        self.assertAlmostEqual(_rows_times_states(decomposition, grid.size), 1.0, places=6)
        np.testing.assert_allclose(
            _weighted_spectrum(decomposition, hamiltonian, 16),
            np.linalg.eigvalsh(hamiltonian.toarray())[:16], rtol=0.0, atol=1e-11)


class CubicGroupsKeepTheirPlansTests(unittest.TestCase):
    """The plans the threshold already admits do not move: their units are better than any new candidate, and the
    gate is read only where a plan fails the threshold."""

    def test_a_td_cluster_is_unchanged_under_every_value(self) -> None:
        atoms = _td_atoms()
        grid, _ = _cluster(atoms)
        abelian = SignedPermutationReduction.detect(grid, atoms)
        reference = None
        for gate in ("off", "auto", "units", "fields"):
            for rescue in (None, "once", "split"):
                with mock.patch.dict(os.environ, {"PARSEC_ORBITAL_GROUP_UNIT_GATE": gate}):
                    reduction = detect_point_group_reduction(
                        grid, atoms, abelian, irreps="off", irreps_rescue=rescue)
                self.assertIsInstance(reduction, PointGroupReduction)
                self.assertEqual(reduction.plan_admission, "cost")
                found = (reduction.full_operations.shape[0], reduction.group_order,
                         tuple(int(w) for w in reduction.sector_weights))
                self.assertEqual(found, (24, 8, (1, 1, 3, 3)))
                if reference is None:
                    reference = reduction.representative_rows
                np.testing.assert_array_equal(reduction.representative_rows, reference)

    def test_the_cubic_supercells_keep_their_plans(self) -> None:
        """The silicon supercells of ``test_plan_cost`` (96 and 192 operations, 5 and 10 weighted sectors): their
        units solve 0.72 of their sectors, above :data:`ORBITAL_GROUP_UNIT_GAIN`, so the gain rule leaves them."""

        from parsec_python.acceleration.tests.test_periodic_translations import _supercell

        expected = {
            (1, 1, 1): (96, 16, [1, 3, 3, 3, 6]),
            (2, 1, 1): (32, 16, [1] * 8 + [2] * 4),
            (2, 2, 1): (32, 16, [1] * 4 + [2] * 6),
            (2, 2, 2): (192, 32, [1, 1, 3, 3, 3, 3, 3, 3, 6, 6]),
        }
        for repeats, (operations, order, weights) in expected.items():
            grid, atoms = _supercell(repeats, 10)
            abelian = SignedPermutationReduction.detect(grid, atoms)
            for gate, rescue in (("off", None), ("auto", "once"), ("auto", "split")):
                with self.subTest(repeats=repeats, gate=gate, rescue=rescue):
                    with mock.patch.dict(os.environ, {"PARSEC_ORBITAL_GROUP_UNIT_GATE": gate}):
                        reduction = detect_point_group_reduction(
                            grid, atoms, abelian, irreps="off", irreps_rescue=rescue)
                    self.assertIsInstance(reduction, PointGroupReduction)
                    self.assertEqual(reduction.plan_admission, "cost")
                    self.assertEqual(reduction.full_operations.shape[0], operations)
                    self.assertEqual(reduction.group_order, order)
                    self.assertEqual(sorted(int(value) for value in reduction.sector_weights), weights)
                    self.assertIsNone(reduction.sector_projected)


class PlanCostsOfTheAxisGroupsTests(unittest.TestCase):
    """Group theory alone: which groups the gate admits by their units, and which it refuses.

    The costs (rows x states in units of ``N M``) of the units against the abelian route of the same group, from
    ``orbital_groups``: the groups with an axis of order three or more **and** an operation that inverts the axis
    (a mirror through it or a twofold axis across it) pass at 0.75; the purely cyclic groups do not (their
    two-dimensional representations need the complex characters of the axis, which no real one-dimensional sector
    holds).
    """

    @staticmethod
    def _group(generators):
        found = {}
        identity = np.eye(3, dtype=np.int64)
        found[identity.tobytes()] = identity
        frontier = [identity]
        while frontier:
            fresh = []
            for element in frontier:
                for generator in generators:
                    product = np.asarray(generator, dtype=np.int64) @ element
                    if product.tobytes() not in found:
                        found[product.tobytes()] = product
                        fresh.append(product)
            frontier = fresh
        return [identity] + [value for key, value in found.items() if key != identity.tobytes()]

    def test_the_units_of_the_axis_groups(self) -> None:
        from parsec_python.acceleration.Symmetry.orbital_groups import irrep_unit_costs, orbital_group_plan

        def permutation(order, signs=(1, 1, 1)):
            matrix = np.array([[1 if order[i] == j else 0 for j in range(3)] for i in range(3)], dtype=np.int64)
            return matrix * np.asarray(signs, dtype=np.int64)[:, None]

        c3 = permutation((2, 0, 1))
        mirror = permutation((1, 0, 2))
        c2 = permutation((1, 0, 2), (-1, -1, -1))
        inversion = -np.eye(3, dtype=np.int64)
        c6_hexagonal = np.array([[1, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int64)
        mirror_hexagonal = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int64)
        horizontal = np.diag([1, 1, -1]).astype(np.int64)
        cases = {
            # group: (order, units rows x states, abelian cost, admitted at 0.75)
            "C3": ([c3], 3, 1.0, 1.0, False),
            "C3v": ([c3, mirror], 6, 2 / 9, 0.5, True),
            "D3": ([c3, c2], 6, 2 / 9, 0.5, True),
            "S6": ([c3, inversion], 6, 0.5, 0.5, False),
            "C6 (hexagonal frame)": ([c6_hexagonal], 6, 0.5, 0.5, False),
            "C6v (hexagonal frame)": ([c6_hexagonal, mirror_hexagonal], 12, 1 / 9, 0.25, True),
            "D3h (hexagonal frame)": ([c6_hexagonal @ c6_hexagonal, mirror_hexagonal, horizontal], 12, 1 / 9,
                                      0.25, True),
            "D6h (hexagonal frame)": ([c6_hexagonal, mirror_hexagonal, horizontal], 24, 1 / 18, 0.125, True),
        }
        for label, (generators, order, units, abelian, admitted) in cases.items():
            with self.subTest(group=label):
                operations = self._group(generators)
                self.assertEqual(len(operations), order)
                plan = orbital_group_plan(operations, units="once")
                self.assertAlmostEqual(plan.abelian_cost, abelian, places=9)
                cost = irrep_unit_costs(plan, partner_rows=True)[0]
                self.assertAlmostEqual(cost, units, places=9)
                self.assertEqual(cost <= 0.75 * abelian + 1e-12, admitted)


class ObliqueFrameTieTests(unittest.TestCase):
    """A hexagonal cell: where the two frames of an oblique cell would solve the same rows times states, the one
    whose full group is larger is taken (the signed permutations of a hexagonal grid hold eight of its 24 operations
    and none of its threefold axes).  The sectors and the wedge are those of before; what changes is the group the
    fields, forces and degeneracies are averaged over."""

    @staticmethod
    def _closure(generators):
        """The group the integer matrices ``generators`` generate, the identity first."""

        identity = np.eye(3, dtype=np.int64)
        found = {identity.tobytes(): identity}
        frontier = [identity]
        while frontier:
            fresh = []
            for element in frontier:
                for generator in generators:
                    product = np.asarray(generator, dtype=np.int64) @ element
                    if product.tobytes() not in found:
                        found[product.tobytes()] = product
                        fresh.append(product)
            frontier = fresh
        return [identity] + [value for key, value in found.items() if key != identity.tobytes()]

    @staticmethod
    def _graphite(points=12, layers=32):
        """A primitive AA-stacked graphite cell (2 atoms) with the production grid of such a cell: one step along
        every lattice vector and the shift of ``Grid/pbc.fortran_grid_shift``, zero along the two vectors that are
        not orthogonal to each other."""

        from parsec_python.Grid.pbc import build_periodic_grid, fortran_grid_shift
        from parsec_python.models import PeriodicCell, PeriodicGridSettings

        a = 2.4612 / 0.529177210903
        c = 6.7079 / 0.529177210903
        a1 = a * np.array([1.0, 0.0, 0.0])
        a2 = a * np.array([-0.5, math.sqrt(3.0) / 2.0, 0.0])
        a3 = c * np.array([0.0, 0.0, 1.0])
        lattice = np.array([a1, a2, a3])
        atoms = [Atom("C", (0.0, 0.0, 0.0)),
                 Atom("C", tuple(a1 / 3.0 + 2.0 * a2 / 3.0))]
        cell = PeriodicCell(lattice_vectors=lattice)
        settings = PeriodicGridSettings(spacing=a / points, expansion_order=4,
                                        shift=fortran_grid_shift(lattice, False))
        return build_periodic_grid(cell, settings), atoms

    def test_a_tie_takes_the_frame_of_the_larger_group(self) -> None:
        from parsec_python.acceleration.Symmetry.oblique_frame import index_frame, needs_index_frame

        grid, atoms = self._graphite()
        self.assertEqual(tuple(float(value) for value in grid.shift), (0.0, 0.0, 0.5))
        self.assertTrue(needs_index_frame(grid))
        frame = index_frame(grid, general=True)
        self.assertGreater(len(frame.general), 0)
        detection_grid = frame.frame_grid
        frame_atoms = frame.atoms(atoms)
        tolerance = frame.tolerance(1.0e-7)
        abelian = SignedPermutationReduction.detect(detection_grid, frame_atoms, atom_tolerance=tolerance)
        found = {}
        for gate in ("off", "auto"):
            with mock.patch.dict(os.environ, {"PARSEC_ORBITAL_GROUP_UNIT_GATE": gate}):
                found[gate] = detect_point_group_reduction(
                    detection_grid, frame_atoms, abelian, atom_tolerance=tolerance, irreps="off",
                    irreps_rescue="once")
        for gate in ("off", "auto"):
            self.assertIsInstance(found[gate], PointGroupReduction)
            self.assertEqual(found[gate].plan_admission, "cost")
        # the route of before: the signed permutations of the grid axes alone
        self.assertEqual(found["off"].full_operations.shape[0], 8)
        # the default: the integer maps of the grid indices, which hold the three- and sixfold axes
        self.assertEqual(found["auto"].full_operations.shape[0], 24)
        # the same sectors, the same wedge: only the group of the fields and forces is larger
        self.assertEqual(found["auto"].group_order, found["off"].group_order)
        self.assertEqual(len(found["auto"].sector_weights), len(found["off"].sector_weights))
        self.assertEqual(found["auto"].wedge_size, found["off"].wedge_size)
        self.assertIsNone(found["auto"].sector_projected)


class UnitFloorTests(unittest.TestCase):
    """``driver._orbital_irreps_rescue``: the units of a refused plan are taken only from
    :data:`ORBITAL_GROUP_UNIT_FLOOR_ENTRIES` grid points times states **per device** on, and never on a CPU
    backend, with a first solve that does not project them, or for the inputs that keep the route of before."""

    @staticmethod
    def _problem(states: int):
        from types import SimpleNamespace

        return SimpleNamespace(
            scf=SimpleNamespace(number_of_states=states, is_hybrid=False, is_meta_gga=False, fixed_occupations=None,
                                xc_functional="ca", net_charge=0.0),
            eigensolver=SimpleNamespace(method="chebff"),
            pseudopotentials={},
            atoms=(),
        )

    def test_the_floor_per_device(self) -> None:
        from types import SimpleNamespace

        from parsec_python.acceleration.Symmetry.axis_reflection import ORBITAL_GROUP_UNIT_FLOOR_ENTRIES
        from parsec_python.acceleration.driver import _orbital_irreps_rescue, _unit_basis_per_device

        # the four measured cases of the constant's note, on four ranks of one GPU each
        measured = {"hexagonal cell of 144 atoms": (422_576, 295, False),
                    "D3d cluster of 164 atoms": (659_048, 217, True),
                    "D3d cluster of 270 atoms": (897_712, 381, True),
                    "the NV centre of 511 atoms": (884_736, 1_029, True)}
        for label, (points, states, above) in measured.items():
            with self.subTest(case=label):
                problem = self._problem(states)
                grid = SimpleNamespace(size=points)
                context = SimpleNamespace(size=4, exchange=False)
                with mock.patch("parsec_python.acceleration.driver._process_device_count", return_value=1):
                    per_device = _unit_basis_per_device(problem, grid, context)
                    self.assertEqual(per_device, points * states // 4)
                    self.assertEqual(per_device >= ORBITAL_GROUP_UNIT_FLOOR_ENTRIES, above)
                    rescue = _orbital_irreps_rescue(problem, context, grid)
                self.assertEqual(rescue, "once" if above else None)

    def test_an_oblique_cell_takes_no_units(self) -> None:
        """A cell whose detection needs the frame of its grid indices: the units did not pay at any size measured
        (the note of ``driver._orbital_irreps_rescue``), so such a cell takes the full group for its fields alone."""

        from parsec_python.acceleration.Symmetry.oblique_frame import needs_index_frame
        from parsec_python.acceleration.driver import _orbital_irreps_rescue

        grid, _ = ObliqueFrameTieTests._graphite(points=98, layers=44)
        self.assertTrue(needs_index_frame(grid))
        problem = self._problem(295)
        from types import SimpleNamespace

        context = SimpleNamespace(size=4, exchange=False)
        with mock.patch("parsec_python.acceleration.driver._process_device_count", return_value=1):
            self.assertIsNone(_orbital_irreps_rescue(problem, context, grid))
            # the same basis on a grid of the Cartesian axes takes them
            self.assertEqual(
                _orbital_irreps_rescue(problem, context, SimpleNamespace(size=int(grid.size))), "once")

    def test_what_takes_no_units_at_any_size(self) -> None:
        from types import SimpleNamespace

        from parsec_python.acceleration.driver import _orbital_irreps_rescue

        grid = SimpleNamespace(size=10_000_000)
        context = SimpleNamespace(size=16, exchange=False)
        with mock.patch("parsec_python.acceleration.driver._process_device_count", return_value=1):
            problem = self._problem(1_000)
            self.assertEqual(_orbital_irreps_rescue(problem, context, grid), "once")
            # a CPU backend
            self.assertIsNone(_orbital_irreps_rescue(problem, context, grid, host=True))
            # a first solve whose filters do not project the units
            problem.eigensolver.method = "arpack"
            self.assertIsNone(_orbital_irreps_rescue(problem, context, grid))
            problem.eigensolver.method = "chebdav"
            self.assertEqual(_orbital_irreps_rescue(problem, context, grid), "once")
            # the inputs that keep the route of before
            for name, value in (("is_hybrid", True), ("is_meta_gga", True), ("fixed_occupations", {1: 1.0})):
                setattr(problem.scf, name, value)
                self.assertIsNone(_orbital_irreps_rescue(problem, context, grid))
                setattr(problem.scf, name, False if name != "fixed_occupations" else None)
            self.assertEqual(_orbital_irreps_rescue(problem, context, grid), "once")
            # and the switches
            with mock.patch.dict(os.environ, {"PARSEC_ORBITAL_IRREPS": "off"}):
                self.assertIsNone(_orbital_irreps_rescue(problem, context, grid))
            with mock.patch.dict(os.environ, {"PARSEC_ORBITAL_GROUP_UNIT_GATE": "fields"}):
                self.assertIsNone(_orbital_irreps_rescue(problem, context, grid))
            with mock.patch.dict(os.environ, {"PARSEC_ORBITAL_IRREPS": "split"}):
                self.assertEqual(_orbital_irreps_rescue(problem, context, grid), "split")


class ThresholdKeepsItsOwnCasesTests(unittest.TestCase):
    """The ``fields`` route takes only a plan that gains **nothing** against the abelian route.

    A plan that gains but less than ``PARSEC_ORBITAL_GROUP_MAX_COST`` asks (D4h, D2d, C4v and D4 at three quarters
    of the abelian work) is the business of that threshold alone: a run that lowers it to 0.5 asks for the abelian
    group there and must get it (``test_geigen_parity``: H2 with D4h on its grid keeps the eight sectors of D2h).
    An axis of order three or more gains nothing at all, and that is the case the gate is for.
    """

    @staticmethod
    def _verdict(operations, max_cost: str, rescue: str | None = None):
        from parsec_python.acceleration.Symmetry.axis_reflection import _unit_gate_plan
        from parsec_python.acceleration.Symmetry.orbital_groups import multiplication_table, orbital_group_plan

        table = multiplication_table(operations)
        plan = orbital_group_plan(operations, table=table)
        abelian_order = int(round(1.0 / plan.abelian_cost))
        with mock.patch.dict(os.environ, {"PARSEC_ORBITAL_GROUP_MAX_COST": max_cost}):
            refused = not plan.least_cost <= float(max_cost) / abelian_order + 1.0e-12
            if not refused:
                return "cost"
            return _unit_gate_plan(table, plan, rescue, len(operations), abelian_order)[1]

    def test_a_plan_that_gains_less_than_the_threshold_asks_is_left_to_it(self) -> None:
        from parsec_python.acceleration.tests.test_orbital_groups import GROUPS

        # D4h gains a quarter over its abelian group: at 0.75 the threshold takes it, at 0.5 it does not and the
        # gate must not take it either (neither for its units nor for its fields)
        self.assertEqual(self._verdict(GROUPS["D4h"], "0.75", "once"), "cost")
        self.assertIsNone(self._verdict(GROUPS["D4h"], "0.5", "once"))
        self.assertIsNone(self._verdict(GROUPS["D4h"], "0.5", None))
        # Td and Oh gain a half to a quarter: the threshold takes them at both values
        for name in ("Td", "Oh"):
            self.assertEqual(self._verdict(GROUPS[name], "0.75", "once"), "cost")
            self.assertEqual(self._verdict(GROUPS[name], "0.5", "once"), "cost")

    def test_an_axis_group_gains_nothing_and_is_taken_for_its_fields(self) -> None:
        groups = {
            "C3v": [_permutation((2, 0, 1)), _permutation((1, 0, 2))],
            "D3": [_permutation((2, 0, 1)), _permutation((1, 0, 2), (-1, -1, -1))],
            "C6v (hexagonal frame)": [np.array([[1, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int64),
                                      np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int64)],
        }
        for label, generators in groups.items():
            with self.subTest(group=label):
                operations = ObliqueFrameTieTests._closure(generators)
                self.assertEqual(self._verdict(operations, "0.75", None), "fields")
                self.assertEqual(self._verdict(operations, "0.75", "once"), "units")
                # lowering the threshold does not take the fields route away: the plan gains nothing either way
                self.assertEqual(self._verdict(operations, "0.5", None), "fields")


class NvCellTests(unittest.TestCase):
    """The NV centre of a conventional diamond cell (C3v about [111], no translation): the gate admits its units,
    whose spectrum with the weights is the full-grid spectrum."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.grid, cls.atoms, cls.hamiltonian = _nv_cell()
        cls.abelian = SignedPermutationReduction.detect(cls.grid, cls.atoms)

    def test_the_units_of_the_cell(self) -> None:
        with mock.patch.dict(os.environ, {"PARSEC_ORBITAL_GROUP_UNIT_GATE": "auto"}):
            reduction = detect_point_group_reduction(
                self.grid, self.atoms, self.abelian, irreps="off", irreps_rescue="once")
        self.assertIsInstance(reduction, PointGroupReduction)
        self.assertEqual(reduction.plan_admission, "units")
        self.assertEqual(reduction.full_operations.shape[0], 6)
        decomposition = ReflectionRepresentationDecomposition.build(self.grid, reduction)
        self.assertEqual(decomposition.sector_weights.tolist(), [1, 1, 2])
        cost = _rows_times_states(decomposition, self.grid.size)
        self.assertLess(cost, 0.75 * 0.5)
        count = 20
        full = np.linalg.eigvalsh(self.hamiltonian.toarray())[:count]
        np.testing.assert_allclose(
            _weighted_spectrum(decomposition, self.hamiltonian, count), full, rtol=0.0, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
