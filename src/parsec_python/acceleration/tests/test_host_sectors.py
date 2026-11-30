"""The symmetry sectors of the orbitals on the CPU backends (``PARSEC_CPU_SECTORS``, ``Eigensolvers/host_sectors.py``).

Runs on any machine (the SciPy backend, and the native one where the extension is built): small clusters in their
sectors against the full grid of ``PARSEC_CPU_SECTORS=off`` at tight criteria, energies, levels, forces, a spin
triplet, the switch and the inputs it leaves on the full grid.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from parsec_python.Input import parse_parsec_input
from parsec_python.acceleration import driver
from parsec_python.acceleration.backends.native import native_available

DATA = Path(__file__).resolve().parents[2] / "tests" / "data"

_COMMON = """Boundary_Sphere_Radius: {radius}
Grid_Spacing: {spacing}
Coordinate_Unit: Cartesian_Bohr
Max_Iter: 300
Convergence_Criterion: 1.0e-10
Correlation_Type: ca
"""

METHANE = _COMMON + """States_Num: 8
Eigensolver: chebff
Atom_Types_Num: 2
Atom_Type: C
Local_Component: p
begin Atom_Coord
  0.0 0.0 0.0
end Atom_Coord
Atom_Type: H
Local_Component: s
begin Atom_Coord
  1.27 1.27 1.27
  1.27 -1.27 -1.27
  -1.27 1.27 -1.27
  -1.27 -1.27 1.27
end Atom_Coord
"""

WATER = _COMMON + """States_Num: 8
Eigensolver: chebdav
Atom_Types_Num: 2
Atom_Type: O
Local_Component: p
begin Atom_Coord
  0.0 0.0 0.05
end Atom_Coord
Atom_Type: H
Local_Component: s
begin Atom_Coord
  1.48 0.0 1.12
  -1.48 0.0 1.12
end Atom_Coord
"""

OXYGEN_TRIPLET = _COMMON + """States_Num: 12
Eigensolver: chebff
Spin_Polarization: .true.
Atom_Types_Num: 1
Atom_Type: O
Local_Component: p
begin Atom_Coord
  0.0 0.0 1.1414
  0.0 0.0 -1.1414
end Atom_Coord
"""

_POTENTIALS = {
    "C": "spin_ca_C_POTRE.DAT",
    "H": "spin_ca_H_POTRE.DAT",
    "O": "spin_ca_O_POTRE.DAT",
}


def _backends() -> tuple[str, ...]:
    return ("scipy", "native") if native_available() else ("scipy",)


class SwitchTests(unittest.TestCase):
    def test_values(self) -> None:
        from parsec_python.acceleration.Eigensolvers.host_sectors import cpu_sectors_setting

        for value, expected in (("", "auto"), ("auto", "auto"), (" OFF ", "off"), ("off", "off")):
            with mock.patch.dict(os.environ, {"PARSEC_CPU_SECTORS": value}):
                self.assertEqual(cpu_sectors_setting(), expected)
        with mock.patch.dict(os.environ, {"PARSEC_CPU_SECTORS": "on"}), self.assertRaises(ValueError):
            cpu_sectors_setting()

    def test_blas_threads_of_the_sector_solves(self) -> None:
        from parsec_python.acceleration.Eigensolvers.host_sectors import (
            SECTOR_BLAS_ENTRIES,
            sector_blas_threads,
            sector_blas_threads_setting,
        )

        for value, expected in (("", "auto"), ("auto", "auto"), ("keep", "keep"), ("4", 4)):
            with mock.patch.dict(os.environ, {"PARSEC_CPU_SECTOR_BLAS_THREADS": value}):
                self.assertEqual(sector_blas_threads_setting(), expected)
        for value in ("0", "-2", "all"):
            with mock.patch.dict(os.environ, {"PARSEC_CPU_SECTOR_BLAS_THREADS": value}), self.assertRaises(ValueError):
                sector_blas_threads_setting()
        # one thread for a small sector, one more per share of the entries, at most what the library had
        self.assertEqual(sector_blas_threads(30_000, 10, "auto", 64), 1)
        self.assertEqual(sector_blas_threads(SECTOR_BLAS_ENTRIES, 3, "auto", 64), 10)
        self.assertEqual(sector_blas_threads(SECTOR_BLAS_ENTRIES, 100, "auto", 64), 64)
        self.assertEqual(sector_blas_threads(10, 1, 6, 64), 6)
        self.assertEqual(sector_blas_threads(10, 1, "keep", 48), 48)

    def test_a_cell_in_the_host_sectors_leaves_the_floors_of_the_gpu(self) -> None:
        from parsec_python.acceleration.Eigensolvers.host_sectors import host_cell_any_size

        plain = SimpleNamespace(scf=SimpleNamespace(), pseudopotentials={})
        clean = {"PARSEC_CPU_SECTORS": "auto", "PARSEC_DEVICE": "cpu"}
        with mock.patch.dict(os.environ, clean):
            for name in ("PARSEC_PERIODIC_SECTOR_FLOOR", "PARSEC_PERIODIC_SPIN_SECTOR_FLOOR"):
                os.environ.pop(name, None)
            self.assertTrue(host_cell_any_size(plain, "scipy", None))
            self.assertFalse(host_cell_any_size(plain, "scipy", object()))
            for name, value in (("PARSEC_PERIODIC_SECTOR_FLOOR", "1000"), ("PARSEC_PERIODIC_SPIN_SECTOR_FLOOR", "off"),
                                ("PARSEC_CPU_SECTORS", "off")):
                with self.subTest(name=name), mock.patch.dict(os.environ, {name: value}):
                    self.assertFalse(host_cell_any_size(plain, "scipy", None))

    def test_inputs_the_host_sectors_leave_on_the_full_grid(self) -> None:
        from parsec_python.acceleration.Eigensolvers.host_sectors import host_sector_refusal

        plain = SimpleNamespace(scf=SimpleNamespace(), pseudopotentials={})
        with mock.patch.dict(os.environ, {"PARSEC_CPU_SECTORS": "auto"}):
            self.assertIsNone(host_sector_refusal(plain))
            self.assertIn("MPI", host_sector_refusal(plain, mpi_context=object()))
            for scf, species, word in (
                (SimpleNamespace(is_meta_gga=True), {}, "meta-GGA"),
                (SimpleNamespace(is_hybrid=True), {}, "hybrid"),
                (SimpleNamespace(), {"Fe": SimpleNamespace(has_hubbard=True)}, "LDA+U"),
                (SimpleNamespace(self_consistent_spin_orbit=True), {}, "spin-orbit"),
                (SimpleNamespace(noncollinear=True), {}, "non-collinear"),
            ):
                with self.subTest(word=word):
                    reason = host_sector_refusal(SimpleNamespace(scf=scf, pseudopotentials=species))
                    self.assertIn(word, reason)
        with mock.patch.dict(os.environ, {"PARSEC_CPU_SECTORS": "off"}):
            self.assertIn("PARSEC_CPU_SECTORS=off", host_sector_refusal(plain))


_SI8_CELL = """Boundary_Conditions: bulk
begin Cell_Shape
   10.26  10.26  10.26
end Cell_Shape
Lattice_Vector_Scale: 1.0 bohr
Coordinate_Unit: Cartesian_Bohr
Grid_Spacing: 0.45
Expansion_Order: 12
States_Num: 24
Correlation_Type: ca
Atom_Types_Num: 1
Atom_Type: Si
Local_Component: p
begin Atom_Coord
  0.0 0.0 0.07
  0.0 5.13 5.13
  5.13 0.0 5.13
  5.13 5.13 0.0
  2.565 2.565 2.565
  2.565 7.695 7.695
  7.695 2.565 7.695
  7.695 7.695 2.565
end Atom_Coord
"""

_H_CELL = """Boundary_Conditions: bulk
begin Cell_Shape
   6.0  6.0  6.0
end Cell_Shape
Lattice_Vector_Scale: 1.0 bohr
Coordinate_Unit: Cartesian_Bohr
Grid_Spacing: 0.4
Expansion_Order: 8
States_Num: 4
Correlation_Type: ca
Atom_Types_Num: 1
Atom_Type: H
Local_Component: s
begin Atom_Coord
  3.0 3.0 3.0
end Atom_Coord
"""


class HostCellFloorTests(unittest.TestCase):
    """The floor of a Gamma cell in the host sectors (2^15 grid points x states, not the 2^24 of the GPU route)."""

    def _details(self, text: str, potential: str, symbol: str) -> dict:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "parsec.in"
        path.write_text(text)
        shutil.copyfile(DATA / potential, Path(directory.name) / f"{symbol}_POTRE.DAT")
        problem = parse_parsec_input(path).problem
        with mock.patch.dict(os.environ, {"PARSEC_CPU_SECTORS": "auto", "PARSEC_DEVICE": "cpu"}):
            for name in ("PARSEC_PERIODIC_SECTOR_FLOOR", "PARSEC_PERIODIC_SPIN_SECTOR_FLOOR"):
                os.environ.pop(name, None)
            return dict(driver.prepare_single_point(problem, backend="scipy").backend_info.details)

    def test_si8_takes_its_sectors_and_an_h_atom_keeps_the_full_grid(self) -> None:
        # Si8 (10,648 x 24) is below the floor of the GPU route and above that of the host
        self.assertIn("CPU (host)", self._details(_SI8_CELL, "Si_POTRE.DAT", "Si")["orbital_symmetry"])
        # an H atom in a cube of 6 bohr (2,744 x 4): below the floor of the host
        details = self._details(_H_CELL, "H_POTRE.DAT", "H")
        self.assertIn("full grid", details["orbital_symmetry"])
        self.assertIn("on a CPU backend", details["symmetry_detection"])


class HostSectorSCFTests(unittest.TestCase):
    """Sectors against the full grid of the same CPU backend, SCF to 1e-10 Ry."""

    def _problem(self, template: str, symbols, *, radius=6.0, spacing=0.5):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "parsec.in"
        path.write_text(template.format(radius=radius, spacing=spacing))
        for symbol in symbols:
            shutil.copyfile(DATA / _POTENTIALS[symbol], Path(directory.name) / f"{symbol}_POTRE.DAT")
        return parse_parsec_input(path).problem

    def _solve(self, problem, backend: str, setting: str, *, forces: bool = False):
        with mock.patch.dict(os.environ, {"PARSEC_CPU_SECTORS": setting, "PARSEC_DEVICE": "cpu"}):
            system = driver.prepare_single_point(problem, backend=backend)
            details = dict(system.backend_info.details)
            result = driver.run_scf(system)
            force_table = driver.compute_forces(system, result) if forces else None
        return system, details, result, force_table

    def _compare(self, problem, *, forces: bool = False, sectors_expected: int = 2) -> None:
        for backend in _backends():
            with self.subTest(backend=backend):
                system, details, sectors, sector_forces = self._solve(problem, backend, "auto", forces=forces)
                self.assertIn("CPU (host)", details["orbital_symmetry"])
                solver = system.backend.symmetry_eigensolver
                self.assertGreaterEqual(solver.representation_count, sectors_expected)
                _, off_details, full, full_forces = self._solve(problem, backend, "off", forces=forces)
                self.assertIn("PARSEC_CPU_SECTORS=off", off_details["orbital_symmetry"])
                self.assertTrue(sectors.converged)
                self.assertTrue(full.converged)
                self.assertAlmostEqual(sectors.energies.total, full.energies.total, delta=1.0e-8)
                occupied = np.flatnonzero(np.asarray(full.occupations) > 1.0e-6)
                np.testing.assert_allclose(
                    np.asarray(sectors.eigenvalues)[occupied], np.asarray(full.eigenvalues)[occupied],
                    rtol=0, atol=1.0e-7,
                )
                if forces:
                    self.assertGreater(float(np.abs(full_forces.total).max()), 1.0e-3)
                    np.testing.assert_allclose(sector_forces.total, full_forces.total, rtol=0, atol=1.0e-6)

    def test_methane_in_the_weighted_sectors_of_its_point_group(self) -> None:
        problem = self._problem(METHANE, ("C", "H"))
        self._compare(problem, forces=True, sectors_expected=4)

    def test_water_in_the_abelian_sectors(self) -> None:
        problem = self._problem(WATER, ("O", "H"))
        self._compare(problem, forces=True)

    def test_oxygen_triplet_in_spin_sectors(self) -> None:
        problem = self._problem(OXYGEN_TRIPLET, ("O",))
        for backend in _backends():
            with self.subTest(backend=backend):
                _, details, sectors, _ = self._solve(problem, backend, "auto")
                _, _, full, _ = self._solve(problem, backend, "off")
                self.assertTrue(sectors.converged and full.converged)
                self.assertAlmostEqual(sectors.energies.total, full.energies.total, delta=1.0e-8)
                up, down = sectors.spin
                self.assertAlmostEqual(
                    float(np.sum(up.occupations) - np.sum(down.occupations)), 2.0, delta=1.0e-6
                )


if __name__ == "__main__":
    unittest.main()
