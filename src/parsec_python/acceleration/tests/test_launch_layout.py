"""The layout that ``scripts/run_multi_gpu_scf.sh`` chooses on several nodes (``benchmarks/launch_layout.py``).

One rank per node where the commuting operations the atoms keep about the origin are at least the node count, one
rank per GPU otherwise; a run without sectors (molecular dynamics, manual movements, ``Ignore_Symmetry``, movable
flags that leave no group) takes one rank per GPU at once, a hybrid functional keeps one rank per node, and a node
whose host memory one rank per GPU would fill keeps it too.  CPU only; the lines of the script are run by bash where
it is there.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import os
from pathlib import Path
import shutil
import subprocess
import unittest

import numpy as np

from parsec_python.acceleration.benchmarks import launch_layout
from parsec_python.models import Atom

_SCRIPT = Path(__file__).resolve().parents[4] / "scripts" / "run_multi_gpu_scf.sh"
_TOLERANCE = 1.0e-7


def _cluster(positions, symbols=None):
    """A problem-like object of a cluster at these positions (what the estimate and the choice read)."""

    from types import SimpleNamespace

    atoms = tuple(
        Atom(symbol=("C" if symbols is None else symbols[index]), position=tuple(float(value) for value in position))
        for index, position in enumerate(positions)
    )
    return SimpleNamespace(atoms=atoms, periodic_cell=None, recenter_geometry=False,
                           grid=SimpleNamespace(spacing=0.4, radius=10.0, domain_shape="sphere"),
                           scf=SimpleNamespace(is_hybrid=False))


def _cell(positions, side, symbols=None):
    from types import SimpleNamespace

    atoms = tuple(
        Atom(symbol=("C" if symbols is None else symbols[index]), position=tuple(float(value) for value in position))
        for index, position in enumerate(positions)
    )
    cell = SimpleNamespace(lattice_vectors=np.diag([side, side, side]), dimensions=3)
    return SimpleNamespace(atoms=atoms, periodic_cell=cell, recenter_geometry=False,
                           grid=SimpleNamespace(spacing=side / 18.0), scf=SimpleNamespace(is_hybrid=False))


class AbelianSectorEstimateTests(unittest.TestCase):
    def test_a_cluster_of_the_full_reflection_group_keeps_eight(self) -> None:
        # the eight corners of a cube about the origin: every diag(+-1, +-1, +-1) maps them onto each other
        corners = [(x, y, z) for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)]
        self.assertEqual(launch_layout.abelian_sector_estimate(_cluster(corners), _TOLERANCE), 8)

    def test_a_tetrahedral_cluster_keeps_four(self) -> None:
        # the four atoms of a methane-like tetrahedron: the identity and the three two-fold rotations (T_d, as the
        # nanodiamond series, whose weighted sectors are four)
        tetrahedron = [(1.0, 1.0, 1.0), (1.0, -1.0, -1.0), (-1.0, 1.0, -1.0), (-1.0, -1.0, 1.0)]
        self.assertEqual(launch_layout.abelian_sector_estimate(_cluster(tetrahedron), _TOLERANCE), 4)

    def test_a_cluster_off_the_group_keeps_the_identity_alone(self) -> None:
        tetrahedron = [(1.0, 1.0, 1.0), (1.0, -1.0, -1.0), (-1.0, 1.0, -1.0), (-1.0, -1.0, 1.1)]
        self.assertEqual(launch_layout.abelian_sector_estimate(_cluster(tetrahedron), _TOLERANCE), 1)

    def test_species_must_map_onto_their_own(self) -> None:
        positions = [(1.0, 0.0, 0.0), (-1.0, 0.0, 0.0)]
        self.assertEqual(launch_layout.abelian_sector_estimate(_cluster(positions), _TOLERANCE), 8)
        # the same positions with two species: only the four operations that keep x
        self.assertEqual(
            launch_layout.abelian_sector_estimate(_cluster(positions, ["C", "H"]), _TOLERANCE), 4
        )

    def test_a_cell_counts_modulo_its_lattice(self) -> None:
        # a cubic cell with an atom at the origin and one at the centre: every reflection maps both onto themselves
        side = 4.0
        self.assertEqual(
            launch_layout.abelian_sector_estimate(
                _cell([(0.0, 0.0, 0.0), (2.0, 2.0, 2.0)], side), _TOLERANCE
            ),
            8,
        )
        # an atom at a general position keeps only the identity and the reflection about the face it lies on
        # (z = side/2 goes to -side/2 = side/2 modulo the cell)
        self.assertEqual(
            launch_layout.abelian_sector_estimate(_cell([(0.5, 1.0, 2.0)], side), _TOLERANCE), 2
        )
        self.assertEqual(
            launch_layout.abelian_sector_estimate(_cell([(0.5, 1.0, 1.5)], side), _TOLERANCE), 1
        )

    def test_a_cell_whose_lattice_is_not_diagonal_is_not_counted(self) -> None:
        from types import SimpleNamespace

        problem = _cell([(0.0, 0.0, 0.0)], 4.0)
        lattice = np.array([[4.0, 0.0, 0.0], [2.0, 3.5, 0.0], [0.0, 0.0, 4.0]])
        problem.periodic_cell = SimpleNamespace(lattice_vectors=lattice, dimensions=3)
        self.assertIsNone(launch_layout.abelian_sector_estimate(problem, _TOLERANCE))

    def test_the_atoms_move_flag_fixes_are_a_species_of_their_own(self) -> None:
        # the cube keeps all eight reflections; with one corner fixed only the operations that keep that corner
        corners = [(x, y, z) for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)]
        problem = _cluster(corners)
        self.assertEqual(launch_layout.abelian_sector_estimate(problem, _TOLERANCE), 8)
        fixed = [True] + [False] * 7
        self.assertEqual(
            launch_layout.abelian_sector_estimate(problem, _TOLERANCE, fixed_atoms=fixed), 1
        )
        # flags of the wrong length are ignored (an estimate, never a refusal)
        self.assertEqual(
            launch_layout.abelian_sector_estimate(problem, _TOLERANCE, fixed_atoms=[True]), 8
        )

    def test_a_loose_tolerance_accepts_a_structure_slightly_off(self) -> None:
        tetrahedron = [(1.0, 1.0, 1.0), (1.0, -1.0, -1.0), (-1.0, 1.0, -1.0), (-1.0, -1.0, 1.0 + 1.0e-5)]
        self.assertEqual(launch_layout.abelian_sector_estimate(_cluster(tetrahedron), _TOLERANCE), 1)
        self.assertEqual(launch_layout.abelian_sector_estimate(_cluster(tetrahedron), 1.0e-4), 4)


class ChoiceTests(unittest.TestCase):
    """:func:`launch_layout.choose` on a prepared translation, with the parser patched out."""

    def _choice(self, translation, nodes, gpus=4, memory=256.0, points=1.0e6):
        from unittest.mock import patch

        arguments = argparse.Namespace(input=Path("parsec.in"), nodes=nodes, gpus_per_node=gpus, pp_dir=None)
        with (
            patch.object(launch_layout, "_node_memory_gib", return_value=memory),
            patch.object(launch_layout, "_grid_points", return_value=points),
            patch("parsec_python.Input.parse_parsec_input", return_value=translation),
        ):
            return launch_layout.choose(arguments)

    def _translation(self, problem, **fields):
        from types import SimpleNamespace

        return SimpleNamespace(problem=problem, molecular_dynamics=None, relaxation=None,
                               ignore_symmetry=False, use_symmetry=True, **fields)

    def test_one_node_keeps_one_rank(self) -> None:
        tetrahedron = [(1.0, 1.0, 1.0), (1.0, -1.0, -1.0), (-1.0, 1.0, -1.0), (-1.0, -1.0, 1.0)]
        layout, reason = self._choice(self._translation(_cluster(tetrahedron)), nodes=1)
        self.assertEqual(layout, "node")
        self.assertIn("one node", reason)

    def test_the_sectors_decide_on_several_nodes(self) -> None:
        tetrahedron = [(1.0, 1.0, 1.0), (1.0, -1.0, -1.0), (-1.0, 1.0, -1.0), (-1.0, -1.0, 1.0)]
        translation = self._translation(_cluster(tetrahedron))
        for nodes, expected in ((2, "node"), (4, "node"), (8, "gpu"), (16, "gpu")):
            with self.subTest(nodes=nodes):
                layout, reason = self._choice(translation, nodes=nodes)
                self.assertEqual(layout, expected, reason)
                self.assertIn("4 commuting operations", reason)

    def test_molecular_dynamics_and_manual_movements_take_one_rank_per_gpu(self) -> None:
        from types import SimpleNamespace

        tetrahedron = [(1.0, 1.0, 1.0), (1.0, -1.0, -1.0), (-1.0, 1.0, -1.0), (-1.0, -1.0, 1.0)]
        problem = _cluster(tetrahedron)
        for fields in (
            {"molecular_dynamics": SimpleNamespace(steps=10)},
            {"relaxation": SimpleNamespace(method="manual")},
            {"ignore_symmetry": True},
        ):
            with self.subTest(fields=tuple(fields)):
                translation = self._translation(problem)
                for name, value in fields.items():
                    setattr(translation, name, value)
                layout, reason = self._choice(translation, nodes=4)
                self.assertEqual(layout, "gpu", reason)
                self.assertIn("one basis", reason) if "basis" in reason else None

    def test_a_hybrid_keeps_one_rank_per_node(self) -> None:
        from types import SimpleNamespace

        problem = _cluster([(1.0, 1.0, 1.0), (-1.0, -1.0, 1.1)])
        problem.scf = SimpleNamespace(is_hybrid=True)
        layout, reason = self._choice(self._translation(problem), nodes=16)
        self.assertEqual(layout, "node")
        self.assertIn("hybrid", reason)

    def test_host_memory_keeps_one_rank_per_node(self) -> None:
        # a cell of 150 million points: one rank per GPU would hold about 4 x 36 GiB of the 128 GiB of this node
        problem = _cell([(0.5, 1.0, 2.0)], 4.0)
        layout, reason = self._choice(self._translation(problem), nodes=8, memory=128.0, points=1.5e8)
        self.assertEqual(layout, "node")
        self.assertIn("host memory", reason)
        # the same cell on a node of 1 TiB: one rank per GPU
        layout, _ = self._choice(self._translation(problem), nodes=8, memory=1024.0, points=1.5e8)
        self.assertEqual(layout, "gpu")

    def test_the_estimate_of_the_host_memory_holds_on_the_measured_runs(self) -> None:
        # diamond 22^3 (62.1 M points, 85,184 atoms) 24.0 GiB a rank, nanodiamond k18 (47.4 M, 21,951) 13.8,
        # diamond 26^3 (102.5 M, 140,608) 37.2 (scale.md, prod.md)
        for points, atoms, measured in ((62.1e6, 85184, 24.0), (47.4e6, 21951, 13.8), (102.5e6, 140608, 37.2)):
            estimate = (launch_layout.HOST_GIB_PER_MILLION_POINTS * points / 1.0e6
                        + launch_layout.HOST_GIB_PER_THOUSAND_ATOMS * atoms / 1.0e3)
            self.assertLess(abs(estimate - measured) / measured, 0.1, (points, atoms, estimate))


class ScriptTests(unittest.TestCase):
    def test_the_script_asks_the_chooser_only_without_a_flag(self) -> None:
        text = _SCRIPT.read_text()
        self.assertIn("--rank-per-node", text)
        self.assertIn("launch_layout", text)
        self.assertIn("PARSEC_LAUNCH_LAYOUT", text)

    def test_the_script_parses(self) -> None:
        bash = shutil.which("bash")
        if bash is None:
            self.skipTest("no bash")
        result = subprocess.run([bash, "-n", str(_SCRIPT)], capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_the_layout_of_a_flag_and_of_the_switch_reaches_srun(self) -> None:
        """With a fake ``srun`` on the path the script prints the layout and the rank count it starts."""

        bash = shutil.which("bash")
        if bash is None:
            self.skipTest("no bash")
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"bin").mkdir()
            (root/"bin"/"srun").write_text('#!/usr/bin/env bash\nprintf "SRUN %s\\n" "$*"\n')
            (root/"bin"/"srun").chmod(0o755)
            (root/"parsec.in").write_text("Boundary_Conditions: cluster\n")
            environment = {key: value for key, value in os.environ.items() if not key.startswith("PARSEC_")}
            environment.update(PATH=str(root/"bin") + os.pathsep + environment.get("PATH", ""),
                               SLURM_JOB_ID="1", SLURM_JOB_NUM_NODES="8", PARSEC_PYTHON="python")
            for flag, expected, ranks in (
                ("--rank-per-gpu", "one rank per GPU", "-n 32"),
                ("--rank-per-node", "one rank per node", "-n 8"),
            ):
                result = subprocess.run(
                    [bash, str(_SCRIPT), "--nodes", "8", flag, str(root/"parsec.in"), str(root/"out")],
                    capture_output=True, text=True, timeout=300, env=environment,
                )
                self.assertIn(f"Launch layout: {expected}", result.stdout, result.stderr)
                self.assertIn(ranks, result.stdout)
            # the switch without a flag, which does not read the input either
            result = subprocess.run(
                [bash, str(_SCRIPT), "--nodes", "8", str(root/"parsec.in"), str(root/"out")],
                capture_output=True, text=True, timeout=300,
                env={**environment, "PARSEC_LAUNCH_LAYOUT": "gpu"},
            )
            self.assertIn("PARSEC_LAUNCH_LAYOUT=gpu", result.stdout, result.stderr)
            self.assertIn("-n 32", result.stdout)
            # an input the chooser cannot read leaves the layout of before, with its reason
            result = subprocess.run(
                [bash, str(_SCRIPT), "--nodes", "8", str(root/"parsec.in"), str(root/"out")],
                capture_output=True, text=True, timeout=300, env=environment,
            )
            self.assertIn("Launch layout: one rank per node", result.stdout, result.stderr)
            self.assertIn("-n 8", result.stdout)


if __name__ == "__main__":
    unittest.main()
