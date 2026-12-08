"""The report blocks a reporter builds on a thread beside the preparation (``start_setup_reports``).

The symmetry block of ``symmetries.f90`` and the ion-ion force table of ``forceion.f90`` read the atoms, the ionic
charges and the radius of the domain, which the input gives: the thread builds them while the caller prepares the
system, and the set-up takes them where the preparation gave the same atoms and charges.  The text must be the one
the set-up writes without the thread, every line, and a preparation whose atoms differ (a recentred geometry the
thread did not follow) must fall back to the lines of the system.
"""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from parsec_python.models import (
    Atom,
    GridSettings,
    HartreeSettings,
    SCFSettings,
    SinglePointInput,
    SpeciesPotential,
)
from parsec_python.Output.parsec_output import ParsecTextReporter, setup_reports_overlap_setting
from parsec_python.SCF import prepare_single_point

DATA = Path(__file__).resolve().parents[1] / "data"
ANGSTROM = 1.8897261254578281
POSITIONS = ANGSTROM * np.array(
    [[1.1, 0.0, 0.0], [-1.1, 0.0, 0.0], [0.0, 1.1, 0.0], [0.0, -1.1, 0.0]]
)


def _problem(recenter: bool = False) -> SinglePointInput:
    return SinglePointInput(
        atoms=[Atom("H", position) for position in POSITIONS],
        pseudopotentials={"H": SpeciesPotential(DATA / "H_POTRE.DAT", 0)},
        grid=GridSettings(spacing=0.8, radius=5.0 * ANGSTROM, expansion_order=8),
        scf=SCFSettings(max_iterations=1, number_of_states=6),
        hartree=HartreeSettings(),
        recenter_geometry=recenter,
    )


def _translation(problem):
    from types import SimpleNamespace

    return SimpleNamespace(
        problem=problem, output_level=1, molecular_dynamics=None, relaxation=None,
        ignore_symmetry=False, use_symmetry=True, domain=None, grid_shift=None,
        standard_orientation=None, warnings=(), routines=None, nscf=None, bands=None,
        polarizability_field=None, output_files=None, domain_energy_tolerance=1.0e-3,
        boundary_tolerance_from="default", domain_rule_seconds=0.0,
        point_charge_type_counts=(), movable=None,
    )


class SetupReportOverlapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.problem = _problem()
        cls.system = prepare_single_point(cls.problem)

    def _report(self, *, overlap: bool, system=None, problem=None) -> tuple[str, ParsecTextReporter]:
        lines: list[str] = []
        environment = {name: value for name, value in os.environ.items()
                       if not name.startswith("PARSEC_OVERLAP_SETUP_REPORTS")}
        if not overlap:
            environment["PARSEC_OVERLAP_SETUP_REPORTS"] = "off"
        with patch.dict(os.environ, environment, clear=True):
            reporter = ParsecTextReporter(lines.append, _translation(problem or self.problem))
            reporter.start_setup_reports()
            reporter.setup(system or self.system)
        return "\n".join(lines), reporter

    def test_the_switch_is_auto_unless_named_off(self) -> None:
        for value, expected in ((None, "auto"), ("auto", "auto"), ("1", "auto"), ("on", "auto"),
                                ("off", "off"), ("0", "off"), (" OFF ", "off")):
            with self.subTest(value=value), patch.dict(os.environ):
                os.environ.pop("PARSEC_OVERLAP_SETUP_REPORTS", None)
                if value is not None:
                    os.environ["PARSEC_OVERLAP_SETUP_REPORTS"] = value
                self.assertEqual(setup_reports_overlap_setting(), expected)
        with patch.dict(os.environ, {"PARSEC_OVERLAP_SETUP_REPORTS": "beside"}):
            with self.assertRaises(ValueError):
                setup_reports_overlap_setting()

    def test_the_text_of_the_thread_is_the_text_of_the_set_up(self) -> None:
        with_thread, reporter = self._report(overlap=True)
        without, plain = self._report(overlap=False)
        self.assertEqual(with_thread, without)
        self.assertEqual(sorted(reporter.setup_reports_used), ["ion_ion_forces", "space_group"])
        self.assertEqual(plain.setup_reports_used, ())
        self.assertGreater(reporter.setup_report_seconds, 0.0)
        # the blocks are in the text (they are what the thread built)
        self.assertIn("Forces from ion-ion interaction", with_thread)
        self.assertIn("Symmetry Properties", with_thread)

    def test_atoms_the_preparation_moved_fall_back_to_the_set_up(self) -> None:
        # The thread follows the recentring rule of the input; a system prepared from another geometry must not
        # take its lines.
        moved = prepare_single_point(replace(self.problem, atoms=[
            Atom("H", position + np.array([0.3, 0.0, 0.0])) for position in POSITIONS
        ]))
        text, reporter = self._report(overlap=True, system=moved)
        self.assertEqual(reporter.setup_reports_used, ())
        plain, _ = self._report(overlap=False, system=moved)
        self.assertEqual(text, plain)

    def test_a_recentred_input_is_followed(self) -> None:
        problem = _problem(recenter=True)
        system = prepare_single_point(problem)
        text, reporter = self._report(overlap=True, system=system, problem=problem)
        self.assertEqual(sorted(reporter.setup_reports_used), ["ion_ion_forces", "space_group"])
        plain, _ = self._report(overlap=False, system=system, problem=problem)
        self.assertEqual(text, plain)

    def test_point_charges_start_no_thread(self) -> None:
        from parsec_python.models import PointCharge

        problem = replace(self.problem, point_charges=(PointCharge(1.0, (0.0, 0.0, 3.0)),))
        lines: list[str] = []
        reporter = ParsecTextReporter(lines.append, _translation(problem))
        reporter.start_setup_reports()
        self.assertIsNone(reporter._setup_reports)
        reporter.join_setup_reports()

    def test_the_thread_is_joined_without_a_set_up(self) -> None:
        lines: list[str] = []
        reporter = ParsecTextReporter(lines.append, _translation(self.problem))
        reporter.start_setup_reports()
        reporter.join_setup_reports()
        reporter.join_setup_reports()  # a second call does nothing
        self.assertEqual(lines, [])


if __name__ == "__main__":
    unittest.main()
