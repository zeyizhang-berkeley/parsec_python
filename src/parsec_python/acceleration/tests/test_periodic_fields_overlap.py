"""The fields of a periodic cell that only one process reads, on a thread beside its projectors.

``PARSEC_OVERLAP_PERIODIC_FIELDS=auto`` builds the local ionic potential, the starting and core densities, the
Ewald ion-ion energy and the alpha-Z term of a cell on a thread while the preparation builds its kinetic operator
and projectors (``SCF/pbc.prepare_periodic_single_point`` with ``fields_beside``,
``driver._OverlappedPeriodicFields``); ``off`` builds them in line, as before.  Every array must be identical bit
for bit, and the thread must be joined on every way out of the preparation.  CPU only.
"""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

import numpy as np

from parsec_python.acceleration import driver as driver_module
from parsec_python.acceleration.driver import periodic_fields_overlap_setting, prepare_single_point
from parsec_python.SCF import pbc as periodic
from parsec_python.tests.unit.test_setup_report_overlap import DATA  # the silicon table of the test data
from parsec_python.models import (
    Atom,
    PeriodicCell,
    PeriodicGridSettings,
    SCFSettings,
    SinglePointInput,
    SpeciesPotential,
)

_A = 10.2612  # bohr
_BASIS = np.array([
    [0.00, 0.00, 0.00], [0.00, 0.50, 0.50], [0.50, 0.00, 0.50], [0.50, 0.50, 0.00],
    [0.25, 0.25, 0.25], [0.25, 0.75, 0.75], [0.75, 0.25, 0.75], [0.75, 0.75, 0.25],
]) * _A


def _cell() -> SinglePointInput:
    return SinglePointInput(
        atoms=[Atom("Si", tuple(position)) for position in _BASIS],
        pseudopotentials={"Si": SpeciesPotential(DATA / "Si_POTRE.DAT", 1)},
        grid=PeriodicGridSettings(spacing=_A / 16.0, expansion_order=8),
        periodic_cell=PeriodicCell(lattice_vectors=np.diag([_A, _A, _A])),
        scf=SCFSettings(max_iterations=1, number_of_states=20),
    )


def _fields(system):
    reference = system.reference
    return {
        "ionic_potential": np.asarray(reference.ionic_potential),
        "initial_density": np.asarray(reference.initial_density),
        "core_density": np.asarray(reference.core_density),
        "projectors": np.asarray(reference.nonlocal_operator.projectors.toarray()),
        "ion_ion_energy": float(reference.ion_ion_energy),
        "alpha_z_energy": float(reference.alpha_z_energy),
        "atomic_reference_correction": float(reference.atomic_reference_correction),
    }


class SwitchTests(unittest.TestCase):
    def test_the_switch_is_auto_unless_named_off(self) -> None:
        for value, expected in ((None, "auto"), ("auto", "auto"), ("on", "auto"), ("1", "auto"),
                                ("off", "off"), ("0", "off"), (" OFF ", "off")):
            with self.subTest(value=value), patch.dict(os.environ):
                os.environ.pop("PARSEC_OVERLAP_PERIODIC_FIELDS", None)
                if value is not None:
                    os.environ["PARSEC_OVERLAP_PERIODIC_FIELDS"] = value
                self.assertEqual(periodic_fields_overlap_setting(), expected)
        with patch.dict(os.environ, {"PARSEC_OVERLAP_PERIODIC_FIELDS": "beside"}):
            with self.assertRaises(ValueError):
                periodic_fields_overlap_setting()

    def test_the_hook_of_the_reference_preparation_runs_the_fields_and_keeps_the_projectors_here(self) -> None:
        """``fields_beside`` must receive the fields alone, and the projectors must stay on the calling thread."""

        if not DATA.joinpath("Si_POTRE.DAT").is_file():
            self.skipTest("no silicon table in the test data")
        calls: list[str] = []

        class Handle:
            def __init__(self, build):
                self._build = build

            def result(self):
                calls.append("fields")
                return self._build()

        def beside(build):
            calls.append("start")
            return Handle(build)

        original = periodic._geometry_projectors

        def projectors(*arguments):
            calls.append("projectors")
            return original(*arguments)

        with patch.object(periodic, "_geometry_projectors", projectors):
            system = periodic.prepare_periodic_single_point(_cell(), fields_beside=beside)
        # started before the projectors, joined after them
        self.assertEqual(calls, ["start", "projectors", "fields"])
        self.assertIsNotNone(system.ionic_potential)
        self.assertEqual(system.nonlocal_operator.projectors.shape[0], system.grid.size)


class FieldsAreIdenticalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not DATA.joinpath("Si_POTRE.DAT").is_file():
            raise unittest.SkipTest("no silicon table in the test data")
        cls.problem = _cell()

    def _prepare(self, value: str):
        environment = {name: text for name, text in os.environ.items()
                       if not name.startswith("PARSEC_OVERLAP_PERIODIC_FIELDS")}
        environment["PARSEC_OVERLAP_PERIODIC_FIELDS"] = value
        environment["PARSEC_OVERLAP_CUDA_INITIALIZATION"] = "0"
        with patch.dict(os.environ, environment, clear=True):
            return prepare_single_point(self.problem, backend="auto", symmetry="auto")

    def test_every_field_is_identical_bit_for_bit(self) -> None:
        beside, in_line = self._prepare("auto"), self._prepare("off")
        left, right = _fields(beside), _fields(in_line)
        for key, value in left.items():
            other = right[key]
            if isinstance(value, float):
                self.assertEqual(value, other, key)
            else:
                self.assertEqual(value.dtype, other.dtype, key)
                self.assertTrue(np.array_equal(value, other), key)

    def test_the_report_says_where_the_fields_were_built(self) -> None:
        beside = dict(self._prepare("auto").backend_info.details)
        in_line = dict(self._prepare("off").backend_info.details)
        self.assertEqual(beside["periodic_fields_setup"], "overlapped with the projectors")
        self.assertGreater(float(beside["periodic_fields_setup_seconds"]), 0.0)
        self.assertGreaterEqual(float(beside["periodic_fields_setup_wait_seconds"]), 0.0)
        self.assertEqual(in_line["periodic_fields_setup"], "inline")
        self.assertNotIn("periodic_fields_setup_seconds", in_line)

    def test_the_stages_name_the_thread(self) -> None:
        stages = {record["stage"]: record["thread"] for record in self._prepare("auto").preparation_stages}
        self.assertIn("periodic_fields", stages)
        self.assertTrue(stages["periodic_fields"].startswith("parsec-periodic-fields"), stages)
        self.assertEqual(stages["periodic_fields_wait"], "MainThread")

    def test_a_failure_of_the_thread_is_raised_by_the_preparation(self) -> None:
        def explode(*arguments, **options):
            raise RuntimeError("no fields")

        with patch.object(periodic, "_geometry_terms", explode):
            with self.assertRaises(RuntimeError):
                self._prepare("auto")


if __name__ == "__main__":
    unittest.main()
