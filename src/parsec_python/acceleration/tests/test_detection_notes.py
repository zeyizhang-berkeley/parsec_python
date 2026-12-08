"""The two report notes of the symmetry detection on a thread of their own (``PARSEC_OVERLAP_DETECTION_NOTES``).

``lost_operations_note`` and ``defect_centre_note`` say what the atom tolerance cost the structure and where a
defect centre came from.  Both are reports: the line of ``symmetry_detection`` must hold the same text whether
they were searched where the detection stands or on the thread, whose text the preparation puts into the line at
its end (the mark :data:`~parsec_python.acceleration.driver._DETECTION_NOTE_MARK` never reaches a report).  CPU
only: a small cell, one of whose atoms is 2e-4 bohr off the group, so that the first note is not empty.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from parsec_python.acceleration import driver as driver_module
from parsec_python.acceleration.driver import (
    _DETECTION_NOTE_MARK,
    _DetectionNotes,
    _resolve_detection_notes,
    detection_notes_overlap_setting,
    prepare_single_point,
)
from parsec_python.models import (
    Atom,
    PeriodicCell,
    PeriodicGridSettings,
    SCFSettings,
    SinglePointInput,
    SpeciesPotential,
)

DATA = Path(__file__).resolve().parents[2] / "tests" / "data"
_A = 10.2612  # bohr, the silicon cube of the test data


def _cell(offset: float = 0.0) -> SinglePointInput:
    """A silicon cube of eight atoms, the first one ``offset`` bohr off along x."""

    basis = np.array([
        [0.00, 0.00, 0.00], [0.00, 0.50, 0.50], [0.50, 0.00, 0.50], [0.50, 0.50, 0.00],
        [0.25, 0.25, 0.25], [0.25, 0.75, 0.75], [0.75, 0.25, 0.75], [0.75, 0.75, 0.25],
    ]) * _A
    basis[0, 0] += offset
    return SinglePointInput(
        atoms=[Atom("Si", tuple(position)) for position in basis],
        pseudopotentials={"Si": SpeciesPotential(DATA / "Si_POTRE.DAT", 1)},
        grid=PeriodicGridSettings(spacing=_A / 18.0, expansion_order=8),
        periodic_cell=PeriodicCell(lattice_vectors=np.diag([_A, _A, _A])),
        scf=SCFSettings(max_iterations=1, number_of_states=20),
    )


class SwitchTests(unittest.TestCase):
    def test_the_switch_is_auto_unless_named_off(self) -> None:
        for value, expected in ((None, "auto"), ("auto", "auto"), ("on", "auto"), ("1", "auto"),
                                ("off", "off"), ("0", "off"), (" Off ", "off")):
            with self.subTest(value=value), patch.dict(os.environ):
                os.environ.pop("PARSEC_OVERLAP_DETECTION_NOTES", None)
                if value is not None:
                    os.environ["PARSEC_OVERLAP_DETECTION_NOTES"] = value
                self.assertEqual(detection_notes_overlap_setting(), expected)
        with patch.dict(os.environ, {"PARSEC_OVERLAP_DETECTION_NOTES": "beside"}):
            with self.assertRaises(ValueError):
                detection_notes_overlap_setting()

    def test_the_mark_is_replaced_by_the_text_of_the_thread(self) -> None:
        preparation = driver_module._Preparation()
        notes = _DetectionNotes(lambda: "; a note of the detection", preparation.stages)
        line = "a group" + _DETECTION_NOTE_MARK + "; and what follows it"
        self.assertEqual(
            _resolve_detection_notes(line, notes),
            "a group; a note of the detection; and what follows it",
        )
        # The stages of the thread and of the wait at its join are recorded.
        stages = {record["stage"] for record in preparation.stages.records()}
        self.assertEqual(stages, {"detection_notes", "detection_notes_wait"})
        notes.close()

    def test_a_failure_of_the_thread_leaves_the_line_without_the_mark(self) -> None:
        preparation = driver_module._Preparation()

        def fails():
            raise RuntimeError("no note")

        notes = _DetectionNotes(fails, preparation.stages)
        self.assertEqual(_resolve_detection_notes("a group" + _DETECTION_NOTE_MARK, notes), "a group")
        notes.close()

    def test_a_line_without_the_mark_is_untouched(self) -> None:
        self.assertEqual(_resolve_detection_notes("a group", None), "a group")
        self.assertEqual(_resolve_detection_notes(None, None), None)


class DetectionTextTests(unittest.TestCase):
    """The line of the report, searched in line and on the thread, of a cell that loses operations."""

    @staticmethod
    def _detection(problem, value: str) -> str:
        environment = {name: text for name, text in os.environ.items()
                       if not name.startswith("PARSEC_OVERLAP_DETECTION_NOTES")}
        environment["PARSEC_OVERLAP_DETECTION_NOTES"] = value
        with patch.dict(os.environ, environment, clear=True):
            system = prepare_single_point(problem, backend="auto", symmetry="auto")
        return str(dict(system.backend_info.details).get("symmetry_detection"))

    def test_the_line_is_the_same_where_the_tolerance_costs_operations(self) -> None:
        if not DATA.joinpath("Si_POTRE.DAT").is_file():
            self.skipTest("no silicon table in the test data")
        problem = _cell(offset=2.0e-4)
        beside, in_line = self._detection(problem, "auto"), self._detection(problem, "off")
        self.assertNotIn(_DETECTION_NOTE_MARK, beside)
        self.assertEqual(beside, in_line)
        # the note itself is in the line (the structure keeps the group only to 2e-4 bohr)
        self.assertIn("but not within the atom tolerance", beside)

    def test_the_line_is_the_same_for_a_cell_that_keeps_its_group(self) -> None:
        if not DATA.joinpath("Si_POTRE.DAT").is_file():
            self.skipTest("no silicon table in the test data")
        problem = _cell()
        beside, in_line = self._detection(problem, "auto"), self._detection(problem, "off")
        self.assertNotIn(_DETECTION_NOTE_MARK, beside)
        self.assertEqual(beside, in_line)


if __name__ == "__main__":
    unittest.main()
