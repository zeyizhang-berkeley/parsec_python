"""The later-SCF Chebyshev degree near convergence and its restoration in a stalled loop (``SCF/filter_degree``).

``PARSEC_FILTER_DEGREE_STALL=off`` must lower the degree exactly as PARSEC 1.5's rule (``parsec.F90`` l.1942-1952:
one per iteration beyond ``Chebyshev_Degree_Decrease_After`` while the weighted residual is below the approach
criterion, down to the minimum, never raised); ``auto`` must agree with it while the residual halves within
:data:`STALL_WINDOW` iterations of the residual at the last reset (the anchor), and give the starting degree back, for
good, after :data:`STALL_WINDOW` iterations without halving it.  The NOTE goes to one record, and to none where
PARSEC's spectral-width floor already keeps the degree.  ``PARSEC_APPROACH_CRITERION`` sets the default approach
criterion of a loop: 100 (``off``, the default), 10 (``auto``) or 2 (``fortran``) times its criterion, an explicit
``Convergence_Criterion_Approach`` winning; ``PARSEC_FORTRAN_NUMERICS=on`` takes ``off``; an unknown value is refused,
by the command line before the SCF and when a loop's schedule is built.
"""

from __future__ import annotations

import contextlib
import io
import os
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

import parsec_python.Eigensolvers.subspace as subspace
from parsec_python.models import SCFSettings
from parsec_python.Eigensolvers.filter_plan import (
    AUTO_DEFAULT,
    AUTO_MAXIMUM,
    AUTO_MINIMUM,
    AUTO_SWITCH,
    TARGET_DAMPING,
    automatic_filter_degree,
    damping_rate,
    filter_degree_auto_setting,
    last_automatic_degree,
    record_automatic_degree,
)
from parsec_python.Eigensolvers.subspace import SubspaceSettings, subspace_filter_degree
from parsec_python.SCF.filter_degree import (
    APPROACH_DEFAULT,
    APPROACH_SWITCH,
    AUTOMATIC_NOTE_STEP,
    DEFAULT,
    STALL_DECADE,
    STALL_PROGRESS,
    STALL_WINDOW,
    SWITCH,
    LaterFilterDegree,
    approach_criterion_setting,
    approach_factor,
    filter_degree_stall_setting,
)

_DATA = Path(__file__).resolve().parents[1] / "data"


def parsec_rule(residuals, *, degree=15, minimum=10, approach=1.0e-4, after=4):
    """The degrees of PARSEC 1.5's rule after each iteration (the code this module replaced in the loops)."""

    degrees = []
    for iteration, residual in enumerate(residuals, start=1):
        if iteration > after and residual < approach and degree > minimum:
            degree -= 1
        degrees.append(degree)
    return degrees


def schedule_degrees(residuals, *, restore, degree=15, minimum=10, approach=1.0e-4, after=4):
    schedule = LaterFilterDegree(degree=degree, minimum=minimum, restore=restore)
    return [schedule.after_iteration(i, r, approach, after) for i, r in enumerate(residuals, start=1)], schedule


#: dropped at iteration 6 (9e-5 below the approach criterion 1e-4), then a plateau that never halves 9e-5
STALLED = [1e-2, 5e-3, 1e-3, 5e-4, 2e-4, 9e-5, 8e-5] + [8.5e-5] * 40


class SwitchTests(unittest.TestCase):
    def test_default_and_values(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(SWITCH, None)
            self.assertEqual(filter_degree_stall_setting(), DEFAULT)
        for value, expected in (("auto", "auto"), (" OFF ", "off"), ("", DEFAULT)):
            with mock.patch.dict(os.environ, {SWITCH: value}):
                self.assertEqual(filter_degree_stall_setting(), expected)
        with mock.patch.dict(os.environ, {SWITCH: "on"}):
            with self.assertRaises(ValueError):
                filter_degree_stall_setting()

    def test_for_loop_reads_the_switch(self):
        with mock.patch.dict(os.environ, {SWITCH: "off"}):
            self.assertFalse(LaterFilterDegree.for_loop(15, 10).restore)
        with mock.patch.dict(os.environ, {SWITCH: "auto"}):
            self.assertTrue(LaterFilterDegree.for_loop(15, 10).restore)


class ScheduleTests(unittest.TestCase):
    def test_off_is_parsec_rule_on_random_histories(self):
        rng = np.random.default_rng(20261123)
        for _ in range(200):
            residuals = 10.0 ** rng.uniform(-7.0, -2.0, size=int(rng.integers(1, 60)))
            approach = float(10.0 ** rng.uniform(-6.0, -3.0))
            after = int(rng.integers(0, 6))
            minimum = int(rng.integers(4, 14))
            degree = int(rng.integers(minimum - 2, 25))
            expected = parsec_rule(residuals, degree=degree, minimum=minimum, approach=approach, after=after)
            got, _ = schedule_degrees(residuals, restore=False, degree=degree, minimum=minimum, approach=approach,
                                      after=after)
            self.assertEqual(got, expected)

    def test_steady_decay_never_restores(self):
        # any decay that halves the residual within the window, from just below the approach criterion
        for rate in (0.4, 0.8, 0.9, 0.92, 0.95):
            residuals = list(1.2e-4 * rate ** np.arange(400))
            got, schedule = schedule_degrees(residuals, restore=True)
            self.assertIsNone(schedule.restored_at, rate)
            self.assertEqual(got, parsec_rule(residuals))

    def test_auto_restores_after_a_stall(self):
        got, schedule = schedule_degrees(STALLED, restore=True)
        off = parsec_rule(STALLED)
        restored = 6 + STALL_WINDOW
        self.assertEqual(schedule.restored_at, restored)
        self.assertEqual(got[: restored - 1], off[: restored - 1])
        self.assertEqual(got[restored - 1:], [15] * (len(STALLED) - restored + 1))
        self.assertEqual(off[-1], 10)

    def test_a_halving_of_the_anchor_restarts_the_count(self):
        plateau = [8.5e-5] * (STALL_WINDOW - 2)
        # 4e-5 halves the anchor 9e-5: a new anchor; 3.9e-5 does not halve it again within the window
        residuals = [1e-2, 5e-3, 1e-3, 5e-4, 2e-4, 9e-5] + plateau + [4e-5] + [3.9e-5] * (STALL_WINDOW - 1) + [1e-6]
        got, schedule = schedule_degrees(residuals, restore=True)
        self.assertIsNone(schedule.restored_at)
        self.assertEqual(got, parsec_rule(residuals))
        # two more iterations on the plateau before the halving give the degree back
        residuals = [1e-2, 5e-3, 1e-3, 5e-4, 2e-4, 9e-5] + plateau + [8.5e-5, 8.5e-5, 4e-5]
        _, schedule = schedule_degrees(residuals, restore=True)
        self.assertEqual(schedule.restored_at, 6 + STALL_WINDOW)
        self.assertEqual(STALL_PROGRESS, 0.5)

    def test_progress_is_measured_against_the_anchor_not_the_running_minimum(self):
        # 0.97 per iteration: the residual takes 23 iterations to halve the anchor, so the count reaches the window;
        # a running minimum would also have counted every 0.9 decay (test_steady_decay_never_restores) as a stall
        residuals = list(9.9e-5 * 0.97 ** np.arange(60))
        _, schedule = schedule_degrees(residuals, restore=True)
        self.assertEqual(schedule.restored_at, 1 + STALL_WINDOW + 4)

    def test_restoration_is_final(self):
        residuals = [1e-2, 5e-3, 1e-3, 5e-4, 2e-4, 9e-5] + [9.5e-5] * STALL_WINDOW + [1e-6, 1e-7, 1e-8]
        got, schedule = schedule_degrees(residuals, restore=True)
        self.assertIsNotNone(schedule.restored_at)
        self.assertEqual(got[-3:], [15, 15, 15])

    def test_no_restoration_below_the_decade_of_the_approach_criterion(self):
        # dropped at 9e-5 (approach 1e-4), converged on to 5e-6 (below 1e-5), then a plateau: another cause
        residuals = [1e-2, 5e-3, 1e-3, 5e-4, 2e-4, 9e-5, 3e-5, 1e-5, 5e-6] + [6e-6] * (2 * STALL_WINDOW)
        got, schedule = schedule_degrees(residuals, restore=True)
        self.assertIsNone(schedule.restored_at)
        self.assertEqual(got, parsec_rule(residuals))
        # an erratic loop of a loose criterion (5e-3 Ry, approach 0.5): dropped at the fifth iteration, converged
        # thirty-fold, then swinging
        erratic = [0.36, 0.24, 0.17, 0.45, 0.37, 0.37, 0.16, 0.14, 0.042, 0.23, 0.19, 0.077, 0.076, 0.019, 0.073,
                   0.087, 0.082, 0.013, 0.14, 0.065, 0.027, 0.24, 0.082, 0.072, 0.068, 0.023] * 3
        got, schedule = schedule_degrees(erratic, restore=True, approach=0.5)
        self.assertIsNone(schedule.restored_at)
        self.assertEqual(got, parsec_rule(erratic, approach=0.5))
        self.assertEqual(STALL_DECADE, 0.1)

    def test_no_restoration_before_the_first_drop(self):
        residuals = [1e-2] * 30
        got, schedule = schedule_degrees(residuals, restore=True)
        self.assertEqual(got, [15] * 30)
        self.assertIsNone(schedule.restored_at)


class NoteTests(unittest.TestCase):
    def setUp(self):
        self._floor = subspace._LAST_SPECTRAL_FLOOR[0]
        subspace._LAST_SPECTRAL_FLOOR[0] = 0

    def tearDown(self):
        subspace._LAST_SPECTRAL_FLOOR[0] = self._floor

    def test_the_note_goes_to_one_record(self):
        schedule = LaterFilterDegree(degree=15, minimum=10, restore=True)
        notes = []
        for iteration, residual in enumerate(STALLED, start=1):
            notes.append(schedule.take_note())
            schedule.after_iteration(iteration, residual, 1.0e-4, 4)
            notes.append(schedule.take_note())
        lines = [note for note in notes if note]
        self.assertEqual(len(lines), 1)
        (line,) = lines[0]
        self.assertIn("returns to 15", line)
        self.assertIn(f"lowered to {schedule.lowest}", line)
        self.assertIn(f"after iteration {6 + STALL_WINDOW}", line)
        self.assertIn(SWITCH, line)
        _, off = schedule_degrees(STALLED, restore=False)
        self.assertEqual(off.take_note(), ())

    def test_no_note_where_the_spectral_width_floor_keeps_the_degree(self):
        for floor, expect_note, shown in ((15, False, None), (16, False, None), (11, True, 11), (8, True, 10)):
            subspace._LAST_SPECTRAL_FLOOR[0] = floor
            _, schedule = schedule_degrees(STALLED, restore=True)
            note = schedule.take_note()
            self.assertEqual(bool(note), expect_note, floor)
            if note:
                self.assertIn(f"lowered to {shown}", note[0])

    def test_the_floor_of_the_table(self):
        self.assertEqual([subspace.spectral_width_floor(0.0, width) for width in (1500, 1300, 1100, 900, 500)],
                         [15, 11, 9, 8, 0])
        self.assertEqual(subspace._adapt_polynomial_degree(10, 0.0, 1500.0), 15)
        self.assertEqual(subspace.last_spectral_width_floor(), 15)
        self.assertEqual(subspace._adapt_polynomial_degree(12, 0.0, 500.0), 12)
        self.assertEqual(subspace.last_spectral_width_floor(), 0)



class ApproachCriterionTests(unittest.TestCase):
    def _environment(self, **values):
        names = (APPROACH_SWITCH, "PARSEC_FORTRAN_NUMERICS")
        environment = {name: value for name, value in os.environ.items() if name not in names}
        environment.update(values)
        return mock.patch.dict(os.environ, environment, clear=True)

    def test_default_and_values(self):
        with self._environment():
            self.assertEqual(approach_criterion_setting(), APPROACH_DEFAULT)
            self.assertEqual(APPROACH_DEFAULT, "off")
            self.assertEqual(approach_factor(), 100.0)
        for value, expected, factor in (("auto", "auto", 10.0), (" OFF ", "off", 100.0), ("fortran", "fortran", 2.0),
                                        ("", "off", 100.0)):
            with self._environment(**{APPROACH_SWITCH: value}):
                self.assertEqual(approach_criterion_setting(), expected)
                self.assertEqual(approach_factor(), factor)
        for value in ("on", "10", "2x"):
            with self._environment(**{APPROACH_SWITCH: value}):
                with self.assertRaisesRegex(ValueError, APPROACH_SWITCH):
                    approach_criterion_setting()
                # a loop built through the API refuses it when its schedule is built
                with self.assertRaisesRegex(ValueError, APPROACH_SWITCH):
                    LaterFilterDegree.for_loop(15, 10)

    def test_the_umbrella_keeps_the_earlier_factor(self):
        with self._environment(PARSEC_FORTRAN_NUMERICS="on"):
            self.assertEqual(approach_criterion_setting(), "off")
        with self._environment(PARSEC_FORTRAN_NUMERICS="on", **{APPROACH_SWITCH: "fortran"}):
            self.assertEqual(approach_criterion_setting(), "fortran")

    def test_the_settings_follow_the_switch_and_the_label_wins(self):
        settings = SCFSettings(convergence_criterion=2.0e-4)
        written = replace(settings, convergence_criterion_approach=5.0e-3)
        for value, expected in (("auto", 2.0e-3), ("off", 2.0e-2), ("fortran", 4.0e-4)):
            with self._environment(**{APPROACH_SWITCH: value}):
                self.assertAlmostEqual(settings.approach_criterion, expected, delta=1e-18)
                # a loop criterion (Relaxation_SCF_Upscale) scales it alike
                self.assertAlmostEqual(
                    replace(settings, convergence_criterion=1.0e-6).approach_criterion, expected / 200.0, delta=1e-16
                )
                self.assertEqual(written.approach_criterion, 5.0e-3)
        # the default is 100 x the criterion, as before
        with self._environment():
            self.assertEqual(settings.approach_criterion, 100.0 * settings.convergence_criterion)
        # the text of the settings (cache keys of the accelerated driver) does not depend on the switch
        with self._environment(**{APPROACH_SWITCH: "auto"}):
            text_auto = repr(settings)
        with self._environment():
            self.assertEqual(repr(settings), text_auto)

    def test_off_lowers_the_degree_where_100_times_the_criterion_did(self):
        residuals = [1e-1, 5e-2, 3e-2, 1.5e-2, 8e-3, 4e-3, 1.5e-3, 6e-4, 3e-4, 1.5e-4]
        settings = SCFSettings(convergence_criterion=2.0e-4)
        degrees = {}
        for value in ("off", "auto", "fortran"):
            with self._environment(**{APPROACH_SWITCH: value}):
                degrees[value], _ = schedule_degrees(residuals, restore=False, approach=settings.approach_criterion)
        self.assertEqual(degrees["off"], parsec_rule(residuals, approach=2.0e-2))
        self.assertEqual(degrees["auto"], parsec_rule(residuals, approach=2.0e-3))
        self.assertEqual(degrees["fortran"], parsec_rule(residuals, approach=4.0e-4))
        # under off from iteration 5, under auto from iteration 7, under fortran from iteration 9
        self.assertEqual(degrees["off"][4:7], [14, 13, 12])
        self.assertEqual(degrees["auto"][4:8], [15, 15, 14, 13])
        self.assertEqual(degrees["fortran"][6:10], [15, 15, 14, 13])

    def test_the_command_line_refuses_an_unknown_value_before_the_scf(self):
        from parsec_python import cli

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            shutil.copy(_DATA / "H_POTRE.DAT", folder / "H_POTRE.DAT")
            path = folder / "parsec.in"
            path.write_text((_DATA / "H_cli_smoke.in").read_text())
            error = io.StringIO()
            with self._environment(**{APPROACH_SWITCH: "sometimes"}), contextlib.redirect_stderr(error):
                status = cli.main([str(path)])
            self.assertEqual(status, 2)
            self.assertIn(f"Input error: {APPROACH_SWITCH} must be auto, off or fortran", error.getvalue())
            self.assertFalse((folder / "parsec.out").exists())


#: An interval and a frontier of each kind the rule meets: a coarse soft grid, a fine hard grid, a metal whose
#: buffer ends just above the Fermi level, and a small molecule (the numbers of section 3 of the stream's notes).
INTERVALS = {
    "coarse": (-36.0, 100.0, -36.4),
    "fine": (1.64, 400.0, 1.21),
    "metal": (2.28, 420.0, 1.71),
    "molecule": (1.59, 153.6, -0.06),
}


class AutomaticDegreeTests(unittest.TestCase):
    """``Chebyshev_Degree: auto``: the degree of a pass from the damping its own interval gives the frontier."""

    def _environment(self, **values):
        names = (AUTO_SWITCH, "PARSEC_FORTRAN_NUMERICS")
        environment = {name: value for name, value in os.environ.items() if name not in names}
        environment.update(values)
        return mock.patch.dict(os.environ, environment, clear=True)

    def test_the_switch(self):
        with self._environment():
            self.assertEqual(filter_degree_auto_setting(), AUTO_DEFAULT)
        for value, expected in (("auto", "auto"), (" OFF ", "off"), ("", AUTO_DEFAULT)):
            with self._environment(**{AUTO_SWITCH: value}):
                self.assertEqual(filter_degree_auto_setting(), expected)
        with self._environment(**{AUTO_SWITCH: "on"}):
            with self.assertRaises(ValueError):
                filter_degree_auto_setting()
        # PARSEC 1.5's fixed degree under the umbrella
        with self._environment(PARSEC_FORTRAN_NUMERICS="on"):
            self.assertEqual(filter_degree_auto_setting(), "off")

    def test_the_rate_is_the_chebyshev_one_and_zero_without_damping(self):
        for lower, upper, level in INTERVALS.values():
            center, half = 0.5 * (upper + lower), 0.5 * (upper - lower)
            self.assertAlmostEqual(
                damping_rate(lower, upper, level), np.arccosh((center - level) / half), delta=1e-12
            )
        # a level inside or above the interval, and an empty interval: no damping is defined
        self.assertEqual(damping_rate(1.0, 100.0, 50.0), 0.0)
        self.assertEqual(damping_rate(1.0, 100.0, 1.0), 0.0)
        self.assertEqual(damping_rate(100.0, 1.0, 0.0), 0.0)
        self.assertEqual(damping_rate(1.0, 1.0, 0.0), 0.0)

    def test_the_degree_is_the_smallest_that_reaches_the_target(self):
        for name, (lower, upper, level) in INTERVALS.items():
            degree = automatic_filter_degree(lower, upper, level)
            rate = damping_rate(lower, upper, level)
            self.assertGreaterEqual(degree, AUTO_MINIMUM, name)
            self.assertLessEqual(degree, AUTO_MAXIMUM, name)
            if AUTO_MINIMUM < degree < AUTO_MAXIMUM:
                self.assertGreaterEqual(np.cosh(degree * rate), TARGET_DAMPING, name)
                self.assertLess(np.cosh((degree - 1) * rate), TARGET_DAMPING, name)
        # the law: the degree grows as the square root of the interval's width (the grid's 1/h^2)
        wide = automatic_filter_degree(1.64, 4.0 * 400.0, 1.21)
        self.assertAlmostEqual(wide / automatic_filter_degree(1.64, 400.0, 1.21), 2.0, delta=0.12)

    def test_the_rule_does_not_turn_on_the_per_column_plan(self):
        from parsec_python.Eigensolvers.filter_plan import later_filter_blocks

        # a basis whose deep columns the plan does lower (40 Ritz values from -2 to 1.8 Ry below the interval)
        lower, upper, level = 1.9, 150.0, -0.3
        values = np.linspace(-2.0, 1.8, 40)
        plain = SubspaceSettings(polynomial_degree=15, block_size=6)
        rule = SubspaceSettings(
            polynomial_degree=15, block_size=6, frontier_level=level, automatic_degree=True, occupied_movement=0.0
        )
        self.assertEqual(
            later_filter_blocks(plain, values, lower, upper, 15, values.size),
            later_filter_blocks(rule, values, lower, upper, 15, values.size),
        )
        # the plan's own field still plans (PARSEC_FILTER_DEGREE_PLAN=rate sets it in the loops)
        planned = SubspaceSettings(polynomial_degree=15, block_size=6, occupied_level=level)
        self.assertNotEqual(
            later_filter_blocks(plain, values, lower, upper, 15, values.size),
            later_filter_blocks(planned, values, lower, upper, 15, values.size),
        )

    def test_the_rule_waits_for_a_settled_frontier(self):
        lower, upper, level = INTERVALS["fine"]
        gap = lower - level
        # a frontier that moved further than the gap it would measure: the pass keeps its degree
        self.assertIsNone(automatic_filter_degree(lower, upper, level, movement=2.0 * gap))
        self.assertIsNotNone(automatic_filter_degree(lower, upper, level, movement=0.5 * gap))
        self.assertIsNotNone(automatic_filter_degree(lower, upper, level, movement=None))
        settings = SubspaceSettings(
            polynomial_degree=15, frontier_level=level, automatic_degree=True, occupied_movement=2.0 * gap
        )
        self.assertEqual(subspace_filter_degree(settings, 15, lower, upper), 15)
        # and the first later pass of a loop keeps it whatever the levels say (its lower bound is the first
        # solve's largest Ritz value, not a bound of a converged subspace)
        settled = replace(settings, occupied_movement=0.0)
        self.assertEqual(subspace_filter_degree(settled, 15, lower, upper, first_pass=True), 15)
        self.assertGreater(subspace_filter_degree(settled, 15, lower, upper), 15)

    def test_the_schedule_measures_the_movement_of_the_frontier(self):
        schedule = LaterFilterDegree.for_loop(15, 10)
        self.assertIsNone(schedule.occupied_movement)
        levels, occupations = np.array([-1.0, -0.5, 0.2]), np.array([1.0, 1.0, 0.0])
        schedule.note_levels(levels, occupations)
        self.assertEqual(schedule.occupied_level, -0.5)
        self.assertIsNone(schedule.occupied_movement)
        schedule.note_levels(levels - 0.25, occupations)
        self.assertAlmostEqual(schedule.occupied_level, -0.75, delta=1e-12)
        self.assertAlmostEqual(schedule.occupied_movement, 0.25, delta=1e-12)

    def test_no_degree_where_the_rule_does_not_apply(self):
        self.assertIsNone(automatic_filter_degree(1.64, 400.0, None))
        self.assertIsNone(automatic_filter_degree(1.64, 400.0, float("nan")))
        # a sector whose saved Ritz values all lie at or below the Fermi level
        self.assertIsNone(automatic_filter_degree(1.64, 400.0, 1.64))
        self.assertIsNone(automatic_filter_degree(1.64, 400.0, 300.0))
        self.assertIsNone(automatic_filter_degree(400.0, 1.64, 1.21))

    def test_the_target_switch(self):
        from parsec_python.Eigensolvers.filter_plan import TARGET_SWITCH, target_damping

        lower, upper, level = INTERVALS["fine"]
        with self._environment():
            self.assertEqual(target_damping(), TARGET_DAMPING)
            strong = automatic_filter_degree(lower, upper, level)
        with mock.patch.dict(os.environ, {TARGET_SWITCH: "1.6"}):
            self.assertEqual(target_damping(), 1.6)
            self.assertLess(automatic_filter_degree(lower, upper, level), strong)
        for bad in ("1.0", "0.5", "x", "-2"):
            with mock.patch.dict(os.environ, {TARGET_SWITCH: bad}):
                with self.assertRaises(ValueError):
                    target_damping()
                # and the run stops at the switch, before the SCF
                with self.assertRaises(ValueError):
                    filter_degree_auto_setting()

    def test_a_target_at_or_below_one_is_the_minimum(self):
        self.assertEqual(automatic_filter_degree(1.64, 400.0, 1.21, target=1.0), AUTO_MINIMUM)

    def test_the_pass_keeps_its_degree_without_the_rule(self):
        lower, upper, level = INTERVALS["fine"]
        plain = SubspaceSettings(polynomial_degree=15, occupied_level=level)
        self.assertEqual(subspace_filter_degree(plain, 15, lower, upper), 15)
        # the spectral-width floor of PARSEC still acts, as before
        self.assertEqual(subspace_filter_degree(plain, 10, 0.0, 1500.0), 15)
        # and a pass with the rule but no level keeps it too
        self.assertEqual(
            subspace_filter_degree(SubspaceSettings(automatic_degree=True), 15, lower, upper), 15
        )
        # and the per-column plan of occupied_level is not the rule's business: a pass that carries only that
        # level keeps its degree (the plan is opt-in, PARSEC_FILTER_DEGREE_PLAN=rate)
        self.assertEqual(
            subspace_filter_degree(
                SubspaceSettings(occupied_level=level, automatic_degree=True), 15, lower, upper
            ),
            15,
        )

    def test_the_rule_replaces_the_degree_and_the_loop_still_lowers_it(self):
        lower, upper, level = INTERVALS["fine"]
        automatic = automatic_filter_degree(lower, upper, level)
        settings = SubspaceSettings(polynomial_degree=15, frontier_level=level, automatic_degree=True)
        self.assertEqual(subspace_filter_degree(settings, 15, lower, upper), automatic)
        for reduction in (1, 3, 100):
            lowered = replace(settings, degree_reduction=reduction)
            self.assertEqual(
                subspace_filter_degree(lowered, 15, lower, upper),
                max(settings.degree_minimum, automatic - reduction),
            )
        # the floor of the table wins over a lowered automatic degree, as it wins over a lowered written one
        wide = replace(settings, degree_reduction=100, occupied_level=0.0)
        self.assertEqual(subspace_filter_degree(wide, 15, 0.0, 1500.0), 15)

    def test_every_route_takes_the_same_degree(self):
        from parsec_python.acceleration.Eigensolvers.subspace import DeviceSubspaceState, filter_degree

        lower, upper, level = INTERVALS["fine"]
        settings = SubspaceSettings(polynomial_degree=15, frontier_level=level, automatic_degree=True)
        state = DeviceSubspaceState(
            operator_dimension=8, working_states=2, eigenvalues=np.array([0.5, level]),
            vectors=np.zeros((8, 2)), filter_lower_bound=lower, first_filter=False, filters_completed=1,
        )
        self.assertEqual(
            filter_degree(settings, state, lower, upper), subspace_filter_degree(settings, 15, lower, upper)
        )

    def test_the_experimental_cap_of_the_device_route_still_caps(self):
        from parsec_python.acceleration.Eigensolvers.subspace import DeviceSubspaceState, filter_degree

        lower, upper, level = INTERVALS["fine"]
        settings = SubspaceSettings(
            polynomial_degree=15, frontier_level=level, automatic_degree=True, occupied_movement=0.0
        )
        state = DeviceSubspaceState(
            operator_dimension=8, working_states=2, eigenvalues=np.array([0.5, level]),
            vectors=np.zeros((8, 2)), filter_lower_bound=lower, first_filter=False, filters_completed=6,
        )
        uncapped = filter_degree(settings, state, lower, upper)
        self.assertGreater(uncapped, AUTO_MINIMUM)
        with mock.patch.dict(os.environ, {"PARSEC_CUPY_FILTER_DEGREE_CAP": str(uncapped - 2)}):
            self.assertEqual(filter_degree(settings, state, lower, upper), uncapped - 2)
            # before the fifth pass the cap does not act, as before
            early = replace(state, filters_completed=2)
            self.assertEqual(filter_degree(settings, early, lower, upper), uncapped)

    def test_the_note_names_the_degree_and_its_numbers(self):
        lower, upper, level = INTERVALS["fine"]
        schedule = LaterFilterDegree.for_loop(15, 10)
        self.assertEqual(schedule.take_note(), ())
        settings = SubspaceSettings(polynomial_degree=15, frontier_level=level, automatic_degree=True)
        degree = subspace_filter_degree(settings, 15, lower, upper)
        (line,) = schedule.take_note()
        self.assertIn(f"degree is {degree}", line)
        self.assertIn(f"{lower:.3f}", line)
        self.assertIn(f"{level:.3f}", line)
        self.assertIn("automatic", line)
        # once, until the degree moves by AUTOMATIC_NOTE_STEP
        subspace_filter_degree(settings, 15, lower, upper)
        self.assertEqual(schedule.take_note(), ())
        far = replace(settings, degree_reduction=AUTOMATIC_NOTE_STEP)
        subspace_filter_degree(far, 15, lower, upper)
        self.assertIn("changed", schedule.take_note()[0])

    def test_the_note_says_when_the_clamp_and_not_the_target_sets_the_degree(self):
        from parsec_python.Eigensolvers.filter_plan import AUTO_MINIMUM, degree_estimate

        lower, upper, level = INTERVALS["molecule"]
        schedule = LaterFilterDegree.for_loop(15, 10)
        settings = SubspaceSettings(
            polynomial_degree=15, frontier_level=level, automatic_degree=True, occupied_movement=0.0
        )
        degree = subspace_filter_degree(settings, 15, lower, upper)
        self.assertEqual(degree, AUTO_MINIMUM)
        estimate = degree_estimate(damping_rate(lower, upper, level))
        self.assertLess(estimate, AUTO_MINIMUM)
        (line,) = schedule.take_note()
        self.assertIn(f"needs only {estimate}", line)
        self.assertIn(f"stays at PARSEC's {AUTO_MINIMUM}", line)

    def test_a_pass_of_an_earlier_loop_brings_no_note(self):
        lower, upper, level = INTERVALS["fine"]
        settings = SubspaceSettings(polynomial_degree=15, frontier_level=level, automatic_degree=True)
        subspace_filter_degree(settings, 15, lower, upper)
        self.assertEqual(LaterFilterDegree.for_loop(15, 10).take_note(), ())

    def test_a_written_degree_brings_no_note(self):
        lower, upper, level = INTERVALS["fine"]
        schedule = LaterFilterDegree.for_loop(15, 10)
        subspace_filter_degree(SubspaceSettings(polynomial_degree=25, occupied_level=level), 25, lower, upper)
        self.assertEqual(schedule.take_note(), ())
        record = last_automatic_degree()
        self.assertEqual(record["degree"], 25)
        self.assertIsNone(record["automatic"])


class AutomaticDegreeInputTests(unittest.TestCase):
    """The input side: ``Chebyshev_Degree: auto``, a written number, and the switch."""

    def _environment(self, **values):
        names = (AUTO_SWITCH, "PARSEC_FORTRAN_NUMERICS")
        environment = {name: value for name, value in os.environ.items() if name not in names}
        environment.update(values)
        return mock.patch.dict(os.environ, environment, clear=True)

    def _input(self, folder: Path, *, degree: str | None, solver: str = "chebff") -> Path:
        text = (_DATA / "H2_parsec.in").read_text().splitlines()
        kept = [
            line for line in text
            if line.split(":", 1)[0].strip().lower() not in ("chebyshev_degree", "eigensolver")
        ]
        kept.insert(0, f"Eigensolver: {solver}")
        if degree is not None:
            kept.insert(0, f"Chebyshev_Degree: {degree}")
        path = folder / "parsec.in"
        path.write_text(os.linesep.join(kept) + os.linesep)
        shutil.copy(_DATA / "H_POTRE.DAT", folder / "H_POTRE.DAT")
        return path

    def test_the_label_wins_and_the_switch_decides_an_input_without_it(self):
        from parsec_python.Input.parsec_input import parse_parsec_input

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for degree, value, expected, number in (
                ("17", "auto", False, 17),      # a written number keeps its value under every setting
                ("17", "off", False, 17),
                ("auto", "off", True, 15),      # the label asks for the rule under every setting
                ("auto", "auto", True, 15),
                (None, "auto", True, 15),       # no label: the switch decides
                (None, "off", False, 15),
            ):
                path = self._input(folder, degree=degree)
                with self._environment(**{AUTO_SWITCH: value}):
                    eigensolver = parse_parsec_input(path).problem.eigensolver
                self.assertEqual(eigensolver.automatic_filter_degree, expected, (degree, value))
                self.assertEqual(eigensolver.filter_degree, number, (degree, value))

    def test_a_solver_without_the_later_filter_refuses_the_label(self):
        from parsec_python.Input.parsec_input import ParsecInputError, parse_parsec_input

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            path = self._input(folder, degree="auto", solver="arpack")
            with self._environment(**{AUTO_SWITCH: "auto"}):
                with self.assertRaises(ParsecInputError):
                    parse_parsec_input(path)
                # and an input without the label simply keeps a fixed degree there
                eigensolver = parse_parsec_input(self._input(folder, degree=None, solver="arpack")).problem.eigensolver
                self.assertFalse(eigensolver.automatic_filter_degree)

    def test_the_complete_input_reads_back_as_the_same_problem(self):
        from parsec_python.Input.complete_input import complete_input_text
        from parsec_python.Input.parsec_input import parse_parsec_input

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            path = self._input(folder, degree="auto")
            with self._environment(**{AUTO_SWITCH: "off"}):
                translation = parse_parsec_input(path)
                text = complete_input_text(translation, {}, {})
                self.assertIn("Chebyshev_Degree  auto", text)
                again = folder / "complete.in"
                again.write_text(text)
                shutil.copy(_DATA / "H_POTRE.DAT", folder / "H_POTRE.DAT")
                self.assertTrue(parse_parsec_input(again).problem.eigensolver.automatic_filter_degree)
            # a written number is written as the number
            with self._environment(**{AUTO_SWITCH: "auto"}):
                written = complete_input_text(parse_parsec_input(self._input(folder, degree="17")), {}, {})
                self.assertIn("Chebyshev_Degree  17", written)

    def test_the_header_names_the_rule(self):
        from parsec_python.Output.parsec_output import automatic_filter_degree_line

        line = automatic_filter_degree_line()
        self.assertIn("Chebyshev_Degree: auto", line)
        self.assertIn(f"{TARGET_DAMPING:.3g}", line)
        self.assertIn(AUTO_SWITCH, line)

    def test_the_command_line_refuses_an_unknown_value_before_the_scf(self):
        from parsec_python import cli

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            shutil.copy(_DATA / "H_POTRE.DAT", folder / "H_POTRE.DAT")
            path = folder / "parsec.in"
            path.write_text((_DATA / "H_cli_smoke.in").read_text())
            error = io.StringIO()
            with self._environment(**{AUTO_SWITCH: "sometimes"}), contextlib.redirect_stderr(error):
                status = cli.main([str(path)])
            self.assertEqual(status, 2)
            self.assertIn(f"Input error: {AUTO_SWITCH} must be auto or off", error.getvalue())
            self.assertFalse((folder / "parsec.out").exists())


if __name__ == "__main__":
    unittest.main()
