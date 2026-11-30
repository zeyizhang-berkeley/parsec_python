"""``Kpoint_Method: generalized``: a generalized regular k-point grid chosen by its minimum periodic distance.

The input gives the distance instead of the counts of a Monkhorst-Pack grid::

    Kpoint_Method: generalized
    Kpoint_Min_Distance: 40 bohr          # (or ang) the shortest vector of the Born-von Karman superlattice
    Kpoint_Include_Gamma: auto            # auto (default) | true (Gamma-centred grids only) | false (shifted only)

and the run takes the grid with the fewest irreducible points among those whose superlattice keeps the point group
of the run and reaches that distance (:func:`parsec_python.Grid.generalized_kgrid.search_generalized_grid`), or, on
the routes that run the whole grid (molecular dynamics and manual movements, spinors, slabs and wires,
``Create_DOS``, ``Output_GW``, forces under ``PARSEC_GENERALIZED_FORCE_WEDGE=off``), the grid of the fewest points
(of the fewest time-reversal pairs where the forces of the default routines run those).  The grid follows the symmetry of the structure; the note in parsec.out gives the blocks that
take it again whatever the structure::

    Kpoint_Method: generalized
    begin Kpoint_Superlattice             # the superlattice vectors in lattice coordinates, one per row
      3 3 3
      0 6 0
      0 0 6
    end Kpoint_Superlattice
    begin Kpoint_Superlattice_Shift       # 0 or 0.5 of each generating vector of the k lattice (the dual rows)
      0.5 0 0
    end Kpoint_Superlattice_Shift

reduced by the operations of the run that keep it (:func:`grid_preserving_group`).  The grid is handed to the
k-point drivers as a list of points with weights, the machinery of a ``Kpoint_List``:

* a single point of scalar or collinear-spin orbitals of a bulk cell runs the irreducible points of the grid under
  the operations the run averages its density over, with time reversal, and the density averaged over them: on
  the default routines the operations of the crystal that map their grid and its finite-difference operators onto
  themselves (as the wedge of a Monkhorst-Pack mesh there, ``PARSEC_SCALAR_KPOINT_WEDGE``), on the Fortran-derived
  routines the space group they find (their grid takes its translations; where they refuse its average, a
  fractional translation that no grid spacing takes, and the input did not write ``Symmetrize_Charge_Density``,
  the grid runs as its time-reversal pairs); ``Ignore_Symmetry`` or ``Symmetrize_Charge_Density: .false.`` keep
  time reversal alone, which needs no average; LDA+U averages its occupation matrices over the same group
  (:func:`parsec_python.SCF.kpoint_hubbard.reduced_kpoint_set`);
* the forces of a single point and the ``bfgs`` and ``simple`` relaxations of such orbitals keep the grid the whole
  grid of their route takes (the fewest points, or time-reversal pairs on the default routines) and run its
  irreducible points under the group of the structure (``PARSEC_GENERALIZED_FORCE_WEDGE=auto``,
  :func:`generalized_force_wedge_setting`): the same points as ``off``, fewer solved; the nonlocal forces of the
  points are completed over the group and the forces averaged over it, so a relaxation keeps the group; the group
  keeps the grid's finite-difference operators (on the default routines as for a single point; on the
  Fortran-derived routines the subgroup of their space group that keeps those of their general grid of an oblique
  cell); ``Move_Flag`` keeps fixed and movable atoms apart on the default routines, and on the Fortran-derived
  routines a group that exchanges them, or a density average they refuse, keeps the whole grid;
* molecular dynamics and ``manual`` movements, spin-orbit coupling and non-collinear magnetism, slabs and wires,
  ``Create_DOS`` and ``Output_GW`` (and the forces under ``PARSEC_GENERALIZED_FORCE_WEDGE=off``) run every point of
  the grid with equal weights, as a written-out mesh (forces and moving atoms of scalar or collinear-spin orbitals of
  a bulk cell on the default routines as its time-reversal pairs);
* a hybrid functional is refused: its exchange needs a Monkhorst-Pack mesh.

The points are the shortest images of the grid's points (the first Brillouin zone); on an oblique cell of the
default routines a point of the zone boundary runs as all its shortest images with equal shares of its weight, as
the points of a mesh there.  The default k-point sampling of every other input does not change.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..Grid.generalized_kgrid import (
    INCLUDE_GAMMA_VALUES,
    GeneralizedGrid,
    hermite_normal_form,
    make_grid,
    reduce_grid,
    search_generalized_grid,
)

KEYWORDS = ("kpoint_min_distance", "kpoint_include_gamma")
BLOCKS = ("kpoint_superlattice", "kpoint_superlattice_shift")
METHOD = "generalized"

_TRUE = {"true", ".true.", "t", ".t.", "yes", "on", "1"}
_FALSE = {"false", ".false.", "f", ".f.", "no", "off", "0"}


@dataclass(frozen=True)
class GeneralizedRequest:
    """The request of the input: the minimum periodic distance (bohr) and which grids may be taken, or a grid given
    by its superlattice (``Kpoint_Superlattice``, rows: the superlattice vectors in lattice coordinates) and its shift
    (``Kpoint_Superlattice_Shift``, 0 or 1/2 of each generating vector of the k lattice: the dual basis of those
    rows)."""

    distance: float | None
    include_gamma: str = "auto"
    superlattice: tuple | None = None
    shift: tuple = (0.0, 0.0, 0.0)


def pinned_grid_parts(rows, shift, periodicity: int) -> tuple[np.ndarray, tuple[int, int, int]]:
    """The Hermite normal form ``H`` (columns) and the shift ``t`` (``k0 = H^-T t / 2``) of a written superlattice and
    shift.  Raises ``ValueError`` where they do not describe a grid of the periodic directions."""

    matrix = np.asarray(rows, dtype=np.float64).reshape(3, 3)
    whole = np.rint(matrix).astype(np.int64)
    if np.max(np.abs(matrix - whole)) > 1.0e-9:
        raise ValueError("Kpoint_Superlattice: three rows of three integers (lattice coordinates)")
    if abs(round(float(np.linalg.det(whole)))) < 1:
        raise ValueError("Kpoint_Superlattice: the rows are linearly dependent")
    if periodicity < 3 and (
        np.any(whole[:periodicity, periodicity:]) or np.any(whole[periodicity:, :periodicity])
        or not np.array_equal(np.abs(whole[periodicity:, periodicity:]), np.eye(3 - periodicity, dtype=np.int64))
    ):
        raise ValueError(
            "Kpoint_Superlattice: a wire or slab repeats its periodic directions only (the rows of the confined "
            "directions are those of the identity)"
        )
    halves = 2.0 * np.asarray(shift, dtype=np.float64).reshape(3)
    if np.max(np.abs(halves - np.rint(halves))) > 1.0e-9 or (periodicity < 3 and np.any(np.rint(halves)[periodicity:])):
        raise ValueError(
            "Kpoint_Superlattice_Shift: 0 or 0.5 of each generating vector (of the periodic directions)"
        )
    h = hermite_normal_form(whole.T)
    # k0 = N^-1 s (reciprocal-lattice coordinates, N the written rows) = H^-T t / 2: t = H^T N^-1 (2 s)
    t = h.T @ np.linalg.inv(whole.astype(np.float64)) @ np.rint(halves)
    t_whole = np.rint(t).astype(np.int64)
    if np.max(np.abs(t - t_whole)) > 1.0e-6:
        raise ValueError("Kpoint_Superlattice_Shift: not half a vector of the k lattice")
    return h, tuple(int(v) % 2 for v in t_whole)


def include_gamma_value(text: str | None) -> str:
    """``auto``, ``true`` or ``false`` from the written value of ``Kpoint_Include_Gamma`` (``None``: ``auto``)."""

    if text is None:
        return "auto"
    value = str(text).strip().lower()
    if value in _TRUE:
        return "true"
    if value in _FALSE:
        return "false"
    if value == "auto":
        return "auto"
    raise ValueError(
        f"Kpoint_Include_Gamma must be auto, true (Gamma-centred grids only) or false (shifted grids only), got "
        f"{text!r}"
    )


@dataclass(frozen=True)
class GeneralizedSampling:
    """The points a run takes from a generalized grid: Cartesian ``k_points`` (1/bohr) and ``weights``, the grid,
    whether they are its irreducible wedge (``wedge``) and the points with several shortest images
    (``tied``, of ``len(k_points)``)."""

    k_points: np.ndarray
    weights: np.ndarray
    grid: GeneralizedGrid
    wedge: bool
    tied: int = 0


def _reciprocal(lattice_vectors) -> np.ndarray:
    return 2.0 * np.pi * np.linalg.inv(np.asarray(lattice_vectors, dtype=np.float64)).T


def _rotations_key(rotations) -> tuple:
    matrices = np.rint(np.asarray(rotations, dtype=np.float64).reshape(-1, 3, 3)).astype(np.int64)
    return tuple(tuple(int(v) for v in m.reshape(-1)) for m in matrices)


@lru_cache(maxsize=16)
def _cached_search(lattice: tuple, rotations: tuple, distance: float, periodic: int, time_reversal: bool,
                   include_gamma: str, physical: tuple | None = None, objective: str = "irreducible",
                   shared_ties: bool = False) -> GeneralizedGrid:
    grid = search_generalized_grid(
        np.asarray(lattice, dtype=np.float64),
        np.asarray(rotations, dtype=np.int64).reshape(-1, 3, 3),
        distance,
        periodic=periodic,
        time_reversal=time_reversal,
        include_gamma=include_gamma,
        physical_rotations=None if physical is None else np.asarray(physical, dtype=np.int64).reshape(-1, 3, 3),
        objective=objective,
        shared_ties=shared_ties,
    )
    for array in (grid.fractional, grid.representatives, grid.counts, grid.orbit, grid.superlattice):
        array.flags.writeable = False
    return grid


def _mpi_world():
    """The world communicator of an MPI run (``PARSEC_MPI``, ``--mpi``) of more than one rank, else ``None``."""

    if os.environ.get("PARSEC_MPI", "").strip().lower() not in ("1", "true", "on", "yes"):
        return None
    try:
        from mpi4py import MPI
    except ImportError:
        return None
    world = MPI.COMM_WORLD
    return world if world.Get_size() > 1 else None


def choose_grid(request: GeneralizedRequest, lattice_vectors, rotations, *, periodic: int,
                time_reversal: bool, physical_rotations=None, objective: str = "irreducible",
                shared_ties: bool = False) -> GeneralizedGrid:
    """The grid of ``request`` for the point group of ``rotations`` (integer ``M``, lattice coordinates; the identity
    alone where ``None``), once per input (cached).  ``physical_rotations``: the point group of the crystal, whose
    orbits decide the effective distance of the ties (``None``: that of ``rotations``); ``objective``: what the
    search minimizes (:data:`parsec_python.Grid.generalized_kgrid.OBJECTIVES`; ``shared_ties``: its points as the
    run solves them, a point of the zone boundary as each of its shortest images).  A written superlattice
    (``request.superlattice``) is taken as it is, reduced by the operations that map it onto themselves.  Under MPI
    rank 0 searches and the others receive its grid."""

    lattice = tuple(tuple(float(v) for v in row) for row in np.asarray(lattice_vectors, dtype=np.float64))
    if rotations is None:
        rotations = np.eye(3, dtype=np.int64)[None]
    if request.superlattice is not None:
        h, t = pinned_grid_parts(request.superlattice, request.shift, periodic)
        return make_grid(
            np.asarray(lattice), h, t, rotations, periodic=periodic, time_reversal=time_reversal,
            physical_rotations=physical_rotations,
        )
    arguments = (
        lattice, _rotations_key(rotations), float(request.distance), int(periodic), bool(time_reversal),
        request.include_gamma, None if physical_rotations is None else _rotations_key(physical_rotations), objective,
        bool(shared_ties) and objective != "irreducible",
    )
    world = _mpi_world()
    if world is None:
        return _cached_search(*arguments)
    payload = None
    if world.Get_rank() == 0:
        try:
            payload = ("grid", _cached_search(*arguments))
        except ValueError as error:
            payload = ("error", str(error))
    kind, value = world.bcast(payload, root=0)
    if kind == "error":
        raise ValueError(value)
    return value


def _shortest(fractions, lattice_vectors, *, negation_closed: bool) -> np.ndarray:
    from ..Grid.kpoints import fold_to_shortest, negation_closed_shortest

    reciprocal = _reciprocal(lattice_vectors)
    if negation_closed:
        return np.atleast_2d(negation_closed_shortest(fractions, reciprocal))
    return np.atleast_2d(fold_to_shortest(fractions, reciprocal))


def _tied_count(fractions, lattice_vectors) -> int:
    from ..Grid.kpoints import oblique_reciprocal_lattice, shortest_images

    reciprocal = _reciprocal(lattice_vectors)
    if not oblique_reciprocal_lattice(reciprocal):
        return 0
    return int(sum(group.shape[0] > 1 for group in shortest_images(fractions, reciprocal)))


def full_sampling(grid: GeneralizedGrid, lattice_vectors) -> GeneralizedSampling:
    """Every point of the grid with the weight ``1/n``, at its shortest image, the set closed under ``k -> -k``."""

    fractions = _shortest(grid.fractional, lattice_vectors, negation_closed=True)
    k_points = fractions @ _reciprocal(lattice_vectors)
    weights = np.full(grid.points, 1.0 / grid.points)
    return GeneralizedSampling(
        k_points=np.ascontiguousarray(k_points), weights=weights, grid=grid, wedge=False,
        tied=_tied_count(fractions, lattice_vectors),
    )


def wedge_sampling(grid: GeneralizedGrid, lattice_vectors, k_rotations, *, time_reversal: bool = True
                   ) -> GeneralizedSampling:
    """The irreducible points of the grid under the k-space matrices ``k_rotations`` (``G = M^T``, the
    ``reciprocal_rotations`` of a space group; the identity alone where ``None``) and time reversal, with the
    weights of their orbits."""

    if k_rotations is None:
        k_rotations = np.eye(3, dtype=np.int64)[None]
    reduced = reduce_grid(grid.superlattice, grid.shift, np.asarray(k_rotations), time_reversal=time_reversal)
    if reduced is None:
        raise ValueError("an operation of the run's group maps a point of the generalized grid off the grid")
    fractional, representatives, counts, _orbit = reduced
    fractions = _shortest(fractional[representatives], lattice_vectors, negation_closed=False)
    k_points = fractions @ _reciprocal(lattice_vectors)
    weights = counts.astype(np.float64) / float(grid.points)
    weights = weights / float(np.sum(weights))
    return GeneralizedSampling(
        k_points=np.ascontiguousarray(k_points), weights=weights, grid=grid, wedge=True,
        tied=_tied_count(fractions, lattice_vectors),
    )


def grid_preserving_group(group, grid: GeneralizedGrid):
    """The operations of ``group`` (a ``SpaceGroup``) that map the grid onto itself: its superlattice ``H Z^3``
    (``H^-1 M H`` integer) and its shift (``G k0 - k0`` in the k lattice, ``G = M^T``), as a ``SpaceGroup``; ``group``
    itself where every operation does."""

    from ..Grid.generalized_kgrid import preserves_grid
    from ..Grid.space_group import SYMMETRY_TOLERANCE, SpaceGroup

    kept = [
        index
        for index, matrix in enumerate(group.rotation_matrices)
        if preserves_grid(matrix, grid.superlattice, grid.shift)
    ]
    if len(kept) == group.order:
        return group
    last = group.translations[kept[-1]]
    return SpaceGroup(
        rotations=tuple(group.rotations[index] for index in kept),
        translations=tuple(group.translations[index] for index in kept),
        cartesian_rotations=tuple(group.cartesian_rotations[index] for index in kept),
        labels=tuple(group.labels[index] for index in kept),
        crystal_system=group.crystal_system,
        full_holohedry=False,
        lattice_operations=group.lattice_operations,
        candidate_numbers=tuple(group.candidate_numbers[index] for index in kept),
        symmorphic=not (abs(last[0]) + abs(last[1]) + abs(last[2]) > SYMMETRY_TOLERANCE),
        ignored=group.ignored,
    )


def default_routines_group(atoms, periodic_cell, grid, *, stencil_exact: bool):
    """The operations of the default routines' wedge of a bulk cell: those of the crystal that map their grid (that
    of ``Grid_Spacing``) onto itself (:func:`parsec_python.Grid.space_group.find_grid_space_group`), and with
    ``stencil_exact`` (``PARSEC_SCALAR_KPOINT_WEDGE=auto``) only those that also map its finite-difference operators
    onto themselves (:func:`parsec_python.Grid.kpoints.stencil_preserving_operations`), as the wedge of a
    Monkhorst-Pack mesh takes them.  ``None`` where the identity is left."""

    from ..Grid.kpoints import stencil_preserving_operations
    from ..Grid.pbc import default_periodic_grid_counts
    from ..Grid.space_group import find_grid_space_group

    lattice_vectors = np.asarray(periodic_cell.lattice_vectors, dtype=np.float64)
    counts = default_periodic_grid_counts(periodic_cell, grid)
    group = find_grid_space_group(lattice_vectors, atoms, counts, grid.shift)
    if stencil_exact:
        group = stencil_preserving_operations(group, lattice_vectors, counts)
    return group if group.order > 1 else None


@dataclass(frozen=True)
class Resolved:
    """What the parser takes from a request: the points, the density average and the group of the wedge."""

    sampling: GeneralizedSampling
    symmetrize_density: bool
    space_group: object | None
    note: str


_FORCE_WEDGE_SWITCH = "PARSEC_GENERALIZED_FORCE_WEDGE"


def generalized_force_wedge_setting() -> str:
    """``PARSEC_GENERALIZED_FORCE_WEDGE``: ``auto`` (the default) gives the forces and relaxations (``bfgs``,
    ``simple`` and the forces of a single point) of scalar or collinear-spin orbitals of a bulk cell the irreducible
    points of the grid they took before (:func:`resolve` with ``forces``: the grid of the fewest points or
    time-reversal pairs, not the single point's grid of the fewest irreducible points, so that ``auto`` and ``off``
    compute the same points): the group is that of the structure that keeps the grid's finite-difference operators
    (keeping the atoms that ``Move_Flag`` fixes apart from the movable ones on the default routines; on the
    Fortran-derived routines a group whose operations exchange them keeps the whole grid), the
    density is averaged over it, the nonlocal forces of the points are completed over it and the forces averaged
    over it (:func:`parsec_python.Forces.periodic.reduced_kpoint_operations`, as for the wedge of a
    ``Monkhorst_Pack_Shift`` mesh, ``PARSEC_KPOINT_FORCE_WEDGE``), so that a relaxation keeps the group.  ``off``: every
    point of the grid, as before (their time-reversal pairs on the default routines)."""

    value = os.environ.get(_FORCE_WEDGE_SWITCH, "auto").strip().lower() or "auto"
    if value not in ("auto", "off"):
        raise ValueError(f"{_FORCE_WEDGE_SWITCH} must be auto or off, not {value!r}")
    return value


def _flagged_atoms(atoms, movable):
    """``atoms`` with those ``movable`` fixes as a species of their own (the operations of their group keep fixed and
    movable atoms apart), ``atoms`` itself where every atom moves or no flags are given."""

    from dataclasses import replace

    if movable is None or len(movable) != len(atoms) or all(bool(flag) for flag in movable):
        return atoms
    return [atom if bool(flag) else replace(atom, symbol=f"{atom.symbol}#fixed") for atom, flag in zip(atoms, movable)]


def _respects_flags(group, lattice_vectors, atoms, movable) -> bool:
    """Whether every operation of ``group`` maps movable atoms onto movable ones (no flags: yes)."""

    if group is None or movable is None or len(movable) != len(atoms) or all(bool(flag) for flag in movable):
        return True
    from ..Grid.space_group import space_group_atom_images

    mask = np.asarray(movable, dtype=bool)
    try:
        images = space_group_atom_images(group, lattice_vectors, atoms)
    except ValueError:
        return False
    return all(np.array_equal(mask[row], mask) for row in images)


def resolve(
    request: GeneralizedRequest,
    *,
    atoms,
    periodic_cell,
    grid,
    periodicity: int,
    fortran: bool,
    ignore_symmetry: bool,
    symmetrize_density: bool,
    symmetrize_given: bool,
    wedge_allowed: bool,
    time_reversal: bool,
    stencil_exact: bool,
    shared_ties: bool = False,
    whole_grid_pairs: bool = False,
    forces: bool = False,
    movable=None,
) -> Resolved:
    """The grid of ``request`` and the points the run takes from it (see the module docstring).

    ``wedge_allowed``: a single point of scalar or collinear-spin orbitals of a bulk cell (no forces, moving atoms,
    spinors, hybrid, ``Create_DOS`` or ``Output_GW``), or with ``forces`` the forces and relaxations of such orbitals
    (``PARSEC_GENERALIZED_FORCE_WEDGE=auto``; ``movable``: the flags of a relaxation, ``None`` for the forces of a
    single point).  ``fortran``: the Fortran-derived routines, whose group is
    the space group of the atoms (the caller reduces the grid again by the group their symmetry search returns,
    :func:`wedge_sampling`); otherwise the default routines' group (:func:`default_routines_group`).
    ``shared_ties``: a point of the zone boundary runs as all its shortest images (the note says so).  A route that
    runs the whole grid takes the grid of the fewest points (``whole_grid_pairs``: of the fewest time-reversal pairs,
    which the forces of the default routines run), a wedge that of the fewest irreducible points.  Raises
    ``ValueError`` with the reason where no grid is found.
    """

    from ..Grid.space_group import find_space_group

    lattice_vectors = np.asarray(periodic_cell.lattice_vectors, dtype=np.float64)
    group = None
    physical = None
    flagged = bool(forces and wedge_allowed)
    searched = atoms
    if not ignore_symmetry:
        crystal = find_space_group(lattice_vectors, atoms)
        physical = crystal.rotation_matrices
        if periodicity < 3 or fortran:
            group = crystal if crystal.order > 1 else None
        else:
            group = default_routines_group(atoms, periodic_cell, grid, stencil_exact=stencil_exact)
    # The grid is chosen for the group of the atoms as before; the forces of a relaxation reduce it by the subgroup
    # that keeps the atoms Move_Flag fixes apart from the movable ones (a species of their own on the default
    # routines; the Fortran-derived routines keep the whole grid where their group exchanges them).
    choice = group
    if flagged and not fortran and group is not None:
        searched = _flagged_atoms(atoms, movable)
        if searched is not atoms:
            group = default_routines_group(searched, periodic_cell, grid, stencil_exact=stencil_exact)
    if flagged and fortran and not _respects_flags(group, lattice_vectors, atoms, movable):
        # an operation of the Fortran routines' group exchanges fixed and movable atoms: the whole grid, as before
        wedge_allowed = False
    rotations = None if choice is None else choice.rotation_matrices
    wedge = bool(wedge_allowed and periodicity == 3)
    # (forces take the grid of the whole-grid route, the fewest points or time-reversal pairs, as before, and its
    # wedge: the same points and results, fewer solved)
    chosen = choose_grid(
        request, lattice_vectors, rotations, periodic=periodicity, time_reversal=time_reversal,
        physical_rotations=physical,
        objective="irreducible" if wedge and not forces else ("pairs" if whole_grid_pairs else "points"),
        shared_ties=shared_ties,
    )
    if group is not None:
        # a written superlattice may not keep every operation: the wedge takes those that keep it
        group = grid_preserving_group(group, chosen)
        if group.order <= 1:
            group = None
    averaged = bool(group is not None and not (symmetrize_given and not symmetrize_density))
    if wedge:
        if averaged:
            sampling = wedge_sampling(chosen, lattice_vectors, group.reciprocal_rotations)
            how = (
                f"the run takes its {sampling.grid.irreducible} irreducible points and averages the density over the "
                f"{group.order} operations"
            )
            if forces:
                how += (
                    ", over which the forces of the points are completed and averaged (PARSEC_GENERALIZED_FORCE_WEDGE"
                    + ("; Move_Flag: the operations that keep fixed and movable atoms apart" if searched is not atoms
                       else "")
                    + ")"
                )
            return Resolved(sampling, True, group, note(sampling, lattice_vectors, how=how, shared=shared_ties))
        sampling = wedge_sampling(chosen, lattice_vectors, None)
        how = (
            f"the run takes its {len(sampling.k_points)} time-reversal pairs (Ignore_Symmetry, "
            "Symmetrize_Charge_Density: .false., or no operation but the identity)"
        )
        return Resolved(sampling, symmetrize_density, None, note(sampling, lattice_vectors, how=how, shared=shared_ties))
    sampling = full_sampling(chosen, lattice_vectors)
    how = "the run takes every point (forces, moving atoms, spinors, a slab or wire, Create_DOS or Output_GW)"
    return Resolved(sampling, symmetrize_density, None, note(sampling, lattice_vectors, how=how, shared=shared_ties))


def refused_average(request: GeneralizedRequest, resolved: Resolved, lattice_vectors, *, periodicity: int,
                    time_reversal: bool, reason: str) -> tuple[GeneralizedSampling, str]:
    """The time-reversal pairs a run takes where the Fortran-derived routines refuse the density average of the wedge
    of ``resolved`` (``reason``: what the grid does not take), and the note: the grid chosen again for the fewest
    pairs (the wedge's grid chose the fewest irreducible points, which the run no longer takes)."""

    group = resolved.space_group
    rotations = None if group is None else group.rotation_matrices
    grid = choose_grid(
        request, np.asarray(lattice_vectors, dtype=np.float64), rotations, periodic=periodicity,
        time_reversal=time_reversal, physical_rotations=rotations, objective="pairs",
    )
    sampling = wedge_sampling(grid, lattice_vectors, None)
    how = (
        f"the run takes its {len(sampling.k_points)} time-reversal pairs without the density average ({reason}; "
        "Symmetrize_Charge_Density: .true. stops instead), as a Monkhorst_Pack_Grid without Monkhorst_Pack_Shift "
        "does here, on the grid of the fewest pairs"
    )
    return sampling, note(sampling, lattice_vectors, how=how)


def note(sampling: GeneralizedSampling, lattice_vectors, *, how: str, shared: bool = False) -> str:
    """The parsec.out note of the grid the run takes."""

    grid = sampling.grid
    text = f"Kpoint_Method generalized: the grid of {grid.describe(lattice_vectors)}; " + how
    if sampling.tied:
        text += (
            f"; {sampling.tied} of the {len(sampling.k_points)} points lie on the boundary of the first Brillouin "
            "zone with several equally short images"
            + (", and each runs as all of them with an equal share of its weight" if shared else "")
        )
    return text + "; " + pin_text(grid)


def pin_text(grid: GeneralizedGrid) -> str:
    """The input lines that give this grid again (whatever the structure's symmetry)."""

    rows = " / ".join(" ".join(str(int(v)) for v in column) for column in np.asarray(grid.superlattice).T)
    halves = " ".join("0.5" if value else "0" for value in grid.shift)
    return (
        f"the same grid again: begin Kpoint_Superlattice / {rows} / end Kpoint_Superlattice, "
        f"begin Kpoint_Superlattice_Shift / {halves} / end Kpoint_Superlattice_Shift"
    )


__all__ = [
    "BLOCKS",
    "GeneralizedRequest",
    "GeneralizedSampling",
    "INCLUDE_GAMMA_VALUES",
    "KEYWORDS",
    "METHOD",
    "choose_grid",
    "default_routines_group",
    "grid_preserving_group",
    "full_sampling",
    "include_gamma_value",
    "note",
    "pin_text",
    "pinned_grid_parts",
    "refused_average",
    "wedge_sampling",
]
