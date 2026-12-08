"""The layout of ranks that ``scripts/run_multi_gpu_scf.sh`` starts on several nodes: one per node or one per GPU.

    python -m parsec_python.acceleration.benchmarks.launch_layout --input parsec.in --nodes N [--gpus-per-node G]
           [runner options, e.g. --pp-dir DIR]

prints ``node`` or ``gpu`` on its first line and the reason on its second.  The launch script calls it where neither
``--rank-per-gpu``, ``--rank-per-node`` nor ``PARSEC_LAUNCH_LAYOUT`` names a layout and the run has several nodes.

One rank per node drives the four GPUs of its node and owns one symmetry sector or more: it is the faster layout where
the nodes divide the sectors (nanodiamond k16 on 16 A100: 104.6 s against 165.8 s with one rank per GPU) and holds a
sector that one rank per GPU of the same node count cannot (k18 on 16 A100).  Where the sectors are fewer than the
nodes it shares them over the GPUs of several nodes through one network interface per node (nested sharing): the
molecular dynamics of a 1,095-atom cluster without symmetry took 11.45 s per step on 16 A100 against 5.98 s with one
rank per GPU, and the weighted sectors of a point group are dropped where the nodes exceed them (k18 on 32 A100: 319.4
s in groups of nodes against 202.5 s with one rank per GPU).  So:

- one node: one rank (the one layout of a node);
- a hybrid functional: one rank per node (its sectors lie on one GPU of their rank and the pair densities of its
  exchange on every GPU of every rank, whatever the layout);
- molecular dynamics, manual movements, ``Ignore_Symmetry`` and movable flags that leave no group (no sectors, one
  shared basis): one rank per GPU;
- otherwise the operations ``diag(+-1, +-1, +-1)`` that carry the atoms onto atoms of their species are counted (about
  the origin, recentred as the run recentres a cluster; modulo the cell of a periodic one): the abelian group that
  PARSEC 1.5 solves, whose sectors the run takes or the weighted sectors of a larger group, which are as many or more.
  One rank per node where the nodes do not exceed that count, else one rank per GPU.  A cell whose lattice is not
  diagonal is not counted and keeps one rank per node, the layout of before.
- one rank per GPU holds a copy of the host preparation in each of its ranks: where the estimate of that (0.24 GiB per
  million grid points and 0.105 GiB per thousand atoms a rank, measured on diamond 22^3 and nanodiamond k18, within 7 %
  of diamond 26^3) times the GPUs of a node exceeds three quarters of the memory of the node this runs on, one rank
  per node (diamond 28^3 would need about 198 GiB a node).

Every choice is a launch, not a number: both layouts give the same energies within the order of their MPI sums.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

#: Host memory of one rank of the MPI full-SCF runner: GiB per million grid points and per thousand atoms (diamond
#: 22^3: 62.1 M points, 85,184 atoms, 24.0 GiB; k18: 47.4 M points, 21,951 atoms, 13.8 GiB; diamond 26^3 measured
#: 37.2 GiB against 39.6 estimated).
HOST_GIB_PER_MILLION_POINTS = 0.2426
HOST_GIB_PER_THOUSAND_ATOMS = 0.105
#: Share of the memory of a node that one rank per GPU may take by that estimate.
HOST_SHARE = 0.75


def _node_memory_gib() -> float | None:
    try:
        with open("/proc/meminfo") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    return float(line.split()[1]) / 2**20
    except OSError:
        return None
    return None


def _grid_points(problem) -> float | None:
    """The grid points of the input, counted without building the grid (a sphere or a box of the cluster, or the
    points of the cell), or ``None``."""

    import numpy as np

    grid = problem.grid
    cell = getattr(problem, "periodic_cell", None)
    try:
        if cell is not None:
            from parsec_python.acceleration.SCF.gamma_hybrid_route import periodic_grid_points

            return float(periodic_grid_points(problem))
        spacing = float(grid.spacing)
        if getattr(grid, "domain_shape", "sphere") == "sphere":
            return float(4.0 / 3.0 * np.pi * float(grid.radius) ** 3 / spacing**3)
        return None
    except Exception:  # noqa: BLE001 - an estimate: no number, no guard
        return None


def abelian_sector_estimate(problem, tolerance: float, fixed_atoms=None) -> int | None:
    """The sectors of the group about the origin, or ``None`` (a cell whose lattice is not diagonal).

    The eight ``diag(+-1, +-1, +-1)`` about the origin (modulo the cell of a periodic one) that carry every atom onto
    an atom of its species within ``tolerance``: the commuting involutions of the group about the origin, each one
    sector, which is the group the driver keeps where the weighted sectors of a larger point group do not divide the
    ranks (``_ranks_divide_sectors``).  A nanodiamond of the ``T_d`` series keeps four, which is exactly the number of
    its weighted sectors (``parsec.out``: "the one-dimensional sectors of a subgroup of 8 (weights 1, 1, 3, 3)"), and
    a diamond cell keeps four of the ten its weighted plan solves: the count is a lower bound of what a run solves,
    so a node count within it is placed one sector per rank or better.

    Half-cell translations are not counted, although the sectors of a cell use them (its abelian group with
    translations, ``Symmetry.axis_reflection.periodic_abelian_reduction``: 32 operations of a diamond cell): the
    weighted plan the cell actually solves has fewer sectors than that group (ten), and a node count above them drops
    the plan.  A cell on more nodes than its reflections about the origin therefore takes one rank per GPU, which is
    the layout every measured 32- and 64-GPU row of such a cell was run with; ``--rank-per-node`` keeps the other.

    The atoms are tested, not the grid: an operation of the grid that the atoms do not keep is no symmetry, and an
    axis reflection about the origin that the atoms keep is an operation of the shifted grids of this code.

    ``fixed_atoms`` (one flag per atom, ``Move_Flag`` of a relaxation): those atoms count as a species of their own,
    so that an operation must carry a fixed atom onto a fixed atom, which is the subgroup such a relaxation keeps
    (``PARSEC_MOVE_FLAG_SUBGROUP=auto``, ``driver._detection_atoms``).
    """

    import numpy as np
    from scipy.spatial import cKDTree

    from parsec_python.acceleration.Symmetry.axis_reflection import symmetry_query_workers

    # the CPUs this process may run on, not every CPU of the machine (PARSEC_SYMMETRY_QUERY_WORKERS)
    workers = symmetry_query_workers()
    atoms = tuple(problem.atoms)
    cell = getattr(problem, "periodic_cell", None)
    box = None
    if cell is not None:
        lattice = np.asarray(cell.lattice_vectors, dtype=float)
        if not np.allclose(lattice, np.diag(np.diag(lattice)), atol=1.0e-10) or np.any(np.diag(lattice) <= 0.0):
            return None
        box = np.diag(lattice)
    elif getattr(problem, "recenter_geometry", False):
        from parsec_python.V_ion import center_cluster_geometry

        atoms = center_cluster_geometry(atoms)
    positions = np.asarray([atom.position for atom in atoms], dtype=float).reshape(-1, 3)
    symbols = np.asarray([atom.symbol for atom in atoms])
    if fixed_atoms is not None and len(fixed_atoms) == len(atoms):
        symbols = np.asarray([
            f"{symbol}\x00fixed" if fixed else symbol for symbol, fixed in zip(symbols, fixed_atoms)
        ])

    def folded(points):
        if box is None:
            return points
        points = np.mod(np.asarray(points, dtype=float), box)
        return np.where(points >= box - 0.5 * tolerance, 0.0, points)

    species = []
    for symbol in np.unique(symbols):
        members = folded(positions[symbols == symbol])
        # a subsample first: it rejects every candidate but the symmetries in a fraction of the full test
        sample = members if len(members) <= 256 else members[:: max(1, len(members) // 256)]
        species.append((members, sample, cKDTree(members, boxsize=box)))
    signs = np.array(np.meshgrid([1.0, -1.0], [1.0, -1.0], [1.0, -1.0], indexing="ij")).reshape(3, -1).T
    translations = np.zeros((1, 3))

    def keeps(sign, translation, quick: bool) -> bool:
        for members, sample, tree in species:
            points = sample if quick else members
            distances, partners = tree.query(folded(points * sign + translation), k=1, workers=workers)
            if np.max(distances, initial=0.0) > tolerance:
                return False
            if not quick and np.unique(partners).size != len(members):
                return False
        return True

    count = 0
    for sign in signs:
        for translation in translations:
            if keeps(sign, translation, True) and keeps(sign, translation, False):
                count += 1
    return count


def choose(arguments: argparse.Namespace) -> tuple[str, str]:
    """``(layout, reason)`` of the input on ``arguments.nodes`` nodes of ``arguments.gpus_per_node`` GPUs."""

    nodes = int(arguments.nodes)
    if nodes <= 1:
        return "node", "one node: one rank over its GPUs"
    from parsec_python.Input import parse_parsec_input

    translation = parse_parsec_input(arguments.input, pseudopotential_directory=arguments.pp_dir)
    problem = translation.problem
    if bool(getattr(problem.scf, "is_hybrid", False)):
        return "node", ("a hybrid functional: its exchange runs on every GPU of every rank in either layout, one rank "
                        "per node keeps each sector on one GPU of its rank")
    if getattr(translation, "molecular_dynamics", None) is not None:
        return "gpu", "molecular dynamics has no symmetry sectors: the ranks share one basis, one GPU each"
    relaxation = getattr(translation, "relaxation", None)
    if relaxation is not None and getattr(relaxation, "method", "") == "manual":
        return "gpu", "manual movements have no symmetry sectors: the ranks share one basis, one GPU each"
    if getattr(translation, "ignore_symmetry", False):
        return "gpu", "Ignore_Symmetry: no symmetry sectors, the ranks share one basis, one GPU each"
    from parsec_python.Relaxation.run import symmetry_decision, symmetry_fixed_atoms

    if problem.periodic_cell is None:
        use, _note = symmetry_decision(translation)
        if not use:
            return "gpu", "the movable flags leave no point group: one sector, whose basis the ranks share, one GPU each"
    from parsec_python.acceleration.Symmetry.axis_reflection import symmetry_atom_tolerance

    # The atoms Move_Flag fixes count as a species of their own, as the detection counts them
    # (PARSEC_MOVE_FLAG_SUBGROUP=auto): the sectors of such a relaxation are those of that subgroup.
    try:
        fixed = symmetry_fixed_atoms(translation)
    except Exception:  # noqa: BLE001 - an estimate: without the flags the atoms alone are counted
        fixed = None
    count = abelian_sector_estimate(problem, symmetry_atom_tolerance(), fixed_atoms=fixed)
    if count is None:
        return "node", "the sectors of a cell whose lattice is not diagonal are not counted: one rank per node"
    gpus = int(arguments.gpus_per_node)
    if count >= nodes:
        return "node", (f"{count} commuting operations keep the atoms, as many sectors or more as the {nodes} nodes: "
                        "one rank per node over its GPUs")
    points = _grid_points(problem)
    memory = _node_memory_gib()
    if points is not None and memory is not None:
        per_rank = (HOST_GIB_PER_MILLION_POINTS * points / 1.0e6
                    + HOST_GIB_PER_THOUSAND_ATOMS * len(problem.atoms) / 1.0e3)
        if gpus * per_rank > HOST_SHARE * memory:
            return "node", (f"{count} commuting operation(s) keep the atoms, fewer than the {nodes} nodes, but {gpus} "
                            f"ranks a node would hold about {gpus * per_rank:.0f} GiB of host memory of the "
                            f"{memory:.0f} GiB of this node: one rank per node")
    what = "only the identity keeps" if count == 1 else f"{count} commuting operations keep"
    return "gpu", (f"{what} the atoms, fewer sectors than the {nodes} nodes: one rank per GPU, whose groups of ranks "
                   "share the sectors (the weighted ones of a point group too) over every GPU")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--nodes", required=True, type=int)
    parser.add_argument("--gpus-per-node", type=int, default=4)
    parser.add_argument("--pp-dir", type=Path)
    arguments, _ = parser.parse_known_args(argv)
    try:
        layout, reason = choose(arguments)
    except Exception as error:  # noqa: BLE001 - the launch goes on with the layout of before
        layout, reason = "node", f"the layout could not be chosen ({type(error).__name__}: {error}): one rank per node"
    print(layout)
    print(" ".join(reason.split()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
