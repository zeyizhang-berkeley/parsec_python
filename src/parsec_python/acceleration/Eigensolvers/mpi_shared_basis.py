"""A sector basis shared by MPI ranks: molecular dynamics on several nodes.

A structure without point-group symmetry is solved as the single sector of
the identity.  On one node the GPUs share its ``N x m`` basis column by
column (:mod:`distributed_state`).  Here the ranks of a communicator share
it, one GPU each, so that the GPUs of several nodes work on one sector:

* every rank holds all grid rows of its own columns, with a full replica of
  the sector operator, and filters them without communication;
* the Rayleigh--Ritz step moves the filtered columns and ``H`` times them to
  row blocks (``Alltoallv``), forms its part of ``X.T X`` and ``X.T H X``,
  sums the parts (``Allreduce``), lets the root solve the small generalized
  problem and broadcast the coefficients, rotates its rows and moves them
  back to columns;
* the density and the nonlocal force terms of the sector are summed over
  the ranks by the commands of :class:`experimental.mpi_scf.MPISectorContext`.

:class:`MPIShardGroup` has the methods of :class:`distributed_state.SectorDeviceGroup`
that :func:`distributed_state.run_distributed_chebff` and
:func:`distributed_state.run_distributed_subspace` call, with the rank in
place of the device index, so that every rank runs those solves at the same
time on its own columns.  The columns of a rank are its shares of the lower
and of the upper half of the filter blocks (:func:`distributed_state.interleaved_ranges`),
which keeps the filter work of the ranks balanced in the first solve and in
later passes, which filter the two halves at different degrees.  The trial
basis is PARSEC's DLARNV stream in column order, each rank drawing its own
columns after skipping ahead, so that it equals the single-device basis.

The exchanges go in rounds of columns, each send and receive buffer at most
``PARSEC_MPI_SHARED_EXCHANGE_BYTES`` (default 1 GiB) on every rank, and pass
device arrays to MPI where ``MPICH_GPU_SUPPORT_ENABLED=1``
(``PARSEC_MPI_SHARED_TRANSPORT=auto``, the default, else ``cuda`` or
``host``, which stages them through the host).  On four nodes of A100 (16
ranks) they reached about 17 GB/s per rank, near what one network interface
carries, and the host-staged ones 3 GB/s.  A filter pipelined with the move to
rows (a round of columns in flight while the next one filters) was measured
and left out: the nonblocking ``Ialltoallv`` of device arrays did not move
beside the filter kernels, and the filter in rounds took twice as long
(C795H300 MD on 16 ranks: 8.1 against 6.8 s per step).

The Rayleigh--Ritz step of the full-SCF runner keeps each rank's row block in
the memory of its columns (``PARSEC_MPI_SHARED_RITZ=block``,
:meth:`MPIShardGroup._ritz_one_block`): one share of the basis per rank and
the buffers of a round.  ``rows`` holds three shares at its peak (the columns
and the two row blocks of ``X`` and ``H X``), ``rounds``
(:meth:`MPIShardGroup._ritz_in_rounds`) two: ``H X`` is formed, moved and
projected a round of columns at a time, and the rotated rows go back in the
same rounds.  Measured on 16 A100 (bulk diamond at the Gamma point, 4,096 and
5,832 atoms): the fullest GPU 35.3 -> 23.8 and 67.8 -> 40.4 GiB against
``rounds`` (137.8 and 137.3 s at 4,096 atoms on the same nodes, 306.3 and
312.0 s at 5,832), the energy to 1e-11 Ry; a cluster of 7,120 electrons
without symmetry 36.6 -> 18.8 GiB against ``rows``.

The small solve runs on the root's device where
:func:`rayleigh_ritz.dense_solve_on_device` says so, else on its host; the
condition number of its overlap is estimated on the next rank meanwhile
(:meth:`MPIShardGroup._condition_helper`), and under the block route the
eigensolve of its whitened matrix runs on the rank after that one
(:meth:`MPIShardGroup._eigh_helper`).

The ``m x m`` arrays of that stage, which no rank count divides, are what
caps a cell without symmetry (one sector of the identity) on a given number
of GPUs.  Of a Ritz step of the block route every rank holds the summed pair
(two), the root beside it the Cholesky factor and the eigenvectors, the
condition helper and the eigh helper the work array of cuSOLVER's ``syevd``
(four more, for the values alone as for the vectors): the live peak of the
step is 6 of those arrays on a helper, 4 on the root and 2 on every other
rank, so the fullest device of a run is a helper.  The coefficients are
broadcast in the memory of the pair's second matrix
(:func:`coefficient_buffer_policy`) and the dense scratch of the solve is
the lean one (:func:`rayleigh_ritz.dense_scratch_lean`), so that no rank
holds a broadcast buffer, a copy of the factor or audit products besides.
Measured on 16 A100 (bulk diamond of 8,800 atoms displaced at random, 17,606
states, one rank per GPU, before those two): the fullest devices are the two
helpers at 76,299 MiB, the root at 74,025 and the other thirteen ranks at
70,005, of which 52.6 GiB is this rank's share of the basis.
A failed stability audit raises :class:`rayleigh_ritz.GeneralizedRitzStabilityError`
on every rank; :meth:`MPIShardGroup.orthonormal_ritz` then orthonormalizes
the rows by shifted Cholesky QR (three passes) instead of gathering the
basis on one device, and the later passes of the sector keep that route.
Where the small solve is on the device (the default,
:func:`rayleigh_ritz.dense_solve_on_device`) the root factors the summed
overlaps on its device, with the Frobenius norm in the shift, and every rank
solves its rows in place; with ``PARSEC_CUPY_RITZ_DENSE_BACKEND=host`` the
root factors on the host with the 2-norm of an SVD, as before. Measured on
16 A100 (2026-11-08, bulk diamond of 1,728 atoms, 3,468 states, every pass
after the second on this route): 10.0 s per SCF step before, 2.4 s on the
device, the same energies within 3e-8 Ry after 12 steps.
"""

from __future__ import annotations

import functools
import os
from time import perf_counter
from typing import Any
from weakref import ref

import numpy as np

from parsec_python.Eigensolvers.lapack_random import (
    _MODULUS,
    _MULTIPLIER,
    _integer_to_seed,
    _seed_to_integer,
)

from ..backends.cupy import device_stage, require_cupy
from ..backends.device_checks import all_finite
from .chebyshev import FilterBlock
from .distributed_filter import block_partitions, starting_sigmas
from .distributed_state import (
    DistributedBasis,
    condition_helper_policy,
    SectorDeviceGroup,
    _NoStage,
    _as_layout,
    ColumnLayout,
    interleaved_ranges,
)
from .filter_graph import operator_filter
from .lapack_random import LapackRandom
from .sector_growth import new_column_scale
from .rayleigh_ritz import (
    GeneralizedRitzStabilityError,
    _condition_policy,
    _lower_triangle_product,
    _rotate_in_place,
    dense_solve_on_device,
    eigh_in_place,
    solve_whitened_ritz,
    solve_whitened_ritz_on_device,
)
from .tall_product import transposed_product


# The ``m x m`` arrays of cuSOLVER's symmetric eigensolver work array (``xsyevd_bufferSize`` of CuPy 14 at
# float64: 4.03 m^2 doubles at 2,048 states and above, for the eigenvectors and for the values alone).
_CUSOLVER_SYEVD_MATRICES = 4.03
# The tag of the messages between the root and the rank that estimates the condition number of its small solve.
_CONDITION_TAG = 7301
# The tag of the messages between the root and the rank that solves the whitened eigenproblem of its small solve.
_EIGH_TAG = 7302


def eigh_helper_policy() -> str:
    """``on`` (the default) or ``off`` from ``PARSEC_MPI_SHARED_EIGH_HELPER``.

    Under the block route (:func:`shared_ritz_route`) the root of a shared basis of three or more ranks
    hands the eigensolve of its small solve, the whitened ``m x m`` matrix, to another rank
    (:meth:`MPIShardGroup._eigh_helper`), which solves it in the memory of its own summed pair, and the
    rank that estimates the condition number does so on its own summed overlap instead of a copy of the
    root's.  The same routines on the same values: the Ritz values and coefficients the same bit for bit.
    ``off`` keeps both on the root and the copy of the overlap, as before.
    """

    value = os.environ.get("PARSEC_MPI_SHARED_EIGH_HELPER", "on").strip().lower() or "on"
    if value not in ("on", "off"):
        raise ValueError("PARSEC_MPI_SHARED_EIGH_HELPER must be on or off")
    return value

# What a rank does with an error that leaves the other ranks inside a collective (set_failure_handler).
_failure_handler = None


def set_failure_handler(handler=None) -> None:
    """Install (or, with ``None``, remove) what a rank does with an error inside a step of a shared basis.

    ``handler(group, error)`` is called on the rank where :meth:`MPIShardGroup.random_basis`,
    :meth:`~MPIShardGroup.filter`, :meth:`~MPIShardGroup.ritz` or :meth:`~MPIShardGroup.orthonormal_ritz`
    raised anything but :class:`rayleigh_ritz.GeneralizedRitzStabilityError` (which every rank raises
    together, after the root's verdict).  Such an error may stop a rank between two collectives while the
    others wait in the next one: the commands of the MPI context gather the errors of the ranks, which the
    ranks still inside an ``Alltoallv`` never reach.  The full-SCF runner installs a handler that reports
    the error and aborts the job (:mod:`benchmarks.mpi_full_scf`); without one the error is raised as it
    is.  Seen on 16 A100 ranks: the first eigensolve of 5,832 atoms waited 74 minutes on an error of ten of
    the ranks.
    """
    global _failure_handler
    _failure_handler = handler


def _ends_the_job_on_failure(method):
    """Hand an error of ``method`` that only some ranks may meet to :func:`set_failure_handler`'s handler."""

    @functools.wraps(method)
    def run(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        except GeneralizedRitzStabilityError:
            raise
        except BaseException as error:
            if _failure_handler is not None and self.size > 1:
                _failure_handler(self, error)
            raise

    return run


def shared_transport() -> str:
    """``PARSEC_MPI_SHARED_TRANSPORT``: ``cuda``, ``host`` or ``auto`` (the default).

    ``auto`` passes device arrays to MPI where ``MPICH_GPU_SUPPORT_ENABLED``
    is ``1`` and stages them through the host otherwise.
    """

    value = os.environ.get("PARSEC_MPI_SHARED_TRANSPORT", "auto").strip().lower() or "auto"
    if value not in {"auto", "cuda", "host"}:
        raise ValueError("PARSEC_MPI_SHARED_TRANSPORT must be auto, cuda or host")
    if value == "auto":
        return "cuda" if os.environ.get("MPICH_GPU_SUPPORT_ENABLED", "0").strip() == "1" else "host"
    return value


def shared_ritz_route(default: str = "rows") -> str:
    """``PARSEC_MPI_SHARED_RITZ``: ``rows``, ``rounds`` or ``auto`` (the default), the Ritz step of a shared basis.

    ``rows`` moves the filtered columns and ``H`` times them to two row blocks
    of ``m`` columns each and keeps both, beside the columns, until the
    rotation: three shares of the basis at the peak of every rank.
    ``rounds`` keeps one row block, that of the basis, and forms ``H X`` a
    round of columns at a time, each projected as it arrives; the rotated
    rows go back in the same rounds (:meth:`MPIShardGroup._ritz_in_rounds`):
    two shares.  ``auto`` is ``default``, the route of the group
    (:class:`MPIShardGroup`): ``block`` where the full-SCF runner asks for it
    (every run since 2026-11-15; before, ``rounds`` for a periodic cell and
    ``rows`` for a cluster, which those values restore bit for bit), ``rows``
    for a group made without a route.

    ``block`` (:meth:`MPIShardGroup._ritz_one_block`) keeps the row block in
    the allocation of the columns, which :meth:`MPIShardGroup.random_basis`
    pads by the little the layout needs: one share and the buffers of a
    round, with the exchanges and Gram products of ``rounds``.

    Measured on 16 A100 (2026-11-08, bulk diamond of 4,096 atoms, 8,204
    states, 12.3 GB of orbitals per rank): ``rounds`` held 27.1 GiB of arrays
    per rank (root 30.6) where ``rows`` held 36.6 (root 42.0), and its pass
    took 5.5 s in the exchanges, Gram products and rotation where ``rows``
    took 6.7 (fewer Gram products: the lower triangles of blocks of both
    matrices, no full overlap).  The energies of its first six SCF steps
    (-46,710 Ry, far from converged) were those of ``rows`` within 8e-7 Ry
    (6e-8 at the first); converged SCFs of 216 and 512 atoms on 4 ranks ended
    within 2e-12 and 2e-11 Ry of ``rows``, in the same number of steps.
    """

    value = os.environ.get("PARSEC_MPI_SHARED_RITZ", "auto").strip().lower() or "auto"
    if value not in {"auto", "rows", "rounds", "block"}:
        raise ValueError("PARSEC_MPI_SHARED_RITZ must be auto, rows, rounds or block")
    if default not in {"rows", "rounds", "block"}:
        raise ValueError("the default Ritz route of a shared basis must be rows, rounds or block")
    return default if value == "auto" else value


#: ``PARSEC_CUPY_SECTOR_BASIS_REUSE``: ``auto`` (the default since 2026-12-07) lets the basis of a sector that is
#: solved again take the allocation of the basis it replaces where it fits in it, instead of returning that memory
#: to the driver and asking for a block of nearly the same size beside everything else the device holds; ``off`` is
#: the former behaviour.  It decides which memory the new basis occupies and nothing else: every column of it is
#: written before it is read, from the random stream or from the host copy of a growth, so no value of any run
#: changes.  On 16 A100 the 64,000-atom cell at the production settings died in its second SCF step because of it
#: (M2 of the backlog: 36.7 GB asked of a card with 3.98 GB free, while the 36.9 GB allocation of the first solve
#: had just been given up).
SECTOR_BASIS_REUSE_ENV = "PARSEC_CUPY_SECTOR_BASIS_REUSE"


def sector_basis_reuse_setting() -> str:
    """``PARSEC_CUPY_SECTOR_BASIS_REUSE``: ``auto`` (the default) or ``off``; another value is refused."""

    value = os.environ.get(SECTOR_BASIS_REUSE_ENV, "auto").strip().lower() or "auto"
    if value not in {"auto", "off"}:
        raise ValueError(f"{SECTOR_BASIS_REUSE_ENV} must be auto or off")
    return value


#: ``PARSEC_CUPY_SECTOR_GROWTH_RESERVE``: ``auto`` (the default since 2026-12-07) allocates a sector's share of a
#: shared basis with room for the columns that one growth of the spectral bracket can add, so that the grown basis
#: is re-sliced in that allocation (``PARSEC_CUPY_SECTOR_BASIS_REUSE``) instead of asking the device for a second
#: block of its size; ``off`` is the former capacity.  The room is the growth law of the solver itself
#: (:func:`symmetry.regrown_count`: a sector whose margin was cut for memory grows by the subspace buffer and at
#: most 2 % of its states) and not a number fitted to one cell -- a sector that keeps its full margin grows by half
#: instead, which no reserve can carry, and such a growth takes the former path.  Measured on 16 A100: the
#: 64,000-atom cell asked for 1,341 columns where its allocation held 1,338, three short.
SECTOR_GROWTH_RESERVE_ENV = "PARSEC_CUPY_SECTOR_GROWTH_RESERVE"
#: The subspace buffer of the input (``Subspace_Buffer_Size``), which the growth law adds beside its 2 %: the
#: increment a group is told by the first solve that knows the settings (``growth_increment``), and this where it
#: was told none.
DEFAULT_GROWTH_INCREMENT = 6


def sector_growth_reserve_setting() -> str:
    """``PARSEC_CUPY_SECTOR_GROWTH_RESERVE``: ``auto`` (the default) or ``off``; another value is refused."""

    value = os.environ.get(SECTOR_GROWTH_RESERVE_ENV, "auto").strip().lower() or "auto"
    if value not in {"auto", "off"}:
        raise ValueError(f"{SECTOR_GROWTH_RESERVE_ENV} must be auto or off")
    return value


def growth_reserve_columns(width: int, increment: int = DEFAULT_GROWTH_INCREMENT, size: int = 1,
                           wanted: bool = True) -> int:
    """Columns of room for one growth of a share of ``width`` columns among ``size`` ranks (``0`` where off).

    The law is the solver's own (:func:`symmetry.regrown_count`): a sector whose margin was cut for memory is
    solved again with ``increment`` states more and at most 2 % of its states on top, so a rank's share grows by
    the share of that.  The count behind ``width`` is at most ``width x size``, which is what is used here, and
    one column is added for the rounding of the two shares -- so the room is never short of what such a growth
    asks for, and is of the order of 2 % of a share: 30 columns of the 1,313 that a rank of the 64,000-atom cell
    holds, of which its layout already left 25.

    A sector that keeps its full margin grows by half (``_ensure_spectral_bracket``), which is 50 % of the basis
    and cannot be reserved; that growth takes the former path, an allocation of its own, and the refusal of
    :meth:`symmetry.CuPySymmetrySCFEigensolver._refuse_growth_that_cannot_fit` where the device cannot give it.
    ``wanted`` is therefore ``False`` for such a sector -- the solve of a sector tells its group whether its
    margin was cut (``growth_reserve_wanted``) -- so **a run whose margins are not cut keeps the capacity it has
    today, to the byte**, and the room is taken only where a bounded growth can use it.
    """

    width, size = int(width), max(1, int(size))
    if width <= 0 or not wanted or sector_growth_reserve_setting() == "off":
        return 0
    count = width * size
    regrown = count + max(1, int(increment)) + -(-2 * count // 100)
    return max(0, -(-regrown // size) - width) + 1


def coefficient_buffer_policy() -> str:
    """``pair`` (the default) or ``own`` from ``PARSEC_MPI_SHARED_COEFFICIENT_BUFFER``.

    Where the block route broadcasts the coefficients of its small solve
    (:meth:`MPIShardGroup._small_solve`).  ``pair`` writes them into the
    second matrix of the summed pair, which only the root and its two
    helpers read after the sum and none of them after the eigensolve: no
    rank then holds a broadcast buffer of its own, and none the
    Fortran-ordered copy that the broadcast made of it (two ``m x m`` arrays
    on every rank).  The Ritz values and the coefficients are those of
    ``own`` bit for bit; what changes is that the whitened projected
    Hamiltonian is no longer returned by the step (an empty array, as on
    every rank but the root before), since the coefficients take its memory.
    Nothing in the SCF reads it there -- the next Ritz pass overwrote it in
    any case, which the route has said since the memory round of 2026-11-15
    -- and ``own`` restores it with the buffer of before.
    """

    value = os.environ.get("PARSEC_MPI_SHARED_COEFFICIENT_BUFFER", "pair").strip().lower() or "pair"
    if value not in {"pair", "own"}:
        raise ValueError("PARSEC_MPI_SHARED_COEFFICIENT_BUFFER must be pair or own")
    return value


def _stderr():
    """``sys.stderr``, imported where it is used (the module keeps no import of ``sys``)."""

    import sys

    return sys.stderr


def dense_refusal_setting() -> str:
    """``PARSEC_CUPY_SECTOR_MEMORY_REFUSAL``: ``auto`` (the default) or ``off``; another value is refused.

    ``auto`` stops a run before the first Ritz step of a shared basis where that step's own arrays -- the
    ``m x m`` matrices of :meth:`MPIShardGroup._dense_stage_matrices` and the buffers of a round -- do not fit
    what the device has free beside this rank's share of the basis
    (:meth:`MPIShardGroup._refuse_dense_stage_that_cannot_fit`).  Such a run ended in an out-of-memory inside
    the step, minutes after the set-up of a large cell (bulk diamond without symmetry, 9,680 atoms on 16 A100:
    no SCF step in 30 minutes, no diagnostics).  ``off`` keeps that.

    ONE switch stands for every memory refusal of the sector routes, and ONE reader reads it:
    :func:`symmetry.sector_memory_refusal_setting`, which this function calls.  The other refusals under the same
    name are the ones before the first SCF step and at a growth of the spectral bracket
    (:meth:`symmetry.CuPySymmetrySCFEigensolver._refuse_growth_that_cannot_fit`), which count the resident state
    vectors; this one counts what those leave out -- the ``m x m`` matrices and the round buffers of the Ritz step
    -- so the three are complementary and a user who turns the switch off turns all of them off together.  The
    import is inside the function because :mod:`symmetry` imports this module the same way, so neither can import
    the other at module level.
    """

    from .symmetry import sector_memory_refusal_setting

    return sector_memory_refusal_setting()


def exchange_bytes() -> int:
    """``PARSEC_MPI_SHARED_EXCHANGE_BYTES``: the send (and receive) buffer of one round."""

    raw = os.environ.get("PARSEC_MPI_SHARED_EXCHANGE_BYTES", str(1 << 30)).strip()
    value = int(raw)
    if value < 8:
        raise ValueError("PARSEC_MPI_SHARED_EXCHANGE_BYTES must be at least 8")
    return value


def row_edges(rows: int, size: int) -> list[int]:
    """Balanced contiguous row blocks, one per rank."""

    quotient, remainder = divmod(int(rows), int(size))
    edges = [0]
    for rank in range(int(size)):
        edges.append(edges[-1] + quotient + (1 if rank < remainder else 0))
    return edges


def _host_shifted_cholesky(matrix: np.ndarray, rows: int, *, shifted: bool) -> np.ndarray:
    """Lower Cholesky factor of the symmetrized overlap ``X.T X`` of ``rows`` rows, on the host.

    With ``shifted`` (the first of the three passes) the factor of
    ``A + s I`` with Fukaya et al.'s shift ``s = 11 (N m + m (m + 1)) u ||A||_2``,
    which makes the factorization succeed for any basis of condition number
    below about 1e15.  ``||A||_2`` comes from an SVD of the ``m x m`` matrix,
    ``O(m^3)`` on the host.
    """

    states = int(matrix.shape[0])
    matrix = 0.5 * (matrix + matrix.T)
    if shifted:
        shift = 11.0 * (rows * states + states * (states + 1)) * np.finfo(float).eps
        matrix = matrix + shift * np.linalg.norm(matrix, 2) * np.eye(states)
    return np.linalg.cholesky(matrix)


def _device_shifted_cholesky(overlap, rows: int, *, shifted: bool):
    """:func:`_host_shifted_cholesky` on the device that holds ``overlap`` (cuSOLVER).

    The shift takes the Frobenius norm of ``A = X.T X`` in place of its
    2-norm: an upper bound of it (at most ``sqrt(m)`` times larger) that costs
    ``O(m^2)``, the replacement Fukaya et al. name for the 2-norm, where the
    host takes an SVD.  The larger shift leaves the factor of the first pass
    less exact, which the two unshifted passes repair: the basis that the
    three passes return is orthonormal either way.  Raises
    ``numpy.linalg.LinAlgError`` where cuSOLVER reports a failed
    factorization or the factor is not finite.
    """

    import cupyx

    cp, _ = require_cupy()
    states = int(overlap.shape[0])
    matrix = 0.5 * (overlap + overlap.T)
    if shifted:
        shift = 11.0 * (rows * states + states * (states + 1)) * np.finfo(float).eps
        norm = float(cp.linalg.norm(matrix).item())
        matrix[cp.diag_indices(states)] += shift * norm
    with cupyx.errstate(linalg="raise"):
        factor = cp.linalg.cholesky(matrix)
    if not all_finite(factor):
        raise np.linalg.LinAlgError("the Cholesky factor of the overlap is not finite")
    return factor


def _solve_lower_transpose_in_place(factor, block) -> None:
    """``block <- block L^-T`` in place for a lower triangular ``L`` (``factor``): one cuBLAS ``dtrsm``.

    ``block`` is a Fortran-ordered ``r x m`` float64 device array (the rows of
    this rank), ``factor`` an ``m x m`` one; the solve from the right needs
    neither a transposed copy of the rows nor a result array.
    """

    from cupy_backends.cuda.libs import cublas

    cp, _ = require_cupy()
    rows, states = (int(value) for value in block.shape)
    if not rows or not states:
        return
    if not block.flags.f_contiguous or block.dtype != cp.float64:
        raise ValueError("the rows must be a Fortran-ordered float64 block")
    factor = cp.asfortranarray(factor, dtype=cp.float64)
    one = np.array(1.0, dtype=np.float64)
    cublas.dtrsm(
        cp.cuda.device.get_cublas_handle(),
        cublas.CUBLAS_SIDE_RIGHT,
        cublas.CUBLAS_FILL_MODE_LOWER,
        cublas.CUBLAS_OP_T,
        cublas.CUBLAS_DIAG_NON_UNIT,
        rows,
        states,
        one.ctypes.data,
        factor.data.ptr,
        states,
        block.data.ptr,
        rows,
    )


def _device_condition_number(overlap, in_place: bool = False):
    """The condition number of the summed overlap from its symmetric spectrum on the root's device, also near the guard.

    The ``condition`` of :func:`rayleigh_ritz.solve_whitened_ritz_on_device`, computed here before that returns:
    ``lambda_max / lambda_min`` from cuSOLVER's ``eigvalsh``, infinite for a spectrum that is not positive or not
    finite.  The solve of one device downloads the overlap for an SVD on the host where that number is above a
    hundredth of the limit (``_device_overlap_condition``), ``O(m^3)`` host work that a filtered bulk basis
    reaches in its later passes (the SCF step of 3,468 states where it happened took 7 s longer than the others,
    on 16 A100; the SVD grows as ``m^3``).  The number only decides whether the generalized solve is refused; the
    coefficients do not depend on it.

    ``in_place`` (a C-ordered symmetric overlap of no further use) lets cuSOLVER work in its memory, read
    F-ordered (the same matrix), instead of the copy that ``eigvalsh`` makes: the same spectrum.
    """

    import cupyx

    cp, _ = require_cupy()
    try:
        with cupyx.errstate(linalg="raise"):
            if in_place:
                values = cp.asnumpy(eigh_in_place(overlap.T, vectors=False))
            else:
                values = cp.asnumpy(cp.linalg.eigvalsh(overlap))
    except np.linalg.LinAlgError as error:
        failure = error

        def failed():
            raise failure

        return failed
    number = (
        float(values[-1] / values[0])
        if values.size and np.all(np.isfinite(values)) and values[0] > 0
        else float("inf")
    )
    return lambda: number


def _stability_error(message: str, filtered) -> GeneralizedRitzStabilityError:
    """A :class:`rayleigh_ritz.GeneralizedRitzStabilityError` that carries the intact ``filtered`` basis."""

    error = GeneralizedRitzStabilityError(message)
    error.filtered = filtered
    return error


def _skip(seed, draws: int):
    """The DLARNV seed after ``draws`` values of the stream."""

    state = _seed_to_integer(seed)
    return _integer_to_seed((state * pow(_MULTIPLIER, int(draws), _MODULUS)) % _MODULUS)


class SharedBasis(DistributedBasis):
    """An ``N x m`` basis of which this rank holds the columns of ``layout.parts[rank]``.

    ``blocks`` has one entry per rank, the local block at the index of this
    rank and ``None`` elsewhere, so that the code written for the blocks of
    the devices of a group (:class:`distributed_state.DistributedBasis`)
    reaches the local one through :meth:`MPIShardGroup.map`.  ``shape`` is
    the shape of the whole basis, ``nbytes`` the bytes of this rank.
    """

    def __init__(self, group: "MPIShardGroup", block, layout) -> None:
        layout = _as_layout(layout)
        if len(layout.parts) != group.size:
            raise ValueError("a shared basis needs the column ranges of every rank")
        width = layout.widths[group.rank]
        if block.ndim != 2 or int(block.shape[1]) != width or not block.flags.f_contiguous:
            raise ValueError("the local block must be Fortran-ordered with the columns of this rank")
        blocks = [None] * group.size
        blocks[group.rank] = block
        self.group = group
        self.blocks = tuple(blocks)
        self.layout = layout
        self.shape = (int(block.shape[0]), layout.columns)

    @property
    def local(self):
        return self.blocks[self.group.rank]

    @property
    def nbytes(self) -> int:
        return int(self.local.nbytes)

    def __getitem__(self, key) -> "SharedBasis":
        if (
            not isinstance(key, tuple)
            or len(key) != 2
            or key[0] != slice(None)
            or not isinstance(key[1], slice)
            or key[1].start not in (None, 0)
            or key[1].step not in (None, 1)
        ):
            raise IndexError("a shared basis supports only basis[:, :count]")
        layout = self.layout.leading(len(range(self.shape[1])[key[1]]))
        width = layout.widths[self.group.rank]
        return SharedBasis(self.group, self.local[:, :width], layout)

    def take(self) -> list:
        blocks, self.blocks = list(self.blocks), ()
        return blocks

    def density(self, builder, occupations: np.ndarray, volume_element: float) -> np.ndarray:
        """This rank's part of the density of the leading ``len(occupations)`` columns.

        The ranks' parts are summed by the density command of the MPI
        context.  A rank that holds none of those columns returns zeros.
        """

        cp, _ = require_cupy()
        weights = np.asarray(occupations, dtype=np.float64)
        if weights.ndim != 1 or weights.size > self.shape[1]:
            raise ValueError("occupations do not select leading columns of this basis")
        selected = self[:, : weights.size]
        block = selected.local
        if not block.shape[1]:
            return np.zeros(int(block.shape[0]), dtype=np.float64)
        held = [weights[column : column + count] for column, _offset, count in selected.layout.spans(self.group.rank)]
        with cp.cuda.Device(self.group.device):
            return builder(block, held[0] if len(held) == 1 else np.concatenate(held), volume_element)


class _RowExchange:
    """The rounds of one move of column blocks to row blocks (or back), for one layout.

    Round ``j`` moves the local columns ``j * width`` onwards of every rank;
    ``width`` is the same on every rank, so that all of them take part in
    every round, an empty one included.
    """

    def __init__(self, group: "MPIShardGroup", layout, rows: int, width: int) -> None:
        self.group = group
        self.layout = layout
        self.rows = int(rows)
        self.edges = row_edges(rows, group.size)
        self.own = self.edges[group.rank + 1] - self.edges[group.rank]
        self.width = max(1, int(width))
        widest = max(layout.widths) if layout.widths else 0
        self.rounds = -(-widest // self.width) if widest else 0

    def counts(self, step: int) -> list[int]:
        first = step * self.width
        return [max(0, min(self.width, w - first)) for w in self.layout.widths]

    def block_storage(self) -> tuple[int, int]:
        """Where the row block lies in the allocation of this rank's columns, and the elements it needs.

        The columns fill the allocation from its start (``rows`` elements
        each); the row block (``own x m``, Fortran order, its columns in
        round order) starts ``offset`` elements in.  The columns go to rows
        in decreasing rounds, so that before round ``j`` the columns of the
        rounds below ``j`` (the first ``rows * min(w, j * width)`` elements)
        are still unread while the rows of round ``j`` arrive at
        ``offset + own * starts[j]``: ``offset`` is the least value that keeps
        the second at or behind the first at every round.  The way back, in
        increasing rounds, then writes the columns of round ``j`` only over
        rows already sent.  Returns ``(offset, capacity)`` in float64
        elements; ``capacity`` covers both layouts.  It is ``rows * w`` plus
        at most a round or two where the widths of the ranks differ.
        """

        offset, starts = 0, 0
        mine = self.layout.widths[self.group.rank]
        for step in range(self.rounds + 1):
            offset = max(offset, self.rows * min(mine, step * self.width) - self.own * starts)
            if step < self.rounds:
                starts += sum(self.counts(step))
        return offset, max(self.rows * mine, offset + self.own * self.layout.columns)

    def heights(self) -> list[int]:
        return [self.edges[q + 1] - self.edges[q] for q in range(self.group.size)]

    def round_order(self) -> tuple[np.ndarray, list[int]]:
        """The basis column of every column of a row block in round order, and where each round starts in it.

        The receive buffer of round ``j`` of :meth:`pack_columns` is an
        ``own x n_j`` Fortran-ordered block of rows: the local columns
        ``j * width`` onwards of rank 0, then those of rank 1, and so on.
        Laid side by side, round after round, these blocks are the row block
        of the basis with its columns permuted: column ``p`` of it is column
        ``order[p]`` of the basis, and round ``j`` fills ``starts[j]:starts[j + 1]``.
        """

        columns, starts = [], [0]
        for step in range(self.rounds):
            first = step * self.width
            counts = self.counts(step)
            for r, count in enumerate(counts):
                for column, _offset, span in self.layout.spans(r, first, first + count):
                    columns.append(np.arange(column, column + span, dtype=np.int64))
            starts.append(starts[-1] + sum(counts))
        order = np.concatenate(columns) if columns else np.zeros(0, dtype=np.int64)
        return order, starts

    # Columns to rows.

    def pack_columns(self, cp, local, step: int, *, start: int | None = None, receive=None, send=None):
        """The send buffer and counts of round ``step`` from this rank's columns.

        ``local`` holds the local columns of the round from its column
        ``start`` on (``step * width`` by default, the whole local block).
        ``receive``, where given, is the buffer to receive into, of at least
        the received count; a new one otherwise.  ``send``, where given, is
        a flat buffer of at least the sent count, whose leading part is
        returned as the send buffer; a new one otherwise.
        """

        counts = self.counts(step)
        mine = counts[self.group.rank]
        first = step * self.width if start is None else int(start)
        send_counts = [height * mine for height in self.heights()]
        if send is None:
            send = cp.empty(max(1, sum(send_counts)), dtype=cp.float64)
        else:
            send = send[: max(1, sum(send_counts))]
        offset = 0
        for q, height in enumerate(self.heights()):
            if height and mine:
                piece = send[offset : offset + height * mine].reshape((mine, height)).T
                piece[...] = local[self.edges[q] : self.edges[q + 1], first : first + mine]
            offset += height * mine
        receive_counts = [self.own * count for count in counts]
        if receive is None:
            receive = cp.empty(max(1, sum(receive_counts)), dtype=cp.float64)
        else:
            receive = receive[: max(1, sum(receive_counts))]
        return send, send_counts, receive, receive_counts

    def unpack_rows(self, receive, step: int, result) -> None:
        """Lay the received pieces of round ``step`` into the row block ``result``."""

        counts = self.counts(step)
        first = step * self.width
        offset = 0
        for r, count in enumerate(counts):
            if self.own and count:
                piece = receive[offset : offset + self.own * count].reshape((count, self.own)).T
                for column, local_offset, span in self.layout.spans(r, first, first + count):
                    start = local_offset - first
                    result[:, column : column + span] = piece[:, start : start + span]
            offset += self.own * count

    # Rows to columns.

    def pack_rows(self, cp, row_block, step: int):
        counts = self.counts(step)
        mine = counts[self.group.rank]
        first = step * self.width
        send_counts = [self.own * count for count in counts]
        send = cp.empty(max(1, sum(send_counts)), dtype=cp.float64)
        offset = 0
        for r, count in enumerate(counts):
            if self.own and count:
                piece = send[offset : offset + self.own * count].reshape((count, self.own)).T
                for column, local_offset, span in self.layout.spans(r, first, first + count):
                    start = local_offset - first
                    piece[:, start : start + span] = row_block[:, column : column + span]
            offset += self.own * count
        receive_counts = [height * mine for height in self.heights()]
        receive = cp.empty(max(1, sum(receive_counts)), dtype=cp.float64)
        return send, send_counts, receive, receive_counts

    def unpack_columns(self, receive, step: int, target) -> None:
        counts = self.counts(step)
        mine = counts[self.group.rank]
        first = step * self.width
        offset = 0
        for q, height in enumerate(self.heights()):
            if height and mine:
                piece = receive[offset : offset + height * mine].reshape((mine, height)).T
                target[self.edges[q] : self.edges[q + 1], first : first + mine] = piece
            offset += height * mine


class MPIShardGroup:
    """The ranks of ``comm`` sharing the basis of one sector, one device each.

    ``operator`` is this rank's replica of the sector operator, on its
    device.  ``devices`` has one entry per rank: index ``i`` stands for rank
    ``i``, as the device index does in :class:`distributed_state.SectorDeviceGroup`.
    """

    owner = 0

    def __init__(self, comm, operator, *, transport: str | None = None, ritz_route: str = "rows",
                 round_buffers: dict | None = None) -> None:
        self.comm = comm
        # The Ritz step where PARSEC_MPI_SHARED_RITZ is auto (shared_ritz_route).
        shared_ritz_route(ritz_route)
        self.ritz_route = ritz_route
        self.rank, self.size = int(comm.rank), int(comm.size)
        self.devices = tuple(range(self.size))
        self.device = int(operator.effective_potential.device.id)
        # The devices of this process, where code reads real device ids.
        self.local_devices = (self.device,)
        self._operator_ref = ref(operator)
        self.transport = shared_transport() if transport is None else transport
        if self.transport not in {"cuda", "host"}:
            raise ValueError("transport must be cuda or host")
        try:
            from mpi4py import MPI

            self._mpi = MPI if type(comm).__module__.startswith("mpi4py") else None
        except ImportError:
            self._mpi = None
        self.seconds = {
            name: 0.0
            for name in ("filter", "apply", "to_rows", "gram", "reduce", "dense", "rotate", "to_columns")
        }
        self.passes = 0
        self.exchanged_bytes = 0
        # Ritz steps of the block route whose columns had no room for their row block (see _ritz_one_block).
        self.separate_row_blocks = 0
        # The allocation of a basis that is being replaced, offered for its replacement, and how often one
        # served (see offer_basis_allocation).
        self._offered: tuple | None = None
        self.reused_allocations = 0
        # The sector this group serves (the solve of the sector sets it) and whether its first allocation has
        # been reported (_report_allocation).
        self.sector: int | None = None
        self._allocation_said = False
        # The columns of room that the last allocation kept for one growth (growth_reserve_columns), the
        # subspace buffer of the input, which the first solve that knows the settings hands in, and whether the
        # margin of this sector was cut for memory, which is the class of growth a reserve can serve (the solve
        # of the sector sets it: symmetry.CuPySymmetrySCFEigensolver._run_one_sector).
        self.reserved_columns = 0
        self.growth_increment = DEFAULT_GROWTH_INCREMENT
        self.growth_reserve_wanted = False
        # The round buffers of the block route, kept from step to step (see _round_buffer); the groups of the
        # sectors that one rank solves one after another on its device may hand in one dict for all of them.
        self._buffers: dict = {} if round_buffers is None else round_buffers

    # ----- the interface of SectorDeviceGroup ---------------------------

    def map(self, function):
        """Run ``function(rank, device)`` for this rank only; a one-item list."""

        cp, _ = require_cupy()
        with cp.cuda.Device(self.device):
            value = function(self.rank, self.device)
            cp.cuda.get_current_stream().synchronize()
        return [value]

    def _operator(self, device=None):
        operator = self._operator_ref()
        if operator is None:
            raise ReferenceError("the operator of a shared basis was released")
        return operator

    def column_layout(self, blocks) -> ColumnLayout:
        """Each rank's shares of the two halves of ``blocks``, or contiguous shares."""

        blocks = tuple(blocks)
        ranges = interleaved_ranges(blocks, self.size)
        if ranges is None:
            partitions = block_partitions(blocks, self.size)
            ranges = [(blocks[first].start, blocks[last - 1].stop) for first, last in partitions]
            end = blocks[-1].stop
            ranges.extend([(end, end)] * (self.size - len(ranges)))
        return ColumnLayout(tuple(ranges))

    def offer_basis_allocation(self, block) -> int:
        """Keep the allocation of ``block`` for the next basis of this sector; return its elements (``0`` if none).

        A sector that is solved again from a new basis (a growth of the spectral bracket, or a reset) drops its
        old basis and asks :meth:`allocate_columns` for a new one.  The two are nearly the same size -- on the
        64,000-atom cell of M2 the allocation of the first solve is 36,937,728,000 B (1,336 columns of
        3,456,000 rows) and the growth asks for 36,734,976,000 B (1,329 columns), equal to the byte on other
        ranks -- while the old one is handed back to the driver in between and the new one asked of it afresh:
        a device that holds the bases of the sectors of its rank has no room for a second copy of one of them
        (two shares of 36.97 GB and 4.9 GB of group buffers of an 85.09 GB card there), and the step ends in an
        out-of-memory.  Offered here before the old basis is dropped, that allocation serves the new basis
        where the new one fits in it, and nothing new is asked of the driver.

        Only the pointer and the elements from it to the end of its allocation are kept
        (:meth:`distributed_state.SectorDeviceGroup._room`), which holds that memory and nothing else alive,
        and the next :meth:`allocate_columns` clears the offer whether it used it or not: the window is the one
        between dropping a basis and allocating its replacement.  The data of the old basis is overwritten by
        the new one, column by column, from the random stream or from the host copy that the growth staged
        (:mod:`sector_growth`), so no value of any run changes.  ``PARSEC_CUPY_SECTOR_BASIS_REUSE=off`` keeps
        the former behaviour.
        """

        self._offered = None
        if sector_basis_reuse_setting() == "off" or block is None:
            return 0
        try:
            pointer = block.data
            room = int(SectorDeviceGroup._room(block))
        except Exception:  # noqa: BLE001 - an offer that cannot be read is simply not made
            return 0
        if room <= 0:
            return 0
        self._offered = (pointer, room)
        return room

    def allocate_columns(self, rows: int, layout):
        """This rank's columns (``rows x w``, Fortran order), in an allocation with room for the row block.

        Under the ``block`` route (:func:`shared_ritz_route`) the allocation
        has the elements of :meth:`_RowExchange.block_storage`, so that
        :meth:`_ritz_one_block` lays the rows out inside it; otherwise it is
        the columns alone.

        The allocation of the basis this one replaces serves it where it was offered
        (:meth:`offer_basis_allocation`) and holds **what this basis itself needs** -- its columns and, on the
        block route, the room of its own row block; nothing is asked of it for a further growth.  A new
        allocation, on the other hand, is made large enough for the basis **after one growth**
        (:meth:`growth_storage`), so that the two calls agree by construction: what the grown basis asks for is
        what the first allocation was given.  A sector that grows twice therefore takes the former path and the
        refusal's numbers.  The offer is cleared here either way.
        """

        cp, _ = require_cupy()
        layout = _as_layout(layout)
        shape = (int(rows), layout.widths[self.rank])
        offered, self._offered = getattr(self, "_offered", None), None
        # What this basis needs: its columns, and on the block route the elements that let its row block lie in
        # the same allocation (_ritz_one_block).
        needed = shape[0] * shape[1]
        block_route = shared_ritz_route(self.ritz_route) == "block" and needed
        if block_route:
            _offset, capacity = _RowExchange(self, layout, rows, self._round_width(rows)).block_storage()
            needed = max(int(capacity), needed)
        if offered is not None and needed and offered[1] >= needed:
            self.reused_allocations += 1
            return cp.ndarray(shape, dtype=cp.float64, memptr=offered[0], order="F")
        if not needed:
            return cp.empty(shape, dtype=cp.float64, order="F")
        # A new allocation carries what the basis after one growth of the spectral bracket will need
        # (PARSEC_CUPY_SECTOR_GROWTH_RESERVE), so that the growth is re-sliced in it.
        wanted = max(needed, self.growth_storage(rows, layout))
        self.reserved_columns = max(0, wanted // shape[0] - shape[1])
        self._report_allocation(shape[1], wanted // shape[0])
        # What the request is made of, where a diagnostic switch asks: a block of this size arriving while little
        # is held is either a legitimate basis or an arithmetic fault, and the two cannot be told apart from the
        # out-of-memory alone (the 20^3 record cell asked for 60,922,368,000 bytes with 3.5 GB held, 2026-12-08).
        # The figures only; the rule is this module's.  ``capacity_bytes`` is what is actually asked for -- the
        # reserve of one growth included, since that is the number the driver will refuse or grant.
        from .atomic_start import memory_note

        memory_note(cp, "basis block", self.rank, rows=shape[0], columns=shape[1],
                    columns_of_the_sector=int(sum(layout.widths)), block_bytes=shape[0] * shape[1] * 8,
                    capacity_bytes=int(wanted) * 8, round_width=int(self._round_width(rows)))
        return SectorDeviceGroup._block(cp, shape, wanted)

    def _report_allocation(self, width: int, columns: int) -> None:
        """Say once what this rank's first allocation of the sector holds, and why.

        A reserve that does not reach an allocation is otherwise seen only when a growth is refused, after the
        first SCF step of a large cell (a run of the 64,000-atom cell spent 2.7 node-hours on that).  One line a rank and
        sector, at the first allocation: the columns allocated, the columns of room above this rank's share, and
        whether the room of one growth was taken at all -- which it is only where the margin of the sector was
        cut for memory.
        """

        if getattr(self, "_allocation_said", False):
            return
        self._allocation_said = True
        import sys

        wanted = bool(getattr(self, "growth_reserve_wanted", False))
        print(
            f" NOTE: sector {getattr(self, 'sector', '?')} on rank {self.rank} of {self.size} allocates "
            f"{int(columns)} columns for its {int(width)} ({int(columns) - int(width)} of room), with the room "
            f"of one growth {'taken' if wanted else 'not taken'} "
            f"(margin {'cut for memory' if wanted else 'not cut'}, subspace buffer "
            f"{int(getattr(self, 'growth_increment', DEFAULT_GROWTH_INCREMENT) or 0)}; "
            f"PARSEC_CUPY_SECTOR_GROWTH_RESERVE)",
            file=sys.stderr, flush=True,
        )

    def growth_storage(self, rows: int, layout) -> int:
        """Elements this rank's share needs after one growth of the spectral bracket (``0`` where none is kept).

        The law is the solver's own (:func:`symmetry.regrown_count`, see :func:`growth_reserve_columns`): the
        count of the sector grows by the subspace buffer and at most 2 % of its states, and the ranks share it as
        they share the count they have.  The layout after that growth is formed here with equal shares of the
        grown count -- the widths of every rank, since the room of a row block depends on all of them -- and the
        storage of that layout is what the allocation must hold.  So the capacity of the first allocation and the
        capacity the grown basis asks for are the same number, by construction, and the grown basis is re-sliced
        where the first one lies: on the 64,000-atom cell of M2 that is 1,366 columns against the 1,338 of today,
        28 more (2.1 % of a block, 1.55 GB on a card that holds two of them).

        ``0`` where the sector keeps its full margin (its growth is by half, which no reserve carries) or where
        the switch is ``off``: there the allocation is what it is today, to the byte.
        """

        if not bool(getattr(self, "growth_reserve_wanted", False)):
            return 0
        if sector_growth_reserve_setting() == "off":
            return 0
        layout = _as_layout(layout)
        rows, mine = int(rows), int(layout.widths[self.rank])
        total = int(layout.columns)
        if not rows or not mine or not total:
            return 0
        increment = max(1, int(getattr(self, "growth_increment", DEFAULT_GROWTH_INCREMENT) or 1))
        # regrown_count of symmetry.py, kept here as its own line so that this module needs no import of it.
        grown = total + increment + -(-2 * total // 100)
        # The layout after the growth: the widths of this one, each wider by the share of the growth.  The
        # differences between the ranks' widths are what the room of a row block is made of ("at most a round or
        # two where the widths of the ranks differ", block_storage), so they are kept: a layout of equal shares
        # would predict no room at all and the grown basis would ask for more than the allocation holds, which
        # is what the first run of this reserve did.
        # One column more a rank than the growth needs, so that a grown layout whose shares round the other way
        # (the room of a row block is made of their differences) is still held: it costs one column of some
        # 1,340 on the 64,000-atom cell.
        step = -(-(grown - total) // self.size) + 1
        widths = [int(value) + step for value in layout.widths]
        offsets = [0]
        for value in widths:
            offsets.append(offsets[-1] + value)
        grown_layout = ColumnLayout(tuple(zip(offsets[:-1], offsets[1:])))
        width = widths[self.rank]
        if shared_ritz_route(self.ritz_route) != "block":
            return rows * width
        _offset, capacity = _RowExchange(
            self, grown_layout, rows, self._round_width(rows)).block_storage()
        return max(int(capacity), rows * width)

    @_ends_the_job_on_failure
    def random_basis(self, generator: LapackRandom, rows: int, layout) -> SharedBasis:
        """This rank's columns of PARSEC's column-major DLARNV stream.

        Each range starts ``column * rows`` values into the stream, the
        generator is left where the whole basis leaves it, and the local
        block equals those columns of the single-device trial basis.
        """

        cp, _ = require_cupy()
        layout = _as_layout(layout)
        rows = int(rows)
        from .lapack_random import device_random_requested

        on_device = device_random_requested()
        start = generator.seed
        with cp.cuda.Device(self.device):
            block = self.allocate_columns(rows, layout)
            for column, offset, count in layout.spans(self.rank):
                generator.seed = _skip(start, column * rows)
                target = block[:, offset : offset + count]
                if on_device:
                    generator.device_uniform_minus_1_1(target.shape, column_major=True, out=target)
                else:
                    target.set(generator.uniform_minus_1_1((rows, count), column_major=True))
            cp.cuda.get_current_stream().synchronize()
        generator.seed = _skip(start, rows * layout.columns)
        return SharedBasis(self, block, layout)

    @_ends_the_job_on_failure
    def fill_leading(self, basis: SharedBasis, saved) -> None:
        """Write saved columns into the leading columns of ``basis`` and scale those of this rank behind them.

        For the first solve of a sector that grows (:mod:`sector_growth`).
        Columns that another rank saved come by ``Alltoallv``, through host
        buffers, in rounds of at most :func:`exchange_bytes` per rank.
        """

        self._fill_block(basis.local, basis.layout, saved)

    def _fill_block(self, block, layout, saved) -> None:
        """The columns of this (virtual) rank in ``block``: see :meth:`fill_leading`."""

        cp, _ = require_cupy()
        rows = int(block.shape[0])
        kept = int(saved.kept)
        spans = list(layout.spans(self.rank))

        def write(columns, values):
            # ``values`` holds the columns ``columns`` (ascending, of this rank in the new layout), side by side.
            done = 0
            while done < len(columns):
                offset = layout.offset(self.rank, columns[done])
                stop = done + 1
                while (stop < len(columns) and columns[stop] == columns[stop - 1] + 1
                       and layout.offset(self.rank, columns[stop]) == offset + stop - done):
                    stop += 1
                block[:, offset : offset + stop - done].set(np.asfortranarray(values[:, done : stop]))
                done = stop

        with cp.cuda.Device(int(block.device.id)):
            if saved.layout is None:
                for start, offset, count in spans:
                    held = max(0, min(start + count, kept) - start)
                    if held:
                        block[:, offset : offset + held].set(
                            np.asfortranarray(saved.arrays[None][:, start : start + held]))
            else:
                self._exchange_saved(rows, layout, saved, write)
            scale = new_column_scale(rows)
            for start, offset, count in spans:
                held = max(0, min(start + count, kept) - start)
                if count > held:
                    block[:, offset + held : offset + count] *= scale
            cp.cuda.get_current_stream().synchronize()

    def _exchange_saved(self, rows, layout, saved, write) -> None:
        """Bring the saved columns that this rank holds in ``layout`` from the ranks that saved them."""

        kept = int(saved.kept)
        old = saved.layout
        array = saved.arrays[self.rank]
        width = max(1, exchange_bytes() // (8 * max(rows, 1)))

        def columns_of(part, first, last):
            return [column for start, stop in part for column in range(max(start, first), min(stop, last))]

        for first in range(0, kept, width):
            last = min(kept, first + width)
            mine_old = columns_of(old.parts[self.rank], first, last)
            mine_new = columns_of(layout.parts[self.rank], first, last)
            sends = [sorted(set(mine_old) & set(columns_of(layout.parts[rank], first, last)))
                     for rank in range(self.size)]
            receives = [sorted(set(mine_new) & set(columns_of(old.parts[rank], first, last)))
                        for rank in range(self.size)]
            send_counts = np.asarray([rows * len(item) for item in sends], dtype=np.int64)
            receive_counts = np.asarray([rows * len(item) for item in receives], dtype=np.int64)
            send = np.empty(int(send_counts.sum()), dtype=np.float64)
            position = 0
            for item in sends:
                for column in item:
                    send[position : position + rows] = array[:, old.offset(self.rank, column)]
                    position += rows
            receive = np.empty(int(receive_counts.sum()), dtype=np.float64)
            send_spec, receive_spec = self._specs(send, send_counts, receive, receive_counts)
            self.comm.Alltoallv(send_spec, receive_spec)
            if not mine_new:
                continue
            into = np.empty((rows, len(mine_new)), dtype=np.float64, order="F")
            place = {column: index for index, column in enumerate(mine_new)}
            position = 0
            for item in receives:
                for column in item:
                    into[:, place[column]] = receive[position : position + rows]
                    position += rows
            write(mine_new, into)

    @_ends_the_job_on_failure
    def filter(self, basis: SharedBasis, blocks, lower, upper, reference, reset) -> SharedBasis:
        """Chebyshev-filter this rank's columns in place; no communication but one broadcast.

        The plan and the interval are the root's, so that every rank filters
        with the same degrees whatever its own spectral bound gave.
        """

        cp, _ = require_cupy()
        started = perf_counter()
        blocks, lower, upper, reference = self.comm.bcast(
            (tuple(blocks), float(lower), float(upper), float(reference)), root=self.owner
        )
        partitions = SectorDeviceGroup._whole_block_partitions(basis.layout, blocks)
        if partitions is None:
            raise RuntimeError("the columns of a shared basis are no whole filter blocks of this plan")
        sigmas = starting_sigmas(blocks, lower, upper, reset, reference)
        layout = basis.layout
        block = basis.local
        basis.take()
        local, starts, offset = [], [], 0
        for first, last in partitions[self.rank]:
            shift = offset - blocks[first].start
            local.extend(FilterBlock(b.start + shift, b.stop + shift, b.degree) for b in blocks[first:last])
            starts.extend(sigmas[first:last])
            offset = local[-1].stop
        result = block
        if local:
            operator = self._operator()
            with cp.cuda.Device(self.device):
                # With graphs where they can record the operator, without them otherwise (an operator without the
                # stencil-major kernels, PARSEC_CUPY_STENCIL_MAJOR=0: filter_graph.PlainBlockFilter).
                result = operator_filter(operator).apply(
                    block, tuple(local), lower, upper, reference, reset, initial_sigma=starts, out=block
                )
                # A unit of irreducible representations: this rank's columns projected onto them
                # (irrep_projection.project_filtered).
                projection = getattr(operator, "irrep_projection", None)
                if projection is not None:
                    result = projection.apply(result)
                cp.cuda.get_current_stream().synchronize()
        self.seconds["filter"] += perf_counter() - started
        return SharedBasis(self, result, layout)

    @_ends_the_job_on_failure
    def ritz(self, operator: Any, filtered: SharedBasis, *, stages: bool):
        """Generalized Rayleigh--Ritz of the filtered basis over all ranks; consumes ``filtered``.

        Returns the Ritz values (on every rank), the rotated basis, written
        back into the local block, and the whitened projected Hamiltonian
        (on the root; an empty array on the other ranks).  On a failed
        stability audit every rank raises
        :class:`rayleigh_ritz.GeneralizedRitzStabilityError` with the intact
        filtered basis as ``error.filtered``.

        :func:`shared_ritz_route` chooses between the two row blocks of
        ``rows`` and the rounds of :meth:`_ritz_in_rounds`.
        """

        route = shared_ritz_route(self.ritz_route)
        if route == "rounds":
            return self._ritz_in_rounds(operator, filtered, stages=stages)
        if route == "block":
            return self._ritz_one_block(operator, filtered, stages=stages)
        cp, _ = require_cupy()
        layout = filtered.layout
        rows = int(filtered.shape[0])
        columns = filtered.local
        filtered.take()

        def stage(name):
            return device_stage(operator, name) if stages else _NoStage()

        with cp.cuda.Device(self.device):
            with stage("subspace_ritz_hamiltonian_seconds"):
                started = perf_counter()
                applied = cp.empty_like(columns, order="F")
                if columns.shape[1]:
                    operator.apply_into(columns, applied)
                cp.cuda.get_current_stream().synchronize()
                self.seconds["apply"] += perf_counter() - started
            with stage("subspace_ritz_projection_seconds"):
                started = perf_counter()
                row_applied = self.to_rows(applied, layout, rows)
                del applied
                row_basis = self.to_rows(columns, layout, rows)
                self.seconds["to_rows"] += perf_counter() - started
            with stage("subspace_ritz_projection_seconds"):
                started = perf_counter()
                packed = cp.ascontiguousarray(
                    cp.stack((row_basis.T @ row_basis, _lower_triangle_product(row_basis, row_applied)))
                )
                cp.cuda.get_current_stream().synchronize()
                self.seconds["gram"] += perf_counter() - started
                started = perf_counter()
                packed = self._sum(packed)
                self.seconds["reduce"] += perf_counter() - started
            eigenvalues, coefficients, whitened = self._small_solve(packed)
            del packed
            if eigenvalues is None:
                # The rows of the refused step go first, and no name of this frame holds the error: one that
                # did would close a cycle (error, traceback, this frame) that kept both row blocks until the
                # collector ran, through the fallback that follows (bulk diamond, 2.2 GiB of columns per rank on
                # 16 ranks: 13.3 GiB live at the peak of the step that fell back).
                del row_applied, row_basis
                raise _stability_error(coefficients, SharedBasis(self, columns, layout))
            with stage("subspace_ritz_rotation_seconds"):
                started = perf_counter()
                # (X C).T = C.T X.T into the row block of H X, which is no longer needed.
                cp.matmul(coefficients.T, row_basis.T, out=row_applied.T)
                del row_basis
                cp.cuda.get_current_stream().synchronize()
                self.seconds["rotate"] += perf_counter() - started
                started = perf_counter()
                columns = self.to_columns(row_applied, layout, rows, target=columns)
                del row_applied
                self.seconds["to_columns"] += perf_counter() - started
        self.passes += 1
        return eigenvalues, SharedBasis(self, columns, layout), whitened

    def _ritz_in_rounds(self, operator: Any, filtered: SharedBasis, *, stages: bool):
        """:meth:`ritz` with one row block: ``H X`` formed, moved and projected a round of columns at a time.

        The rounds are those of the exchanges (:class:`_RowExchange`, at most
        :func:`exchange_bytes` per buffer).  Their receive buffers, side by
        side, are the row block ``R`` of the basis with its columns in round
        order (:meth:`_RowExchange.round_order`, the permutation ``P``), so
        that the basis moves to rows without a copy, and the small problem is
        that of ``X P``:

        * ``S = (X P).T (X P)`` and ``A = (X P).T H (X P)`` are formed as
          their lower triangles of blocks: round ``j`` of ``n_j`` columns
          from ``s_j`` on gives ``S[s_j:, s_j:s_j + n_j] = R[:, s_j:].T R_j``
          and, as its ``H X`` arrives, ``A[s_j:, s_j:s_j + n_j] = R[:, s_j:].T (H X)_j``
          (about half of the products of a full ``S`` and of ``A`` in eight slabs);
        * the root solves ``A C = S C Lambda`` (the Ritz values of ``X``, the
          coefficients ``C`` of ``X P``) and broadcasts ``C`` with its columns
          in round order;
        * round ``j`` of the move back sends the rows ``R C[:, P_j]`` of the
          rotated columns that go out in it, formed into its send buffer, and
          writes the received rows into the local columns of the filtered
          basis, whose rows ``R`` holds by then.

        Beside this rank's columns and ``R``, two shares of the basis, a
        round holds one block of ``H X`` columns, its send and receive buffers
        and the ``m x m`` matrices.  The Ritz values are those of :meth:`ritz`
        to round-off; within a degenerate eigenspace the Ritz vectors may
        differ by a rotation.  On a failed stability audit the columns are
        intact and every rank raises as :meth:`ritz` does.
        """

        cp, _ = require_cupy()
        layout = filtered.layout
        rows = int(filtered.shape[0])
        states = int(layout.columns)
        columns = filtered.local
        filtered.take()
        plan = _RowExchange(self, layout, rows, self._round_width(rows))
        order, starts = plan.round_order()

        def stage(name):
            return device_stage(operator, name) if stages else _NoStage()

        def round_columns(block, step):
            # Columns starts[step]:starts[step + 1] of a Fortran-ordered row block as the flat buffer of a round.
            piece = block.T[starts[step] : starts[step + 1]]
            return piece.reshape(-1) if piece.size else cp.empty(1, dtype=cp.float64)

        with cp.cuda.Device(self.device):
            row_basis = cp.empty((plan.own, states), dtype=cp.float64, order="F")
            packed = cp.zeros((2, states, states), dtype=cp.float64)
            with stage("subspace_ritz_projection_seconds"):
                started = perf_counter()
                for step in range(plan.rounds):
                    send, send_counts, receive, receive_counts = plan.pack_columns(
                        cp, columns, step, receive=round_columns(row_basis, step)
                    )
                    self._exchange(send, send_counts, receive, receive_counts)
                    del send, receive
                self._sync()
                self.seconds["to_rows"] += perf_counter() - started
                started = perf_counter()
                for step in range(plan.rounds):
                    first, last = starts[step], starts[step + 1]
                    if last > first:
                        packed[0, first:, first:last] = transposed_product(
                            cp, row_basis[:, first:], row_basis[:, first:last]
                        )
                self._sync()
                self.seconds["gram"] += perf_counter() - started
                for step in range(plan.rounds):
                    started = perf_counter()
                    mine = plan.counts(step)[self.rank]
                    local_first = step * plan.width
                    applied = cp.empty((rows, mine), dtype=cp.float64, order="F")
                    if mine:
                        operator.apply_into(columns[:, local_first : local_first + mine], applied)
                    self._sync()
                    self.seconds["apply"] += perf_counter() - started
                    started = perf_counter()
                    send, send_counts, receive, receive_counts = plan.pack_columns(cp, applied, step, start=0)
                    del applied
                    self._exchange(send, send_counts, receive, receive_counts)
                    del send
                    self._sync()
                    self.seconds["to_rows"] += perf_counter() - started
                    started = perf_counter()
                    first, last = starts[step], starts[step + 1]
                    if last > first:
                        received = receive[: plan.own * (last - first)].reshape((last - first, plan.own)).T
                        packed[1, first:, first:last] = transposed_product(cp, row_basis[:, first:], received)
                        del received
                    del receive
                    self._sync()
                    self.seconds["gram"] += perf_counter() - started
                started = perf_counter()
                packed = self._sum(packed)
                self.seconds["reduce"] += perf_counter() - started
            eigenvalues, coefficients, whitened = self._small_solve(packed, column_order=order)
            del packed
            if eigenvalues is None:
                # As in ritz(): the rows go first, and no name of this frame holds the error.
                del row_basis
                raise _stability_error(coefficients, SharedBasis(self, columns, layout))
            with stage("subspace_ritz_rotation_seconds"):
                for step in range(plan.rounds):
                    started = perf_counter()
                    first, last = starts[step], starts[step + 1]
                    counts = plan.counts(step)
                    send_counts = [plan.own * count for count in counts]
                    send = cp.empty(max(1, sum(send_counts)), dtype=cp.float64)
                    if plan.own and last > first:
                        # (R C_j).T = C_j.T R.T: the rows of the rotated columns of the round, rank after rank.
                        cp.matmul(
                            coefficients[:, first:last].T,
                            row_basis.T,
                            out=send[: plan.own * (last - first)].reshape((last - first, plan.own)),
                        )
                    self._sync()
                    self.seconds["rotate"] += perf_counter() - started
                    started = perf_counter()
                    receive_counts = [height * counts[self.rank] for height in plan.heights()]
                    receive = cp.empty(max(1, sum(receive_counts)), dtype=cp.float64)
                    self._exchange(send, send_counts, receive, receive_counts)
                    del send
                    plan.unpack_columns(receive, step, columns)
                    del receive
                    self._sync()
                    self.seconds["to_columns"] += perf_counter() - started
                del row_basis, coefficients
        self.passes += 1
        return eigenvalues, SharedBasis(self, columns, layout), whitened

    def _round_buffer(self, cp, name: str, elements: int):
        """A flat float64 buffer of at least ``elements`` elements, the same allocation in every round and step.

        The block route keeps its send, receive and ``H`` buffers for the
        run.  Buffers taken anew in every round leave behind, where GPU-aware
        MPI passes device memory between the ranks of a node by CUDA IPC,
        every freed one that a peer still has mapped: Cray MPICH keeps up to
        ``MPICH_GPU_IPC_CACHE_MAX_SIZE`` (50) handles per process, and memory
        freed under an open handle stays resident.  With the direct
        allocator (a new address for every buffer) a bulk cell of 5,832
        atoms on 16 A100 ran out of memory in its first Ritz step that way,
        with 29 GiB of arrays on a device of 80.  One allocation per buffer
        is one handle, and no allocation in the rounds.
        """

        elements = max(1, int(elements))
        buffer = self._buffers.get(name)
        if buffer is None or buffer.size < elements:
            self._buffers.pop(name, None)
            del buffer
            buffer = cp.empty(elements, dtype=cp.float64)
            self._buffers[name] = buffer
        return buffer[:elements]

    def _round_sizes(self, plan) -> tuple[int, int]:
        """The most elements a round of ``plan`` sends and receives on this rank, in either direction."""

        send = receive = 1
        for step in range(plan.rounds):
            counts = plan.counts(step)
            mine = counts[self.rank]
            moved_to_rows = (plan.rows * mine, plan.own * sum(counts))
            send = max(send, *moved_to_rows)
            receive = max(receive, *moved_to_rows)
        return send, receive

    def _row_block_in_place(self, cp, columns, plan):
        """The row block of :meth:`_RowExchange.block_storage` in the allocation of ``columns``, or a new one.

        Returns ``(row block, separate)``.  A block without the room (one that
        was not made by :meth:`allocate_columns`) gets a row block of its own,
        counted in :attr:`separate_row_blocks`; the steps are the same.
        """

        offset, capacity = plan.block_storage()
        states = int(plan.layout.columns)
        if columns.flags.f_contiguous and SectorDeviceGroup._room(columns) >= capacity:
            return SectorDeviceGroup._view(cp, columns, offset, (plan.own, states)), False
        self.separate_row_blocks += 1
        return cp.empty((plan.own, states), dtype=cp.float64, order="F"), True

    @staticmethod
    def _round_of_rows(cp, row_basis, starts, step):
        """Columns ``starts[step]:starts[step + 1]`` of a Fortran-ordered row block: one contiguous buffer."""

        piece = row_basis.T[starts[step] : starts[step + 1]]
        return piece.reshape(-1) if piece.size else cp.empty(1, dtype=cp.float64)

    def _rows_to_columns_in_place(self, cp, row_basis, columns, plan, starts) -> None:
        """The way back of the block route: rounds in increasing order, each sent from where its rows lie.

        Round ``j`` writes its columns over rows of rounds up to ``j`` only
        (:meth:`_RowExchange.block_storage`), after its exchange has finished.
        """

        _send, most = self._round_sizes(plan)
        buffer = self._round_buffer(cp, "receive", most)
        for step in range(plan.rounds):
            counts = plan.counts(step)
            send = self._round_of_rows(cp, row_basis, starts, step)
            receive_counts = [height * counts[self.rank] for height in plan.heights()]
            receive = buffer[: max(1, sum(receive_counts))]
            self._exchange(send, [plan.own * count for count in counts], receive, receive_counts)
            del send
            plan.unpack_columns(receive, step, columns)
            del receive
        self._sync()

    def _columns_to_rows_in_place(self, cp, columns, row_basis, plan, starts) -> None:
        """The columns to the row block of the block route, rounds in decreasing order, without ``H``."""

        most, _receive = self._round_sizes(plan)
        buffer = self._round_buffer(cp, "send", most)
        for step in reversed(range(plan.rounds)):
            send, send_counts, receive, receive_counts = plan.pack_columns(
                cp, columns, step, receive=self._round_of_rows(cp, row_basis, starts, step), send=buffer
            )
            self._exchange(send, send_counts, receive, receive_counts)
            del send, receive
        self._sync()

    def _ritz_one_block(self, operator: Any, filtered: SharedBasis, *, stages: bool):
        """:meth:`ritz` with the row block of this rank in the allocation of its columns: one share of the basis.

        The step of :meth:`_ritz_in_rounds` with the rounds of the move to
        rows run in decreasing order.  In round ``j`` every rank applies
        ``H`` to its columns of the round (a block of the round's width), then
        sends those columns to the row block, whose rows of round ``j`` arrive
        where the columns of rounds ``j`` and later lay
        (:meth:`_RowExchange.block_storage`), then sends ``H`` times them and
        projects what arrives: ``S[s_j:, s_j:s_j + n_j]`` and
        ``A[s_j:, s_j:s_j + n_j]`` from the rows of rounds ``j`` onwards,
        which are there by then.  These are the Gram products of
        :meth:`_ritz_in_rounds`, the same arrays in the same order, so ``S``,
        ``A`` and the Ritz values are those of ``rounds`` bit for bit.  The
        rows are then rotated in place a tile at a time
        (:func:`rayleigh_ritz._rotate_in_place`, tiles of at most
        :func:`exchange_bytes`) and go back to the columns in increasing
        rounds, each sent from where it lies (:meth:`_rows_to_columns_in_place`);
        the rotated vectors differ from those of ``rounds`` by round-off.

        Beside the one share, a round holds the block of ``H`` times its
        columns, its send and receive buffers, the rotation tile and the
        ``m x m`` matrices.  After a failed stability audit the rows go back
        unrotated, which puts every filtered column back bit for bit, and the
        error is raised on every rank as by :meth:`ritz`.
        """

        cp, _ = require_cupy()
        layout = filtered.layout
        rows = int(filtered.shape[0])
        states = int(layout.columns)
        columns = filtered.local
        filtered.take()
        plan = _RowExchange(self, layout, rows, self._round_width(rows))
        order, starts = plan.round_order()

        def stage(name):
            return device_stage(operator, name) if stages else _NoStage()

        with cp.cuda.Device(self.device):
            if not self.passes:
                # Before the first Ritz step of the sector: what this step needs against what the device has
                # (_refuse_dense_stage_that_cannot_fit); a refusal names the rank count that would hold the run.
                self._refuse_dense_stage_that_cannot_fit(cp, plan, states, columns)
            row_basis, _separate = self._row_block_in_place(cp, columns, plan)
            most_sent, most_received = self._round_sizes(plan)
            send_buffer = self._round_buffer(cp, "send", most_sent)
            receive_buffer = self._round_buffer(cp, "receive", most_received)
            applied_buffer = self._round_buffer(cp, "applied", rows * max(plan.counts(0)[self.rank], 1))
            # The summed pair goes through MPI too: one allocation for the run (see _round_buffer).
            packed = self._round_buffer(cp, "pair", 2 * states * states).reshape((2, states, states))
            packed.fill(0.0)
            with stage("subspace_ritz_projection_seconds"):
                for step in reversed(range(plan.rounds)):
                    first, last = starts[step], starts[step + 1]
                    mine = plan.counts(step)[self.rank]
                    local_first = step * plan.width
                    started = perf_counter()
                    applied = cp.ndarray((rows, mine), dtype=cp.float64, memptr=applied_buffer.data, order="F")
                    if mine:
                        operator.apply_into(columns[:, local_first : local_first + mine], applied)
                    self._sync()
                    self.seconds["apply"] += perf_counter() - started
                    started = perf_counter()
                    send, send_counts, receive, receive_counts = plan.pack_columns(
                        cp, columns, step, receive=self._round_of_rows(cp, row_basis, starts, step), send=send_buffer
                    )
                    self._exchange(send, send_counts, receive, receive_counts)
                    del send, receive
                    send, send_counts, receive, receive_counts = plan.pack_columns(
                        cp, applied, step, start=0, send=send_buffer, receive=receive_buffer
                    )
                    del applied
                    self._exchange(send, send_counts, receive, receive_counts)
                    del send
                    self._sync()
                    self.seconds["to_rows"] += perf_counter() - started
                    started = perf_counter()
                    if last > first:
                        packed[0, first:, first:last] = transposed_product(
                            cp, row_basis[:, first:], row_basis[:, first:last]
                        )
                        received = receive[: plan.own * (last - first)].reshape((last - first, plan.own)).T
                        packed[1, first:, first:last] = transposed_product(cp, row_basis[:, first:], received)
                        del received
                    del receive
                    self._sync()
                    self.seconds["gram"] += perf_counter() - started
                del send_buffer, receive_buffer, applied_buffer
                started = perf_counter()
                packed = self._sum(packed, in_place=True)
                self.seconds["reduce"] += perf_counter() - started
            eigenvalues, coefficients, whitened = self._small_solve(packed, column_order=order)
            del packed
            if eigenvalues is None:
                # As in ritz(): the filtered columns come back unrotated, and no name of this frame holds the error.
                started = perf_counter()
                self._rows_to_columns_in_place(cp, row_basis, columns, plan, starts)
                del row_basis
                self.seconds["to_columns"] += perf_counter() - started
                raise _stability_error(coefficients, SharedBasis(self, columns, layout))
            with stage("subspace_ritz_rotation_seconds"):
                started = perf_counter()
                if plan.own and states:
                    tile = max(1, min(plan.own, exchange_bytes() // (8 * states)))
                    rotated = cp.empty((tile, states), dtype=cp.float64, order="F")
                    _rotate_in_place(row_basis, coefficients, rotated)
                    del rotated
                del coefficients
                self._sync()
                self.seconds["rotate"] += perf_counter() - started
                started = perf_counter()
                self._rows_to_columns_in_place(cp, row_basis, columns, plan, starts)
                del row_basis
                self.seconds["to_columns"] += perf_counter() - started
        self.passes += 1
        return eigenvalues, SharedBasis(self, columns, layout), whitened

    @_ends_the_job_on_failure
    def orthonormal_ritz(self, operator: Any, filtered: SharedBasis, generator) -> tuple:
        """Robust fallback: shifted Cholesky QR of the rows (three passes), then :meth:`ritz`."""

        cp, _ = require_cupy()
        from cupyx.scipy.linalg import solve_triangular

        layout = filtered.layout
        rows = int(filtered.shape[0])
        columns = filtered.local
        filtered.take()
        on_device = dense_solve_on_device()
        block = shared_ritz_route(self.ritz_route) == "block"
        with cp.cuda.Device(self.device):
            if block:
                # The block route: the rows in the allocation of the columns, in round order (a permutation
                # of the columns, which the orthonormalized basis and the Ritz step after it do not depend on
                # beyond round-off), and back to the columns in increasing rounds.
                plan = _RowExchange(self, layout, rows, self._round_width(rows))
                _order, starts = plan.round_order()
                row_basis, _separate = self._row_block_in_place(cp, columns, plan)
                self._columns_to_rows_in_place(cp, columns, row_basis, plan, starts)
            else:
                row_basis = self.to_rows(columns, layout, rows)
            states = int(layout.columns)
            for step in range(3):
                if block:
                    # The overlap of every pass in one allocation for the run, summed in place (see _round_buffer).
                    gram = self._round_buffer(cp, "pair", states * states).reshape((1, states, states))
                    cp.matmul(row_basis.T, row_basis, out=gram[0])
                    overlap = self._sum(gram, in_place=True)[0]
                    # The factor of the pass travels in the memory of that overlap, which no rank reads
                    # again (the next pass forms its own): no buffer and no copy of its own.
                    factor_buffer = overlap if coefficient_buffer_policy() == "pair" else None
                else:
                    overlap = self._sum(cp.ascontiguousarray(row_basis.T @ row_basis)[None])[0]
                    factor_buffer = None
                status, factor = None, None
                if self.rank == self.owner:
                    try:
                        factor = (
                            _device_shifted_cholesky(overlap, rows, shifted=step == 0)
                            if on_device
                            else _host_shifted_cholesky(cp.asnumpy(overlap), rows, shifted=step == 0)
                        )
                    except np.linalg.LinAlgError as exc:
                        status = f"shifted Cholesky QR failed: {exc}"
                status = self.comm.bcast(status, root=self.owner)
                if status is not None:
                    raise RuntimeError(
                        "the filtered basis failed the generalized-Ritz stability audit and could not "
                        "be orthonormalized across the ranks: " + status
                    )
                factor = self._broadcast_matrix(factor, states, into=factor_buffer)
                # X <- X L^-T, row by row: in place on the device route (no copy of the rows),
                # through the transposed rows as before on the host route.
                if on_device:
                    _solve_lower_transpose_in_place(factor, row_basis)
                else:
                    row_basis = cp.asfortranarray(solve_triangular(factor, row_basis.T, lower=True).T)
            if block:
                self._rows_to_columns_in_place(cp, row_basis, columns, plan, starts)
            else:
                columns = self.to_columns(row_basis, layout, rows, target=columns)
            del row_basis
            # A unit of irreducible representations (PARSEC_ORBITAL_IRREPS): the QR combines the filtered columns
            # and draws none, but divides by what remains of nearly dependent ones; this rank's columns go back
            # into the range of its projector before the generalized Ritz step (irrep_projection).
            projection = getattr(operator, "irrep_projection", None)
            if projection is not None:
                projection.apply(columns, filtered=False)
                projection.record(repair=True)
        return self.ritz(operator, SharedBasis(self, columns, layout), stages=False)

    # ----- collectives ----------------------------------------------------

    def _sync(self) -> None:
        cp, _ = require_cupy()
        cp.cuda.get_current_stream().synchronize()

    def _sum(self, packed, *, in_place: bool = False):
        """Sum a device array over the ranks; every rank gets the sum.

        With ``in_place`` (the block route) the sum is written into ``packed``
        (``MPI.IN_PLACE``) instead of a second array of its size.
        """

        cp, _ = require_cupy()
        self._sync()
        if in_place and self._mpi is not None and packed.flags.c_contiguous:
            if self.transport == "cuda":
                self.comm.Allreduce(self._mpi.IN_PLACE, packed)
                return packed
            host = np.ascontiguousarray(cp.asnumpy(packed))
            self.comm.Allreduce(self._mpi.IN_PLACE, host)
            packed.set(host)
            self._sync()
            return packed
        if self.transport == "cuda":
            total = cp.empty_like(packed)
            self.comm.Allreduce(packed, total)
            return total
        host = np.ascontiguousarray(cp.asnumpy(packed))
        total = np.empty_like(host)
        self.comm.Allreduce(host, total)
        return cp.asarray(total)

    def _broadcast_matrix(self, matrix, size: int, into=None, order=None):
        """The root's ``size x size`` matrix (device or host) as a Fortran-ordered device array on every rank.

        Under the block route the broadcast goes through one allocation for
        the run (:meth:`_round_buffer`), or through ``into``, a C-contiguous
        ``size x size`` device array that the caller gives it
        (:meth:`_small_solve`: the second matrix of the summed pair).  The
        memory is read Fortran-ordered on every rank -- the transpose of the
        C-ordered buffer the message travels in -- so the matrix needs no
        copy into an array of its own, as ``cupy.asfortranarray`` made one
        before.  With ``order``, an index array, the root's matrix goes in
        with its columns in that order, which it gathered into an array of
        its own before.
        """

        cp, _ = require_cupy()
        block = shared_ritz_route(self.ritz_route) == "block"
        if block or into is not None:
            buffer = (
                into
                if into is not None
                else self._round_buffer(cp, "matrix", size * size).reshape((size, size))
            )
            # The C-ordered memory of the message, read F-ordered: the matrix itself.
            target = buffer.T
            if self.rank == self.owner:
                self._write_matrix(cp, target, matrix, order)
            if self.transport == "cuda":
                self._sync()
                self.comm.Bcast(buffer, root=self.owner)
                return target
            # The host transport sends the same memory through the host.
            host = np.empty((size, size), dtype=np.float64)
            if self.rank == self.owner:
                self._sync()
                host[...] = cp.asnumpy(buffer)
            self.comm.Bcast(host, root=self.owner)
            buffer.set(np.ascontiguousarray(host))
            self._sync()
            return target
        if order is not None:
            # The routes without a buffer of this kind order the columns where they are formed (_small_solve).
            raise ValueError("a column order needs the buffer of the block route")
        if self.transport == "cuda":
            buffer = (
                cp.ascontiguousarray(cp.asarray(matrix, dtype=cp.float64))
                if self.rank == self.owner
                else cp.empty((size, size), dtype=cp.float64)
            )
            self._sync()
            self.comm.Bcast(buffer, root=self.owner)
            return cp.asfortranarray(buffer)
        host = (
            np.ascontiguousarray(cp.asnumpy(matrix) if isinstance(matrix, cp.ndarray) else matrix, dtype=np.float64)
            if self.rank == self.owner
            else np.empty((size, size), dtype=np.float64)
        )
        self.comm.Bcast(host, root=self.owner)
        return cp.asfortranarray(cp.asarray(host))

    def _dense_stage_matrices(self) -> float:
        """The ``m x m`` arrays of a Ritz step of the block route on THIS rank (:func:`dense_refusal_setting`).

        Two on every rank (the summed pair, the Allreduce buffer of every pass); on the root two more (the
        Cholesky factor and the eigenvectors, which become the coefficients); and on the rank that estimates
        the condition number (:meth:`_condition_helper`) or solves the whitened eigenproblem
        (:meth:`_eigh_helper`) the work array of cuSOLVER's ``syevd``, which asks
        ``_CUSOLVER_SYEVD_MATRICES`` of them for the eigenvectors and as many for the values alone (measured
        with ``xsyevd_bufferSize`` on an A100 and a laptop GPU: 4.03 at 2,048 states and above, 4.16 at 1,024,
        4.75 at 512).
        """

        matrices = 2.0
        if self.rank == self.owner:
            matrices += 2.0
        if self.rank in {self._condition_helper(), self._eigh_helper()}:
            matrices += _CUSOLVER_SYEVD_MATRICES
        return matrices

    def _rank_role(self) -> str:
        if self.rank == self.owner:
            return "the root of the sector"
        if self.rank == self._eigh_helper():
            return "the rank that solves the eigenproblem of its small solve"
        if self.rank == self._condition_helper():
            return "the rank that estimates the condition number of its small solve"
        return "a rank of the sector"

    def _refuse_dense_stage_that_cannot_fit(self, cp, plan, states: int, columns) -> None:
        """Stop a run before its first Ritz step where that step's own arrays do not fit this device.

        The arrays of the step are counted, not guessed: the ``m x m`` arrays of
        :meth:`_dense_stage_matrices` and the buffers of a round of this plan (the send, receive and ``H``
        buffers and the rotation tile).  They are compared with what the device has free, plus what its pool
        still holds, after the basis share of this rank and everything else of the run are allocated -- which
        is all the step can draw on.  A run that fails this check ends in an out-of-memory inside the step
        (the first solve of a large cell, minutes after its set-up); here it ends with one sentence that names
        the bytes, the rank count that would hold it (the basis share falls with the rank count, the ``m x m``
        arrays do not) and, where no rank count would, the state count that is the ceiling of this device.
        ``PARSEC_CUPY_SECTOR_MEMORY_REFUSAL=off`` keeps the out-of-memory of before.

        Nothing is refused that could have worked: the count is a lower limit of the step's own memory and the
        comparison is with the free bytes plus the pool's cached ones.  What it cannot catch is a peak that comes
        before it: the start of the first solve, where an atomic start holds a block of its own that is released
        before the filter allocates (6.3 GiB for 512 atoms of MgO, 16.8 for 256 of fcc Cu on one node), so the
        sizes this refusal names are what the subspace stage allows, not what the start of a run allows.
        """

        if dense_refusal_setting() == "off" or not states:
            return
        try:
            free, total = (int(value) for value in cp.cuda.runtime.memGetInfo())
            cached = int(cp.get_default_memory_pool().free_bytes())
        except Exception:  # noqa: BLE001 - a check that cannot read the device refuses nothing
            return
        item = np.dtype(np.float64).itemsize
        matrices = self._dense_stage_matrices()
        dense = int(matrices * states * states * item)
        most_sent, most_received = self._round_sizes(plan)
        tile = max(1, min(plan.own, exchange_bytes() // (8 * states))) * states
        buffers = int(
            (most_sent + most_received + plan.rows * max(plan.counts(0)[self.rank], 1) + tile) * item
        )
        available = free + cached
        giga = 1024.0**3
        share = int(getattr(columns, "nbytes", 0))
        # The same figures as a NOTE on every rank, whether or not the step fits: a run that is killed by a
        # time limit inside its first solve leaves no timing.json and no peak, and this line is then all there
        # is to say what the device held when the step began (the console of every rank keeps it).
        print(
            f"NOTE: dense stage of the shared basis on cuda:{self.device} (rank {self.rank} of {self.size}, "
            f"{self._rank_role()}): {states} states, {matrices:.3g} m x m matrices = {dense / giga:.2f} GiB "
            f"and {buffers / giga:.2f} GiB of round buffers against {free / giga:.2f} GiB free + "
            f"{cached / giga:.2f} GiB in the pool, this rank's basis share {share / giga:.2f} GiB of "
            f"{total / giga:.2f} GiB on the card",
            file=_stderr(),
            flush=True,
        )
        if dense + buffers <= available:
            return
        # Everything the device holds besides this rank's share of the basis and what is free.
        other = max(0, total - free - cached - share)
        room = total - other - buffers
        parts = [
            f"the first Rayleigh-Ritz step of this sector needs {dense / giga:.1f} GiB of {states} x {states} "
            f"matrices ({matrices:.3g} of them on this rank, {self._rank_role()}) and {buffers / giga:.1f} GiB "
            f"of round buffers on cuda:{self.device}, which has {free / giga:.1f} GiB free beside "
            f"{cached / giga:.1f} GiB in its pool, with {share / giga:.1f} GiB of this rank's share of the "
            f"basis already on it ({self.size} ranks share the sector)"
        ]
        if room > dense > 0 and share > 0:
            # The largest state count this rank count would hold: the basis share grows as m, these matrices
            # as m^2 (b x + a x^2 = room, x = m'/m).
            a, b = float(dense), float(share)
            factor = (-b + (b * b + 4.0 * a * room) ** 0.5) / (2.0 * a)
            parts.append(f"about {int(factor * states):,} states would fit on {self.size} ranks")
        if room - dense > 0 and share > 0:
            needed = -(-share * self.size // (room - dense))
            parts.append(
                f"{needed} ranks of this kind would hold this one (the share of the basis falls with the rank "
                "count, these matrices do not)"
            )
        else:
            ceiling = (max(0.0, float(room)) / (matrices * item)) ** 0.5
            parts.append(
                f"no rank count would hold it: the matrices of the subspace stage alone reach this device at "
                f"about {int(ceiling):,} states"
            )
        raise MemoryError(
            "; ".join(parts)
            + ".  Give the calculation more GPUs, or fewer states, or a coarser grid; "
            "PARSEC_CUPY_SECTOR_MEMORY_REFUSAL=off runs it into the out-of-memory of the step"
        )

    @staticmethod
    def _write_matrix(cp, target, matrix, order=None) -> None:
        """The root's ``matrix`` into ``target`` (Fortran-ordered), its columns in ``order`` where given.

        The gather of the columns is the write itself (``cupy.take`` into
        ``target``), value for value the fancy index that made an array of
        its own before.  A matrix that lies in ``target`` already is copied
        first, since a gather cannot read and write one array.
        """

        if not isinstance(matrix, cp.ndarray):
            matrix = cp.asarray(matrix, dtype=cp.float64)
        if order is None:
            if matrix.data.ptr != target.data.ptr:
                target[...] = matrix
            return
        index = order if isinstance(order, cp.ndarray) else cp.asarray(np.asarray(order, dtype=np.int64))
        if matrix.data.ptr == target.data.ptr:
            matrix = matrix.copy(order="F")
        cp.take(matrix, index, axis=1, out=target)

    def _coefficient_buffer(self, packed):
        """The ``m x m`` memory in which the coefficients are broadcast, or ``None`` for a buffer of its own.

        The second matrix of the summed pair under the block route
        (:func:`coefficient_buffer_policy`), which holds the whitened matrix
        of the root and nothing any rank reads after the eigensolve.
        """

        if shared_ritz_route(self.ritz_route) != "block" or coefficient_buffer_policy() != "pair":
            return None
        if packed is None or getattr(packed, "ndim", 0) != 3 or not packed.flags.c_contiguous:
            return None
        if packed.shape[0] < 2 or packed.shape[1] != packed.shape[2]:
            return None
        return packed[1]

    def _condition_helper(self) -> int | None:
        """The rank that estimates the condition number of the root's small solve meanwhile, or ``None``.

        The device solve starts with the condition number of the summed
        overlap, a symmetric spectrum on the root's device
        (:func:`_device_condition_number`) that is only compared with its
        limit and takes about as long as the eigensolve after it (cuSOLVER on
        an A100: 0.95 and 1.03 s at 8,204 states, 2.31 and 2.58 s at 11,670),
        while the other ranks wait.  The next rank estimates it meanwhile, on
        a copy of the overlap that the root sends it
        (:meth:`_condition_beside`): the same function on the same matrix,
        the same number, the audits in their order, the coefficients the
        same bit for bit.  ``PARSEC_CUPY_RITZ_CONDITION_HELPER=off``
        (:func:`distributed_state.condition_helper_policy`) keeps the
        estimate on the root, as before; a group of one rank has no helper.
        The helper holds the copy and the work of the estimate, about three
        ``m x m`` arrays, during the small solve.
        """

        if self.size < 2 or condition_helper_policy() == "off":
            return None
        return (self.owner + 1) % self.size

    def _eigh_helper(self) -> int | None:
        """The rank that solves the whitened eigenproblem of the root's small solve, or ``None`` (the root does).

        Under the block route the root's device held, at that eigensolve,
        its share of the basis, the summed pair, the Cholesky factor, the
        coefficients' buffer and the eigensolver's copy and work space (five
        ``m x m`` arrays: cuSOLVER's ``syevd`` takes four), while the
        condition helper held its spectrum's copy and work and every other
        rank only its pair and the buffer.  At 8,000 atoms of bulk diamond on
        16 A100 (16,006 states) the root then held 70.1 GiB of arrays, the
        helper 64.1 and the others 55.5.  The rank after the condition
        helper therefore solves it, in the memory of its own summed pair,
        which no rank but the root reads after the sum
        (:meth:`_solve_eigh_for_owner`): the whitened matrix goes to it and
        the eigenvectors come back, two ``m x m`` messages between ranks of
        one node where the ranks of a node are consecutive; the same
        ``syevd`` on the same values, so the coefficients are the same bit
        for bit (``PARSEC_MPI_SHARED_EIGH_HELPER=off`` keeps it on the root).
        A group of fewer than three ranks, a host solve and the other routes
        have none.
        """

        if (
            self.size < 3
            or shared_ritz_route(self.ritz_route) != "block"
            or not dense_solve_on_device()
            or eigh_helper_policy() == "off"
        ):
            return None
        helper = self._condition_helper()
        return (self.owner + (2 if helper is not None else 1)) % self.size

    def _own_overlap_estimate(self) -> bool:
        """Whether the condition helper estimates on its own summed overlap (block route, the eigh helper on)."""

        return shared_ritz_route(self.ritz_route) == "block" and eigh_helper_policy() == "on"

    def _eigh_beside(self, rank: int, asked: list):
        """The ``eigensolver`` of :func:`rayleigh_ritz.solve_whitened_ritz_on_device` for an eigensolve on ``rank``.

        Sends the order and the F-ordered whitened matrix, receives the
        eigenvalues (or the message of a failed eigensolve, raised here as
        the ``numpy.linalg.LinAlgError`` the root's own would have been) and
        then the eigenvectors into a new F-ordered array.  ``asked`` records
        that the rank was reached.
        """

        cp, _ = require_cupy()

        def solve(whitened):
            asked.append(True)
            states = int(whitened.shape[0])
            self.comm.send(states, dest=rank, tag=_EIGH_TAG)
            self._send_matrix(whitened, rank, tag=_EIGH_TAG)
            reply = self.comm.recv(source=rank, tag=_EIGH_TAG)
            if isinstance(reply, str):
                raise np.linalg.LinAlgError(reply)
            vectors = cp.empty((states, states), dtype=cp.float64, order="F")
            self._receive_into(vectors, rank, tag=_EIGH_TAG)
            return cp.asarray(reply, dtype=cp.float64), vectors

        return solve

    def _solve_eigh_for_owner(self, packed) -> None:
        """The eigh helper's part of :meth:`_eigh_beside`, in the memory of the second matrix of ``packed``."""

        import cupyx

        cp, _ = require_cupy()
        states = int(self.comm.recv(source=self.owner, tag=_EIGH_TAG))
        if not states:
            return
        target = packed[1] if packed.ndim == 3 and packed.flags.c_contiguous else None
        if target is None or target.shape != (states, states):
            target = cp.empty((states, states), dtype=cp.float64)
        # The root's F-ordered matrix, read F-ordered: the transpose of the C-ordered target.
        self._receive_into(target, self.owner, tag=_EIGH_TAG)
        matrix = target.T
        try:
            with cupyx.errstate(linalg="raise"):
                values, vectors = eigh_in_place(matrix)
            reply = cp.asnumpy(values)
        except np.linalg.LinAlgError as error:
            reply = str(error) or "the eigensolve of the whitened projection failed"
        self.comm.send(reply, dest=self.owner, tag=_EIGH_TAG)
        if not isinstance(reply, str):
            self._send_matrix(vectors, self.owner, tag=_EIGH_TAG)
        del target, matrix

    def _condition_beside(self, helper: int, asked: list):
        """The ``condition`` of :func:`rayleigh_ritz.solve_whitened_ritz_on_device` for an estimate on ``helper``.

        Given the symmetric overlap, complete on the root's device, it sends
        its order and the matrix to the helper and returns what waits for the
        number; a failed estimate comes back as its message and is raised
        here as the ``numpy.linalg.LinAlgError`` that the root's own estimate
        would have raised.  ``asked`` records that the helper was reached.
        Where the helper estimates on its own summed overlap
        (:meth:`_own_overlap_estimate`) the order alone is sent.
        """

        own = self._own_overlap_estimate()

        def start(overlap):
            asked.append(True)
            self.comm.send(int(overlap.shape[0]), dest=helper, tag=_CONDITION_TAG)
            if not own:
                self._send_matrix(overlap, helper)

            def wait():
                value = self.comm.recv(source=helper, tag=_CONDITION_TAG)
                if isinstance(value, str):
                    raise np.linalg.LinAlgError(value)
                return float(value)

            return wait

        return start

    def _estimate_condition_for_owner(self, packed=None) -> None:
        """The helper's part of :meth:`_condition_beside`: receive the overlap, estimate, send the number back.

        Where the helper estimates on its own summed overlap (:meth:`_own_overlap_estimate`), the first
        matrix of ``packed``, the sum that every rank holds, is made symmetric and estimated in its own
        memory: the root's symmetric overlap value for value, without a copy of it or of the spectrum's input.
        """

        states = int(self.comm.recv(source=self.owner, tag=_CONDITION_TAG))
        if not states:
            return
        # The root sends the overlap or not by the same rule (_condition_beside).
        own = self._own_overlap_estimate()
        if own:
            if packed is None or packed.ndim != 3 or packed.shape[1:] != (states, states) or not packed[0].flags.c_contiguous:
                raise RuntimeError("the condition helper of the block route estimates on its own summed pair")
            from .rayleigh_ritz import _mirror_lower_in_place

            overlap = _mirror_lower_in_place(packed[0])
        else:
            overlap = self._receive_matrix(states, self.owner)
        try:
            value = _device_condition_number(overlap, in_place=own)()
        except np.linalg.LinAlgError as error:
            value = str(error) or "the condition estimate of the overlap failed"
        del overlap
        self.comm.send(value, dest=self.owner, tag=_CONDITION_TAG)

    @staticmethod
    def _memory_of(matrix):
        """A C-contiguous view of the memory of a C- or F-contiguous device matrix (the transpose of an F one)."""

        if matrix.flags.c_contiguous:
            return matrix
        if matrix.flags.f_contiguous:
            return matrix.T
        raise ValueError("a contiguous matrix is needed")

    def _send_matrix(self, matrix, destination: int, tag: int = _CONDITION_TAG) -> None:
        """Send a contiguous device matrix to one rank (a device buffer, or staged through the host).

        A C-ordered matrix goes as it is; an F-ordered one (the eigh helper's messages) as its memory,
        which the receiver reads F-ordered again (:meth:`_receive_into`).  Others are copied C-ordered.
        """

        cp, _ = require_cupy()
        if tag == _EIGH_TAG:
            matrix = self._memory_of(matrix)
        else:
            matrix = cp.ascontiguousarray(matrix)
        self._sync()
        if self.transport == "cuda":
            self.comm.Send(matrix, dest=destination, tag=tag)
        else:
            self.comm.Send(np.ascontiguousarray(cp.asnumpy(matrix)), dest=destination, tag=tag)

    def _receive_into(self, buffer, source: int, tag: int) -> None:
        """Receive what :meth:`_send_matrix` of ``source`` sends into the memory of a contiguous device matrix."""

        cp, _ = require_cupy()
        memory = self._memory_of(buffer)
        if self.transport == "cuda":
            self._sync()
            self.comm.Recv(memory, source=source, tag=tag)
            return
        host = np.empty(memory.shape, dtype=np.float64)
        self.comm.Recv(host, source=source, tag=tag)
        memory.set(host)
        self._sync()

    def _receive_matrix(self, size: int, source: int):
        """The ``size x size`` matrix that :meth:`_send_matrix` of ``source`` sends, on this rank's device."""

        cp, _ = require_cupy()
        if self.transport == "cuda":
            buffer = (
                self._round_buffer(cp, "helper", size * size).reshape((size, size))
                if shared_ritz_route(self.ritz_route) == "block"
                else cp.empty((size, size), dtype=cp.float64)
            )
            self._sync()
            self.comm.Recv(buffer, source=source, tag=_CONDITION_TAG)
            return buffer
        host = np.empty((size, size), dtype=np.float64)
        self.comm.Recv(host, source=source, tag=_CONDITION_TAG)
        return cp.asarray(host)

    def _small_solve(self, packed, column_order=None):
        """The root solves; every rank gets the Ritz values and the coefficients.

        Returns ``(None, message, None)`` on every rank when the root's
        solve failed its stability audit.  With ``column_order`` the root
        broadcasts the columns of the coefficients in that order.

        Where the coefficients are broadcast in the memory of the pair's
        second matrix (:func:`coefficient_buffer_policy`, the default of the
        block route) the whitened projected Hamiltonian is returned as an
        empty array on every rank, the root included: its memory now holds
        the coefficients.
        """

        cp, _ = require_cupy()
        started = perf_counter()
        states = int(packed.shape[-1])
        status = None
        eigenvalues = coefficients = whitened = None
        on_device = dense_solve_on_device()
        symmetric = _condition_policy(on_device=True) != "svd"
        helper = self._condition_helper() if on_device and symmetric else None
        solver = self._eigh_helper() if on_device else None
        # The memory the coefficients are broadcast in: the pair's second matrix, or a buffer of its own.
        buffer = self._coefficient_buffer(packed)
        if self.rank == self.owner:
            asked, solved = [], []
            try:
                if on_device:
                    eigenvalues, coefficients, whitened = solve_whitened_ritz_on_device(
                        packed[0],
                        packed[1],
                        # The block route has no further use for the summed pair (see _ritz_one_block); the
                        # whitened matrix that is returned is then the second array of the pair, which the
                        # next Ritz step overwrites.
                        overwrite_grams=shared_ritz_route(self.ritz_route) == "block",
                        condition=(
                            None
                            if not symmetric
                            else _device_condition_number
                            if helper is None
                            else self._condition_beside(helper, asked)
                        ),
                        eigensolver=None if solver is None else self._eigh_beside(solver, solved),
                    )
                    eigenvalues = cp.asnumpy(eigenvalues)
                else:
                    eigenvalues, coefficients, whitened = solve_whitened_ritz(
                        cp.asnumpy(packed[0]), cp.asnumpy(packed[1])
                    )
            except GeneralizedRitzStabilityError as error:
                status = str(error) or "generalized Ritz stability audit failed"
            finally:
                if helper is not None and not asked:
                    # The helper waits for an overlap that this solve never reached.
                    self.comm.send(0, dest=helper, tag=_CONDITION_TAG)
                if solver is not None and not solved:
                    # So does the eigh helper for a whitened matrix.
                    self.comm.send(0, dest=solver, tag=_EIGH_TAG)
            if status is None and column_order is not None and buffer is None:
                order = np.asarray(column_order, dtype=np.int64)
                coefficients = coefficients[:, cp.asarray(order) if isinstance(coefficients, cp.ndarray) else order]
        elif self.rank == helper:
            self._estimate_condition_for_owner(packed)
        elif self.rank == solver:
            self._solve_eigh_for_owner(packed)
        status = self.comm.bcast(status, root=self.owner)
        if status is not None:
            self.seconds["dense"] += perf_counter() - started
            return None, status, None
        eigenvalues = self.comm.bcast(
            None if eigenvalues is None else np.asarray(eigenvalues, dtype=np.float64), root=self.owner
        )
        coefficients = self._broadcast_matrix(
            coefficients, states, into=buffer, order=None if buffer is None else column_order
        )
        if self.rank != self.owner or buffer is not None:
            # The coefficients took the memory of the root's whitened matrix (see _coefficient_buffer).
            whitened = np.zeros((0, 0), dtype=np.float64)
        self.seconds["dense"] += perf_counter() - started
        return eigenvalues, coefficients, whitened

    def _round_width(self, rows: int) -> int:
        """Columns per rank and round for buffers of at most :func:`exchange_bytes`."""

        return max(1, exchange_bytes() // (8 * max(int(rows), 1)))

    def _specs(self, send, send_counts, receive, receive_counts):
        def offsets(counts):
            return np.concatenate(([0], np.cumsum(counts[:-1]))).astype(np.int64)

        send_counts = np.asarray(send_counts, dtype=np.int64)
        receive_counts = np.asarray(receive_counts, dtype=np.int64)
        send_spec = [send, (send_counts, offsets(send_counts))]
        receive_spec = [receive, (receive_counts, offsets(receive_counts))]
        if self._mpi is not None:
            send_spec.append(self._mpi.DOUBLE)
            receive_spec.append(self._mpi.DOUBLE)
        self.exchanged_bytes += 8 * int(send_counts.sum())
        return send_spec, receive_spec

    def _exchange(self, send, send_counts, receive, receive_counts) -> None:
        """One ``Alltoallv`` of float64 buffers (device arrays, or staged through the host)."""

        cp, _ = require_cupy()
        self._sync()
        if self.transport == "cuda":
            send_spec, receive_spec = self._specs(send, send_counts, receive, receive_counts)
            self.comm.Alltoallv(send_spec, receive_spec)
            return
        host_send = np.ascontiguousarray(cp.asnumpy(send))
        host_receive = np.empty(int(receive.size), dtype=np.float64)
        send_spec, receive_spec = self._specs(host_send, send_counts, host_receive, receive_counts)
        self.comm.Alltoallv(send_spec, receive_spec)
        receive.set(host_receive)

    def to_rows(self, local, layout, rows: int):
        """This rank's row block (``rows_rank x m``, Fortran order) of the basis whose columns ranks hold."""

        cp, _ = require_cupy()
        plan = _RowExchange(self, layout, rows, self._round_width(rows))
        result = cp.empty((plan.own, layout.columns), dtype=cp.float64, order="F")
        for step in range(plan.rounds):
            send, send_counts, receive, receive_counts = plan.pack_columns(cp, local, step)
            self._exchange(send, send_counts, receive, receive_counts)
            plan.unpack_rows(receive, step, result)
            del send, receive
        self._sync()
        return result

    def to_columns(self, row_block, layout, rows: int, target=None):
        """The local columns (``rows x w_rank``, Fortran order) of a basis whose row blocks ranks hold."""

        cp, _ = require_cupy()
        plan = _RowExchange(self, layout, rows, self._round_width(rows))
        mine = layout.widths[self.rank]
        if target is None or tuple(target.shape) != (rows, mine) or not target.flags.f_contiguous:
            target = cp.empty((rows, mine), dtype=cp.float64, order="F")
        for step in range(plan.rounds):
            send, send_counts, receive, receive_counts = plan.pack_rows(cp, row_block, step)
            self._exchange(send, send_counts, receive, receive_counts)
            plan.unpack_columns(receive, step, target)
            del send, receive
        self._sync()
        return target


def attach_shared_group(operator, comm, *, ritz_route: str = "rows", round_buffers: dict | None = None) -> MPIShardGroup:
    """Give ``operator`` (this rank's replica of the shared sector) its group of ranks.

    ``ritz_route`` is the Ritz step of the group where ``PARSEC_MPI_SHARED_RITZ``
    names none (:func:`shared_ritz_route`).  ``round_buffers``: a dict that the
    groups of several sectors solved one after another on this rank's device
    share for their round buffers (one set instead of one per sector); ``None``
    gives the group its own.
    """

    group = MPIShardGroup(comm, operator, ritz_route=ritz_route, round_buffers=round_buffers)
    operator._mpi_shared_group = group
    return group


__all__ = [
    "MPIShardGroup",
    "SharedBasis",
    "attach_shared_group",
    "coefficient_buffer_policy",
    "dense_refusal_setting",
    "exchange_bytes",
    "row_edges",
    "set_failure_handler",
    "shared_ritz_route",
    "shared_transport",
]
