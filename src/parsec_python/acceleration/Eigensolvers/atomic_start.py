"""The pseudo-atomic first subspace on the device (``PARSEC_ATOMIC_START``).

:mod:`parsec_python.Eigensolvers.atomic_start` says what the start is and builds the host block ``B`` of the
pseudo-atomic orbitals of an operator's rows (a symmetry sector or the full grid).  Here the start is formed where
the operator lives.  The block of a cluster or of a bulk cell of the default routines is built on the device
(:class:`DeviceOrbitalBuilder`); other grids take the host block.  ``S = B^T B`` and ``B^T H B`` are formed from
``B^T`` times dense chunks of ``B`` and of ``H B`` (a few narrow blocks beside the sparse one), the
small problem is solved on the device, and the start columns ``B C`` are written into the trial basis chunk by
chunk.  Nothing grid-sized and as wide as the basis is allocated beside it.

Every step runs from one compiled module (:data:`_KERNEL_SOURCE`), the stable sort of the library, cuBLAS and the
symmetric eigensolver: a first run compiles one module for the start instead of a kernel for every array
operation (about eighty, 13-16 s on an A100 with an empty kernel cache).  Every sum runs in a fixed order, so that a
run repeats to the bit.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np

from parsec_python.Eigensolvers.atomic_start import (
    ATOMIC_START_SWITCH,
    OVERLAP_CUTOFF,
    RANDOM_SHARE,
    VANISHING_NORM,
    atomic_start_requested,
    atomic_start_setting,
    open_shell,
)

from ..backends.cupy import require_cupy

# The bytes the dense chunks of the Ritz step may take on the device (two arrays of ``rows x chunk``).
_CHUNK_BYTES = 1 << 30
_MIN_CHUNK = 16
_MAX_CHUNK = 512
# A sector is built where its share of the grid times the functions of all the atoms reaches this share of its states.
_EXPECTED_SHARE = 0.8
# The candidate points (atoms x box offsets) of one launch of the device build.
_BUILD_POINTS = 1 << 23
# The threads of a block of the module's kernels (the block scans take eight warps).
_THREADS = 256
_MAX_BLOCKS = 65535 * 8


def _chunk_width(rows: int, columns: int, itemsize: int = 8, budget: int = _CHUNK_BYTES) -> int:
    width = int(budget) // max(2 * int(rows) * int(itemsize), 1)
    return int(max(_MIN_CHUNK, min(_MAX_CHUNK, width, max(int(columns), 1))))


CHUNK_BYTES_SWITCH = "PARSEC_ATOMIC_START_CHUNK_BYTES"
#: The bytes left free beside the arrays of the start (the pool's rounding, the small matrices of its Ritz step and
#: what a stage of the solve holds while the chunks live).
_BUDGET_MARGIN = 1 << 30
#: The bytes a start may take whatever the basis it replaces: a peak that rises by less than this is within the
#: noise of the pool (and of the chunks a release leaves it), and the trial basis of a small solve is smaller than
#: one chunk of its own Ritz step.
_BUDGET_FLOOR = 1 << 30
#: The dense arrays of one chunk of the Ritz step that live at once (the chunk of ``B``, the chunk of ``H B`` and
#: its C-ordered copy; :func:`_ritz_chunks`).
_CHUNK_ARRAYS = 3


def start_budget(cp: Any, rows: int, columns: int) -> int:
    """The bytes the pseudo-atomic start may take on this device: no more than the trial basis the first solve is
    about to allocate there (``rows x columns`` in FP64, which the later SCF holds as well, and never less than
    :data:`_BUDGET_FLOOR`), and no more than the device has free beside :data:`_BUDGET_MARGIN` (:func:`budget_margin`,
    which ``PARSEC_ATOMIC_START_BUDGET_MARGIN`` may raise to measure the refusal on a cell that does fit).

    The arrays of the start live before the basis is allocated and are released before the filter allocates, so a
    start inside this budget cannot raise the peak of the run.  A device that cannot hold the smallest sensible
    chunk of the Ritz step beside the block of the orbitals keeps the random start, counted and printed
    (`atomic starts without room on the device`): the 500-atom copper cell of the hard comparison asked for 36 GiB
    above its own peak before this bound.
    """

    basis = max(int(rows) * int(columns) * 8, _BUDGET_FLOOR)
    try:
        free, _total = cp.cuda.Device().mem_info
    except Exception:  # noqa: BLE001 - the budget of the basis alone then
        return basis
    return int(max(min(basis, int(free) - budget_margin()), 0))


#: The bytes the BUILD of a block takes per generated entry, over-estimated on purpose: the keys (8) and the values
#: (8), the permutation of the sort (8) and the double buffer of the library's radix sort (24, measured as 32 bytes
#: an entry over the three arrays of ``cupy.argsort`` in the census of the 500-atom copper cell), and the unique keys
#: and values it writes (16).  A guard that over-estimates costs a run its start; one that under-estimates costs a
#: large run its SCF, so this is rounded up (48 bytes measured at the peak, 64 counted).
_BUILD_BYTES_PER_ENTRY = 64


def build_workspace_bytes(entries: int) -> int:
    """The bytes the build of a block of ``entries`` generated entries takes at its peak
    (:data:`_BUILD_BYTES_PER_ENTRY`): the sort of :func:`_unique_entries`, which sums the repeated entries of a key
    (images of an atom, partners of a sector row) while the block is formed, and the arrays it sorts."""

    return int(entries) * _BUILD_BYTES_PER_ENTRY


def build_budget(cp: Any) -> int:
    """The bytes the build of a block may take on this device: what it has free beside :func:`budget_margin`.

    The build's workspace is NOT bounded by the trial basis as the arrays the start keeps are
    (:func:`start_budget`): it lives and dies before the basis is allocated, so it cannot stand beside it, and on a
    cell whose block is large it is several times the basis share of a rank - bounding it by the basis would refuse
    the start on exactly the cells that gain most from it (the 500-atom copper cell: six SCF steps and 21.4 %).
    What it must not do is exceed the device, which is what this bounds: an unbudgeted allocation of twice the
    block's own size, on the path a default puts every large run on, is a crash and not an accounting matter.  The
    measured peak it adds to such a run (8.27 GiB of 79.25 on that cell) is the cost of the start today; the
    workspace in buckets of the key (backlog M22 (e)) removes it and this guard's conservatism with it.
    """

    try:
        free, _total = cp.cuda.Device().mem_info
    except Exception:  # noqa: BLE001 - nothing to bound it by then
        return 1 << 62
    return int(max(int(free) - budget_margin(), 0))


def staged_bytes(staged: Any, wanted: int) -> int:
    """The bytes a start staged on the host puts on the device when its sector asks for it: the row form (8 bytes of
    value and 4 of index a nonzero, and its row pointers), the coefficients of the ``wanted`` columns and their Ritz
    values (:meth:`_StagedStart.start`)."""

    nonzeros = int(np.asarray(staged.data).size)
    pointers = int(np.asarray(staged.indptr).size) * 8
    coefficients = int(np.asarray(staged.coefficients).shape[0]) * int(wanted) * 8
    return nonzeros * 12 + pointers + coefficients + int(wanted) * 8


def staged_fits(cp: Any, staged: Any, rows: int, columns: int, wanted: int) -> tuple[bool, int, int]:
    """Whether a staged start fits the budget of the solve that asks for it, with the bytes and the budget.

    The start a sector takes from the gate's staging was weighed when it was FORMED, against the basis of the first
    solve and a device that was nearly empty.  A growth of that solve takes it again
    (``allow_atomic_regrow``), by which time the basis is larger and the device fuller, and what the staged start
    leaves resident - ``nnz x 12`` bytes, 2.7 GiB on a 22^3 diamond cell - lives while the grown basis is
    allocated.  Before 2026-12-08 nothing weighed that: an :class:`OutOfMemoryError` around the materialisation
    turned the start's OWN failure into the random start, but a grown basis that failed BECAUSE of those resident
    arrays failed as an ordinary out-of-memory of the solve, with no refusal and no reason printed - a failure
    indistinguishable from a genuine capacity limit, on the path that the gate's default makes the usual one.  So
    the staged start is weighed too, against the basis of its own solve (:func:`start_budget`), and the
    out-of-memory catch stays underneath as the floor for what the arithmetic misses.
    """

    budget = start_budget(cp, int(rows), int(columns))
    need = staged_bytes(staged, int(wanted))
    return need <= budget, need, budget


MARGIN_SWITCH = "PARSEC_ATOMIC_START_BUDGET_MARGIN"


def budget_margin() -> int:
    """The bytes :func:`start_budget` leaves free beside the start: :data:`_BUDGET_MARGIN` (1 GiB), or the number
    ``PARSEC_ATOMIC_START_BUDGET_MARGIN`` names.

    A diagnostic as much as a knob: a margin larger than the device leaves no budget, so the route takes its random
    start and prints the reason, which is how the refusal is measured on a cell that does fit.  An unreadable or
    negative value is an error.
    """

    import os

    named = os.environ.get(MARGIN_SWITCH, "").strip().lower()
    if not named or named == "auto":
        return _BUDGET_MARGIN
    try:
        asked = float(named)
    except ValueError:
        asked = -1.0
    if not np.isfinite(asked) or asked < 0.0:
        raise ValueError(f"{MARGIN_SWITCH} must be auto or a number of bytes that is not negative, not {named!r}")
    return int(asked)


def chunk_budget(cp: Any, budget: int, block_bytes: int, rows: int) -> int | None:
    """The bytes for one dense chunk of the Ritz step inside ``budget`` beside a block of ``block_bytes``
    (:data:`_CHUNK_ARRAYS` of them live at once), at most what :func:`_ritz_chunk_bytes` allows; ``None`` where not
    even :data:`_MIN_CHUNK` columns fit, so that the start is not taken."""

    left = int(budget) - int(block_bytes)
    smallest = _CHUNK_ARRAYS * int(rows) * _MIN_CHUNK * 8
    if left < smallest:
        return None
    # (_chunk_width counts two arrays of its budget; give it the bytes of two of the three that live)
    return int(min(_ritz_chunk_bytes(cp), 2 * left // _CHUNK_ARRAYS))


def _ritz_chunk_bytes(cp: Any) -> int:
    """The bytes of one dense chunk of the Ritz step of the start: :data:`_CHUNK_BYTES` (1 GiB) under
    ``PARSEC_ATOMIC_START_CHUNK_BYTES=auto`` and where the switch is unset, the bytes it names, or - under its
    ``free`` - an eighth of the free device memory from 1 to 4 GiB, which is what the sector starts of one process
    used before 2026-12-07.  ``auto`` is the default here as for the other switches of the start, and it is the
    reproducible one of the two rules: ``free`` reads what the device happens to have free at that moment, so two
    runs of one cell on one machine need not take the same width.

    Two or three chunks of ``rows x width`` live at once, so they are the largest transient of a start on a big
    cell: 4 GiB each at the free-memory rule, 1 GiB under the default.  The rule mattered: on the C1 diamond cell
    of 4,096 atoms the start's transients grew the pool to 26.29 GiB (its own printed line) and the run peaked
    3.0 GiB above the same cell without a start although every block was given back (the pool's total fell to
    6.37 GiB before the basis was allocated), so the arena the start leaves behind is what the later stages pay for.
    An unreadable or non-positive value is an error.
    """

    import os

    named = os.environ.get(CHUNK_BYTES_SWITCH, "").strip().lower()
    if not named or named == "auto":
        return _CHUNK_BYTES
    if named == "free":
        try:
            free, _total = cp.cuda.Device().mem_info
        except Exception:  # noqa: BLE001
            return _CHUNK_BYTES
        return int(min(max(free // 8, _CHUNK_BYTES), 4 * _CHUNK_BYTES))
    try:
        asked = float(named)
    except ValueError:
        asked = -1.0
    if not np.isfinite(asked) or asked < 1.0:
        raise ValueError(
            f"{CHUNK_BYTES_SWITCH} must be auto, free or a positive number of bytes, not {named!r}")
    return int(asked)


_KERNEL_SOURCE = r"""
#define ATOMIC_THREADS 256

// The position of a flagged thread among the flagged threads of its block, in thread order, and their count
// (warp ballots: exact, the same on every call).  Every thread of the block calls it once.
__device__ __forceinline__ int atomic_block_prefix(const int flag, int* total)
{
    __shared__ int warp_totals[ATOMIC_THREADS / 32];
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned ballot = __ballot_sync(0xffffffffu, flag != 0);
    const int before = __popc(ballot & ((1u << lane) - 1u));
    if (lane == 0) warp_totals[warp] = __popc(ballot);
    __syncthreads();
    int offset = 0, sum = 0;
    for (unsigned w = 0; w < ATOMIC_THREADS / 32; ++w) {
        if (w < warp) offset += warp_totals[w];
        sum += warp_totals[w];
    }
    *total = sum;
    return offset + before;
}

// The real harmonics of V_ion.ionic_potential.real_spherical_harmonics (same order and constants), l = 0 to 3.
__device__ __forceinline__ double atomic_harmonic(const int l, const int m, const double x, const double y,
                                                  const double z)
{
    if (l == 0) return 0.28209479177387814;
    if (l == 1) {
        const double c = 0.4886025119029199;
        return m == 0 ? c * x : (m == 1 ? c * y : c * z);
    }
    if (l == 2) {
        const double c = 1.0925484305920792;
        switch (m) {
            case 0: return c * x * y;
            case 1: return c * y * z;
            case 2: return c * x * z;
            case 3: return 0.31539156525252005 * (3.0 * z * z - 1.0);
            default: return 0.5 * c * (x * x - y * y);
        }
    }
    switch (m) {
        case 0: return 0.5900435899266435 * y * (3.0 * x * x - y * y);
        case 1: return 2.890611442640554 * x * y * z;
        case 2: return 0.4570457994644658 * y * (5.0 * z * z - 1.0);
        case 3: return 0.3731763325901154 * z * (5.0 * z * z - 3.0);
        case 4: return 0.4570457994644658 * x * (5.0 * z * z - 1.0);
        case 5: return 1.445305721320277 * z * (x * x - y * y);
        default: return 0.5900435899266435 * x * (x * x - 3.0 * y * y);
    }
}

// numpy.interp(d, radii, table, right=0)
__device__ __forceinline__ double atomic_interp(const double d, const double* radii, const double* table,
                                                const long long n)
{
    if (d > radii[n - 1]) return 0.0;
    if (d <= radii[0]) return table[0];
    long long lo = 0, hi = n - 1;
    while (hi - lo > 1) {
        const long long mid = (lo + hi) >> 1;
        if (radii[mid] <= d) lo = mid; else hi = mid;
    }
    const double slope = (table[hi] - table[lo]) / (radii[hi] - radii[lo]);
    return slope * (d - radii[lo]) + table[lo];
}

// The rows of a sector on the full grid: sector_map[p] = sector_of_wedge[full_to_wedge[p]] (-1 outside the sector),
// weights[p] = phases[p] * scale_of_wedge[full_to_wedge[p]].
extern "C" __global__ void atomic_sector_rows(
    const long long* full_to_wedge, const long long* sector_of_wedge, const double* phases,
    const double* scale_of_wedge, const long long n, long long* sector_map, double* weights)
{
    for (long long p = blockIdx.x * (long long)blockDim.x + threadIdx.x; p < n;
         p += (long long)gridDim.x * blockDim.x) {
        const long long w = full_to_wedge[p];
        sector_map[p] = sector_of_wedge[w];
        weights[p] = phases[p] * scale_of_wedge[w];
    }
}

// The points of the boxes of a batch of atoms (candidate = atom * box_size + offset) within the radius of a channel,
// on the grid and in the sector.  mode 0: the count of each block; mode 1: the 2l + 1 entries of each point at
// entry_base + (block_offsets[block] + position) * (2l + 1), key (column * size + row), value R_l(d) sqrt(dV) w Y_lm.
extern "C" __global__ void atomic_candidates(
    const int mode,
    const long long* bases, const double* centres, const long long* column_base, const long long atoms,
    const int* box, const long long box_size,
    const double* geometry, const long long* layout,
    const long long* lookup, const long long* sector_map, const double* weights, const int sectored,
    const double radius, const double* radii, const double* table, const long long radial_size,
    const double sqrt_dv, const int l, const long long size,
    int* block_counts, const long long* block_offsets, const long long entry_base,
    long long* keys, double* values)
{
    // geometry: the step vectors (row i = step i) and the shift; layout: the counts, index_min, cluster flag
    const long long candidate = (long long)blockIdx.x * ATOMIC_THREADS + threadIdx.x;
    long long row = -1;
    long long atom = 0;
    double weight = 1.0, rx = 0.0, ry = 0.0, rz = 0.0, d = 0.0;
    if (candidate < atoms * box_size) {
        atom = candidate / box_size;
        const long long offset = candidate - atom * box_size;
        long long integer[3];
        double shifted[3];
        for (int i = 0; i < 3; ++i) {
            integer[i] = bases[3 * atom + i] + (long long)box[3 * offset + i];
            shifted[i] = (double)integer[i] + geometry[9 + i];
        }
        rx = shifted[0] * geometry[0] + shifted[1] * geometry[3] + shifted[2] * geometry[6] - centres[3 * atom];
        ry = shifted[0] * geometry[1] + shifted[1] * geometry[4] + shifted[2] * geometry[7] - centres[3 * atom + 1];
        rz = shifted[0] * geometry[2] + shifted[1] * geometry[5] + shifted[2] * geometry[8] - centres[3 * atom + 2];
        d = sqrt(rx * rx + ry * ry + rz * rz);
        if (d <= radius) {
            long long local[3];
            bool inside = true;
            for (int i = 0; i < 3; ++i) {
                const long long count = layout[i];
                if (layout[6]) {
                    local[i] = integer[i] - layout[3 + i];
                    inside = inside && local[i] >= 0 && local[i] < count;
                } else {
                    local[i] = ((integer[i] % count) + count) % count;
                }
            }
            if (inside) {
                const long long full = lookup[(local[0] * layout[1] + local[1]) * layout[2] + local[2]];
                if (full >= 0) {
                    if (sectored) {
                        const long long s = sector_map[full];
                        if (s >= 0) {
                            row = s;
                            weight = weights[full];
                        }
                    } else {
                        row = full;
                    }
                }
            }
        }
    }
    int count;
    const int position = atomic_block_prefix(row >= 0, &count);
    if (mode == 0) {
        if (threadIdx.x == 0) block_counts[blockIdx.x] = count;
        return;
    }
    if (row < 0) return;
    const int width = 2 * l + 1;
    const long long entry = entry_base + (block_offsets[blockIdx.x] + position) * (long long)width;
    const double radial = atomic_interp(d, radii, table, radial_size) * sqrt_dv * weight;
    const double safe = d > 0.0 ? d : 1.0;
    const double x = d > 0.0 ? rx / safe : 0.0;
    const double y = d > 0.0 ? ry / safe : 0.0;
    const double z = d > 0.0 ? rz / safe : 0.0;
    for (int m = 0; m < width; ++m) {
        keys[entry + m] = (column_base[atom] + m) * size + row;
        values[entry + m] = radial * atomic_harmonic(l, m, x, y, z);
    }
}

// The runs of equal keys of keys[order[i]] (sorted).  mode 0: the runs that start in each block; mode 1: the key of
// each run and the sum of its values in their order at block_offsets[block] + position.
extern "C" __global__ void atomic_runs(
    const int mode, const long long* order, const long long* keys, const double* values, const long long n,
    int* block_counts, const long long* block_offsets, long long* unique_keys, double* unique_values)
{
    const long long i = (long long)blockIdx.x * ATOMIC_THREADS + threadIdx.x;
    int head = 0;
    long long key = 0;
    if (i < n) {
        key = keys[order[i]];
        head = (i == 0) || (keys[order[i - 1]] != key);
    }
    int count;
    const int position = atomic_block_prefix(head, &count);
    if (mode == 0) {
        if (threadIdx.x == 0) block_counts[blockIdx.x] = count;
        return;
    }
    if (!head) return;
    double sum = 0.0;
    for (long long j = i; j < n && keys[order[j]] == key; ++j) sum += values[order[j]];
    const long long target = block_offsets[blockIdx.x] + position;
    unique_keys[target] = key;
    unique_values[target] = sum;
}

// The CSR pointer and indices of sorted unique keys (segment = key / divisor, index = key % divisor).
extern "C" __global__ void atomic_pointers(
    const long long* keys, const long long n, const long long divisor, const long long segments,
    long long* pointer, int* indices)
{
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i <= n;
         i += (long long)gridDim.x * blockDim.x) {
        const long long here = i < n ? keys[i] / divisor : segments;
        const long long before = i == 0 ? -1 : keys[i - 1] / divisor;
        for (long long s = before + 1; s <= here; ++s) pointer[s] = i;
        if (i < n) indices[i] = (int)(keys[i] - (keys[i] / divisor) * divisor);
    }
}

// The 2-norm of each segment (one block each, a fixed order of the sums).
extern "C" __global__ void atomic_segment_norms(
    const long long* pointer, const double* data, double* norms)
{
    __shared__ double part[ATOMIC_THREADS];
    const long long s = blockIdx.x;
    double sum = 0.0;
    for (long long k = pointer[s] + threadIdx.x; k < pointer[s + 1]; k += ATOMIC_THREADS) sum += data[k] * data[k];
    part[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = ATOMIC_THREADS / 2; stride > 0; stride >>= 1) {
        if ((int)threadIdx.x < stride) part[threadIdx.x] += part[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) norms[s] = sqrt(part[0]);
}

// The kept segments, scaled (one block each).
extern "C" __global__ void atomic_compact(
    const long long* source, const long long* pointer, const long long* new_pointer, const double* scales,
    const double* data, const int* indices, double* out_data, int* out_indices)
{
    const long long segment = blockIdx.x;
    const long long from = pointer[source[segment]];
    const long long to = new_pointer[segment];
    const long long length = new_pointer[segment + 1] - to;
    const double scale = scales[segment];
    for (long long k = threadIdx.x; k < length; k += ATOMIC_THREADS) {
        out_data[to + k] = data[from + k] * scale;
        out_indices[to + k] = indices[from + k];
    }
}

// The keys of the transpose: index * segments + segment (one block per segment).
extern "C" __global__ void atomic_transpose_keys(
    const long long* pointer, const int* indices, const long long segments, long long* keys)
{
    const long long segment = blockIdx.x;
    for (long long k = pointer[segment] + threadIdx.x; k < pointer[segment + 1]; k += ATOMIC_THREADS)
        keys[k] = (long long)indices[k] * segments + segment;
}

extern "C" __global__ void atomic_gather(
    const long long* order, const long long* keys, const double* data, const long long n, long long* out_keys,
    double* out_data)
{
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
         i += (long long)gridDim.x * blockDim.x) {
        out_keys[i] = keys[order[i]];
        out_data[i] = data[order[i]];
    }
}

// out[r, j] = sum_k data[k] * dense[indices[k], j] over the entries k of row row_first + r, in their order (the same
// bits on every call); dense and out by their strides.
extern "C" __global__ void csr_rows_dense(
    const long long* pointer, const int* indices, const double* data, const long long row_first,
    const long long rows, const long long columns,
    const double* dense, const long long dense_row, const long long dense_column,
    double* out, const long long out_row, const long long out_column)
{
    const long long total = rows * columns;
    for (long long item = blockIdx.x * (long long)blockDim.x + threadIdx.x; item < total;
         item += (long long)gridDim.x * blockDim.x) {
        const long long r = item / columns;
        const long long j = item - r * columns;
        const long long row = row_first + r;
        double sum = 0.0;
        for (long long k = pointer[row]; k < pointer[row + 1]; ++k)
            sum += data[k] * dense[(long long)indices[k] * dense_row + j * dense_column];
        out[r * out_row + j * out_column] = sum;
    }
}

// The rows first, first + 1, ... of a CSR matrix as the columns of a zeroed dense block (one block per row).
extern "C" __global__ void atomic_rows_to_dense(
    const long long* pointer, const int* indices, const double* data, const long long first, double* out,
    const long long out_row, const long long out_column)
{
    const long long row = first + blockIdx.x;
    for (long long k = pointer[row] + threadIdx.x; k < pointer[row + 1]; k += ATOMIC_THREADS)
        out[(long long)indices[k] * out_row + (long long)blockIdx.x * out_column] = data[k];
}

// out[i, j] = source[i, j] by their strides
extern "C" __global__ void atomic_copy(
    const double* source, const long long source_row, const long long source_column, const long long rows,
    const long long columns, double* out, const long long out_row, const long long out_column)
{
    const long long total = rows * columns;
    for (long long item = blockIdx.x * (long long)blockDim.x + threadIdx.x; item < total;
         item += (long long)gridDim.x * blockDim.x) {
        const long long i = item / columns;
        const long long j = item - i * columns;
        out[i * out_row + j * out_column] = source[i * source_row + j * source_column];
    }
}

// A square contiguous matrix a (a[i + n j] = A(i, j)): average 0 copies its lower triangle over the upper one,
// average 1 replaces both by their mean.
extern "C" __global__ void atomic_symmetrize(double* a, const long long n, const int average)
{
    const long long total = n * n;
    for (long long item = blockIdx.x * (long long)blockDim.x + threadIdx.x; item < total;
         item += (long long)gridDim.x * blockDim.x) {
        const long long j = item / n;
        const long long i = item - j * n;
        if (i <= j) continue;
        const double lower = a[i + n * j];
        if (average) {
            const double mean = 0.5 * (lower + a[j + n * i]);
            a[i + n * j] = mean;
            a[j + n * i] = mean;
        } else {
            a[j + n * i] = lower;
        }
    }
}

// out (rows x columns, Fortran order) = source[:, first + j] / roots[j], source by its strides
extern "C" __global__ void atomic_divide_columns(
    const double* source, const long long source_row, const long long source_column, const long long rows,
    const long long columns, const long long first, const double* roots, double* out)
{
    const long long total = rows * columns;
    for (long long item = blockIdx.x * (long long)blockDim.x + threadIdx.x; item < total;
         item += (long long)gridDim.x * blockDim.x) {
        const long long j = item / rows;
        const long long i = item - j * rows;
        out[item] = source[i * source_row + (first + j) * source_column] / roots[j];
    }
}

// A uniform number in [-1, 1) for (seed, column, row): a SplitMix64 hash of the three.
__device__ __forceinline__ double atomic_uniform(const unsigned long long seed, const long long column,
                                                 const long long row)
{
    unsigned long long z = seed * 0x9E3779B97F4A7C15ULL + (unsigned long long)column * 0xD1B54A32D192ED03ULL
        + (unsigned long long)row * 0x8CB92BA72F3D8DD7ULL + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return 2.0 * ((double)(z >> 11) * (1.0 / 9007199254740992.0)) - 1.0;
}

// The 2-norms of the random columns first, first + 1, ... (one block each, a fixed order of the sums).
extern "C" __global__ void atomic_noise_norms(
    const long long rows, const unsigned long long seed, const long long first, double* norms)
{
    __shared__ double part[ATOMIC_THREADS];
    const long long column = first + blockIdx.x;
    double sum = 0.0;
    for (long long i = threadIdx.x; i < rows; i += ATOMIC_THREADS) {
        const double r = atomic_uniform(seed, column, i);
        sum += r * r;
    }
    part[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = ATOMIC_THREADS / 2; stride > 0; stride >>= 1) {
        if ((int)threadIdx.x < stride) part[threadIdx.x] += part[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) norms[blockIdx.x] = sqrt(part[0]);
}

// target[i, j] = values[i, j] + share r_ij / |r_j| (values C-ordered, target by its strides)
extern "C" __global__ void atomic_write_start(
    const double* values, const long long rows, const long long columns, double* target, const long long target_row,
    const long long target_column, const unsigned long long seed, const long long first, const double* norms,
    const double share)
{
    const long long total = rows * columns;
    for (long long item = blockIdx.x * (long long)blockDim.x + threadIdx.x; item < total;
         item += (long long)gridDim.x * blockDim.x) {
        const long long i = item / columns;
        const long long j = item - i * columns;
        target[i * target_row + j * target_column] =
            values[item] + (share / norms[j]) * atomic_uniform(seed, first + j, i);
    }
}
"""
_MODULES: dict = {}


def _module(cp: Any):
    """The compiled module of :data:`_KERNEL_SOURCE` on the current device."""

    from ..backends.cupy_compile import compile_cupy_raw

    device = int(cp.cuda.Device().id)
    module = _MODULES.get(device)
    if module is None:
        module = cp.RawModule(code=_KERNEL_SOURCE)
        compile_cupy_raw(module)
        _MODULES[device] = module
    return module


def _launch(cp: Any, name: str, blocks: int, arguments: tuple) -> None:
    _module(cp).get_function(name)((int(max(blocks, 1)),), (_THREADS,), arguments)


def _grid(total: int) -> int:
    return int(max(1, min((int(total) + _THREADS - 1) // _THREADS, _MAX_BLOCKS)))


def _blocks(total: int) -> int:
    """One block per ``_THREADS`` items (the kernels that scan their block)."""

    return int(max(1, (int(total) + _THREADS - 1) // _THREADS))


def _strides(array: Any) -> tuple:
    return tuple(int(stride) // int(array.itemsize) for stride in array.strides)


@dataclass
class DeviceRows:
    """A CSR matrix of the device: ``indptr`` (int64), ``indices`` (int32, unique and ascending in each row),
    ``data`` (float64)."""

    data: Any
    indices: Any
    indptr: Any
    shape: tuple

    @property
    def nnz(self) -> int:
        return int(self.data.size)

    def get(self):
        """The matrix as a SciPy CSR matrix of the host."""

        import scipy.sparse as sp

        return sp.csr_matrix(
            (self.data.get(), self.indices.get(), self.indptr.get()), shape=tuple(int(size) for size in self.shape)
        )

    def copy_to(self, cp: Any, device: int) -> "DeviceRows":
        with cp.cuda.Device(int(device)):
            return DeviceRows(cp.asarray(self.data), cp.asarray(self.indices), cp.asarray(self.indptr), self.shape)


def csr_times_dense(cp: Any, matrix: Any, dense: Any, *, row_first: int = 0, out: Any = None):
    """``matrix[row_first:] @ dense`` (a CSR matrix of the device times a dense block) with a fixed order of the
    sums: every call gives the same bits.  Into ``out`` where given (any strides), else a new C-ordered array."""

    rows = int(matrix.shape[0]) - int(row_first)
    columns = int(dense.shape[1])
    if out is None:
        out = cp.empty((rows, columns), dtype=cp.float64)
    if rows <= 0 or columns == 0:
        return out
    if dense.dtype != cp.float64:
        dense = dense.astype(cp.float64)
    pointer = cp.ascontiguousarray(matrix.indptr, dtype=cp.int64)
    indices = cp.ascontiguousarray(matrix.indices, dtype=cp.int32)
    data = cp.ascontiguousarray(matrix.data, dtype=cp.float64)
    dense_row, dense_column = _strides(dense)
    out_row, out_column = _strides(out)
    _launch(cp, "csr_rows_dense", _grid(rows * columns), (
        pointer, indices, data, np.int64(row_first), np.int64(rows), np.int64(columns),
        dense, np.int64(dense_row), np.int64(dense_column), out, np.int64(out_row), np.int64(out_column),
    ))
    return out


def _c_ordered(cp: Any, array: Any):
    """A C-ordered float64 copy of a 2-D array (the array itself where it is one)."""

    if array.dtype != cp.float64:
        array = array.astype(cp.float64)
    if array.flags.c_contiguous:
        return array
    rows, columns = map(int, array.shape)
    out = cp.empty((rows, columns), dtype=cp.float64)
    _copy_into(cp, array, out)
    return out


def _peer_copy(cp: Any, array: Any, stream: Any) -> Any:
    """A copy of the contiguous device array ``array`` on the current device, made on ``stream`` (``cupy.asarray``
    keeps an array of another device where it is)."""

    order = "F" if array.flags.f_contiguous and not array.flags.c_contiguous else "C"
    moved = cp.empty(array.shape, dtype=array.dtype, order=order)
    if array.nbytes:
        moved.data.copy_from_device_async(array.data, array.nbytes, stream)
    return moved


def _copy_into(cp: Any, source: Any, target: Any) -> None:
    rows, columns = map(int, source.shape)
    if rows == 0 or columns == 0:
        return
    source_row, source_column = _strides(source)
    target_row, target_column = _strides(target)
    _launch(cp, "atomic_copy", _grid(rows * columns), (
        source, np.int64(source_row), np.int64(source_column), np.int64(rows), np.int64(columns),
        target, np.int64(target_row), np.int64(target_column),
    ))


def _rows_to_dense(cp: Any, matrix: DeviceRows, first: int, count: int, order: str = "C"):
    """The rows ``first:first + count`` of ``matrix`` as the columns of a dense block (``shape[1] x count``)."""

    out = cp.zeros((int(matrix.shape[1]), int(count)), dtype=cp.float64, order=order)
    out_row, out_column = _strides(out)
    _launch(cp, "atomic_rows_to_dense", int(count), (
        matrix.indptr, matrix.indices, matrix.data, np.int64(first), out, np.int64(out_row), np.int64(out_column),
    ))
    return out


#: The workspace of one pass of the transpose of a block, per nonzero of that pass: its input rows (8 bytes) and
#: its keys (8), the sort's permutation (8) and the double buffer of the library's radix sort (16), the sorted keys
#: (8), the gathered values (8) and the scatter's targets (8).
_TRANSPOSE_BYTES_PER_ENTRY = 64
#: The bytes one pass of the transpose may take where the device has the room.  A block of more nonzeros is transposed in several passes over its
#: rows, which is the same code on less data: the sort of ALL the nonzeros at once held 31 GiB beside the 9.3 GiB
#: block of a 500-atom copper cell and was the peak of that run (the memory census of 2026-12-07 named it), while a
#: block whose single pass fits this budget takes exactly the path of before.
_TRANSPOSE_WORKSPACE = 2 << 30
#: The least a pass may take, where a quarter of the free memory is less than that (about five million entries).
_TRANSPOSE_FLOOR = 256 << 20


def _transpose_workspace(cp: Any) -> int:
    """The bytes one pass of the transpose may take: :data:`_TRANSPOSE_WORKSPACE`, or a quarter of what the device
    has free where that is less, and never below :data:`_TRANSPOSE_FLOOR`.

    Ranks may read different numbers here and still agree to the bit: how a block is divided into passes does not
    enter its transpose (see :func:`_transposed_rows`), unlike the width of the Ritz step's chunks.
    """

    try:
        free = int(cp.cuda.Device().mem_info[0])
    except Exception:  # pragma: no cover - a device that does not say
        return _TRANSPOSE_WORKSPACE
    return max(min(_TRANSPOSE_WORKSPACE, free // 4), _TRANSPOSE_FLOOR)


def _transposed_rows_at_once(cp: Any, matrix: DeviceRows) -> DeviceRows:
    """The transpose of a CSR matrix of the device in one pass (the stable sort of the library, then the module)."""

    segments, columns = map(int, matrix.shape)
    count = matrix.nnz
    keys = cp.empty(count, dtype=cp.int64)
    if count:
        _launch(cp, "atomic_transpose_keys", segments, (matrix.indptr, matrix.indices, np.int64(segments), keys))
    order = cp.argsort(keys)
    sorted_keys = cp.empty(count, dtype=cp.int64)
    data = cp.empty(count, dtype=cp.float64)
    if count:
        _launch(cp, "atomic_gather", _grid(count), (order, keys, matrix.data, np.int64(count), sorted_keys, data))
    del order, keys
    pointer = cp.empty(columns + 1, dtype=cp.int64)
    indices = cp.empty(count, dtype=cp.int32)
    _launch(cp, "atomic_pointers", _grid(count + 1), (
        sorted_keys, np.int64(count), np.int64(segments), np.int64(columns), pointer, indices,
    ))
    return DeviceRows(data, indices, pointer, (columns, segments))


def _transposed_rows(cp: Any, matrix: DeviceRows, workspace: int | None = None) -> DeviceRows:
    """The transpose of a CSR matrix of the device, in as many passes over its rows as its workspace allows.

    The key of the sort is ``output row * segments + input row``
    (``atomic_transpose_keys``), so one pass over all the nonzeros orders them by output row and, inside a row, by
    input row.  Passing over **ascending ranges of the input's rows** and appending each pass's entries to the rows
    of the output gives the same order entry for entry - every key is unique, since a CSR holds one value per
    (row, column) - and therefore the same bytes, the same row pointers and the same sums in whatever reads them.
    The output's row pointers are counted from the input's column indices without a sort (one ``bincount`` of
    85 MB for ten million grid rows), and each pass only needs to know where its rows' entries continue, which a
    running cursor of the same size carries.

    A block whose single pass fits ``workspace`` (:func:`_transpose_workspace` where it is not named) takes
    :func:`_transposed_rows_at_once`, the path of before, so that small blocks are unchanged by construction.
    """

    segments, columns = map(int, matrix.shape)
    count = int(matrix.nnz)
    per_pass = max(1, int(_transpose_workspace(cp) if workspace is None else workspace) // _TRANSPOSE_BYTES_PER_ENTRY)
    if count <= per_pass or segments <= 1 or count == 0:
        return _transposed_rows_at_once(cp, matrix)
    indptr = cp.asnumpy(matrix.indptr)
    # the row pointers of the output from the counts of its rows (the input's column indices), without a sort
    counts = cp.bincount(matrix.indices, minlength=columns)
    pointer = cp.zeros(columns + 1, dtype=cp.int64)
    cp.cumsum(counts.astype(cp.int64), out=pointer[1:])
    del counts
    cursor = pointer[:-1].copy()
    data = cp.empty(count, dtype=cp.float64)
    indices = cp.empty(count, dtype=cp.int32)
    pass_pointer = cp.empty(columns + 1, dtype=cp.int64)
    first = 0
    while first < segments:
        last = first + 1
        while last < segments and int(indptr[last + 1] - indptr[first]) <= per_pass:
            last += 1
        start, stop = int(indptr[first]), int(indptr[last])
        held = stop - start
        if held > 0:
            # the input row of each of the pass's entries (rows without an entry repeat a bound of indptr, and
            # the search from the right names the row that holds the entry)
            held_rows = cp.searchsorted(
                matrix.indptr[first : last + 1], cp.arange(start, stop, dtype=cp.int64), side="right") - 1 + first
            keys = matrix.indices[start:stop].astype(cp.int64) * segments + held_rows
            del held_rows
            order = cp.argsort(keys)
            sorted_keys = keys[order]
            del keys
            pass_indices = cp.empty(held, dtype=cp.int32)
            _launch(cp, "atomic_pointers", _grid(held + 1), (
                sorted_keys, np.int64(held), np.int64(segments), np.int64(columns), pass_pointer, pass_indices,
            ))
            where = sorted_keys // segments
            del sorted_keys
            target = cursor[where] + (cp.arange(held, dtype=cp.int64) - pass_pointer[where])
            del where
            data[target] = matrix.data[start:stop][order]
            indices[target] = pass_indices
            del target, order, pass_indices
            cursor += cp.diff(pass_pointer)
        first = last
    del cursor, pass_pointer
    cp.get_default_memory_pool().free_all_blocks()
    return DeviceRows(data, indices, pointer, (columns, segments))


@dataclass
class DeviceAtomicStart:
    """The lowest Ritz pairs of an operator in the span of its pseudo-atomic orbitals, kept as ``B`` and ``C``.

    ``values`` (host, ascending) are the Ritz values of the ``count`` columns ``B C``; ``transposed`` is ``B^T``
    (a :class:`DeviceRows`, rows of unit norm), ``coefficients`` is ``C`` (``n x count``, ``C^T S C = I``).
    """

    values: np.ndarray
    transposed: Any
    coefficients: Any
    count: int
    seconds: float
    # device -> (B^T, C) on that device, where the devices of a group hold copies (group_atomic_start)
    device_copies: dict | None = None
    # device -> B as a CSR matrix of that device (the transpose of B^T), made at its first use
    by_rows: dict | None = None
    # the projector of a unit of irreducible representations on the rows of its sector (``irrep_projection`` of its
    # operator): the start's span is ``P B``, its columns ``P B C``
    projection: Any = None
    # the start of a sector whose functions give fewer pairs than its basis, beside the starts of the others: its
    # columns lead a basis of random columns (operator_atomic_start, chebff.run_chebff)
    partial: bool = False

    def columns(self, start: int, stop: int, device: int | None = None):
        """The start columns ``start:stop`` (``B C[:, start:stop]``, projected by :attr:`projection`), a C-ordered
        array of the device of the start, or of ``device`` where it holds a copy."""

        cp, _ = require_cupy()

        transposed, coefficients = self.transposed, self.coefficients
        key = int(cp.cuda.Device().id)
        if device is not None and self.device_copies and int(device) in self.device_copies:
            transposed, coefficients = self.device_copies[int(device)]
            key = int(device)
        if self.by_rows is None:
            self.by_rows = {}
        by_rows = self.by_rows.get(key)
        if by_rows is None:
            by_rows = self.by_rows[key] = _transposed_rows(cp, transposed)
            # (``B^T`` is not read again on this device: its bytes - as many as ``B`` itself, 9.3 GiB for a
            # 500-atom copper cell - go back before the first chunk of columns is formed)
            if device is not None and self.device_copies and int(device) in self.device_copies:
                self.device_copies[int(device)] = (None, coefficients)
            elif self.transposed is transposed:
                self.transposed = None
            del transposed
            cp.get_default_memory_pool().free_all_blocks()
        block = _c_ordered(cp, coefficients[:, int(start) : int(stop)])
        out = csr_times_dense(cp, by_rows, block)
        if self.projection is not None:
            self.projection.apply(out, filtered=False)
        return out

    def prepare_columns(self, device: int | None = None) -> None:
        """Build the row form of ``B`` on the device of the start (or of its copy) and drop ``B^T`` there, before
        the trial basis is allocated.

        :meth:`columns` does the same at its first call, but by then the basis is allocated and the two forms of the
        block - as many bytes each as the block - would live beside it: the peak of a 500-atom copper cell at the
        production tier rose by 36 GiB that way.  Called by the routes that allocate the basis after the start
        (:func:`atomic_basis`, the partial starts of ``run_chebff`` and :func:`.distributed_state.run_distributed_chebff`).
        """

        cp, _ = require_cupy()
        transposed = self.transposed
        key = int(cp.cuda.Device().id)
        if device is not None and self.device_copies and int(device) in self.device_copies:
            transposed, _coefficients = self.device_copies[int(device)]
            key = int(device)
        if transposed is None or (self.by_rows or {}).get(key) is not None:
            return
        if self.by_rows is None:
            self.by_rows = {}
        self.by_rows[key] = _transposed_rows(cp, transposed)
        if device is not None and self.device_copies and int(device) in self.device_copies:
            self.device_copies[int(device)] = (None, self.device_copies[int(device)][1])
        elif self.transposed is transposed:
            self.transposed = None
        del transposed
        cp.get_default_memory_pool().free_all_blocks()

    def release(self) -> None:
        """Drop the device arrays of the start (``B^T``, ``C`` and their copies) and give the device memory they and
        the chunks of :meth:`write_into` took back to the device, so that the trial basis's filter does not grow
        the memory pool around blocks it cannot reuse: a k07 sector of 521152 rows left 1.1 GiB of chunks of 128
        columns in the pool before its filter, and the first solve peaked 1.6 GiB above that of random vectors
        (A100).  The Ritz values stay."""

        cp, _ = require_cupy()
        devices = {int(self.coefficients.device.id)} if self.coefficients is not None else set()
        devices.update(int(device) for device in (self.device_copies or {}))
        devices.update(int(device) for device in (self.by_rows or {}))
        self.transposed = self.coefficients = None
        self.device_copies = self.by_rows = None
        for device in devices:
            with cp.cuda.Device(device):
                cp.cuda.get_current_stream().synchronize()
                cp.get_default_memory_pool().free_all_blocks()

    def write_into(self, target: Any, first: int, seed: int, share: float = RANDOM_SHARE) -> None:
        """Write the start columns ``first, first + 1, ...`` into ``target`` (``rows x width``, on its device).

        Each column is ``B C e_j + share * r_j / |r_j|`` with ``r_j`` uniform in ``[-1, 1)`` from a hash of ``seed``,
        the column and the row (``'atomic+random'``): the random stream of PARSEC, which the host draws at about the
        cost of a filter cycle, is not drawn.  ``B C`` is formed on the device of the start and copied where
        ``target`` lies elsewhere: on the current streams of both devices, which events order (the stream of the
        target waits for the columns, the stream of the start for the copy before the next chunk takes their memory;
        both are the non-blocking streams of the sector threads, which a copy on the legacy streams does not wait for).
        """

        cp, _ = require_cupy()
        width = int(target.shape[1])
        rows = int(target.shape[0])
        there = int(target.device.id)
        home = there if self.device_copies and there in self.device_copies else int(self.coefficients.device.id)
        step = _chunk_width(rows, max(width, 1))
        hashed = np.uint64(int(seed) & 0xFFFFFFFFFFFFFFFF)
        for offset in range(0, width, step):
            stop = min(offset + step, width)
            column = int(first) + offset
            with cp.cuda.Device(home):
                values = self.columns(column, int(first) + stop, home)
                if there != home:
                    home_stream = cp.cuda.get_current_stream()
                    formed = cp.cuda.Event(disable_timing=True)
                    formed.record(home_stream)
            with cp.cuda.Device(there):
                if there == home:
                    moved = values
                else:
                    # the copy on the stream of the target, after the columns are formed; the start's stream waits
                    # for it before the memory of the columns goes back to its pool
                    target_stream = cp.cuda.get_current_stream()
                    target_stream.wait_event(formed)
                    moved = _peer_copy(cp, values, target_stream)
                    copied = cp.cuda.Event(disable_timing=True)
                    copied.record(target_stream)
                    with cp.cuda.Device(home):
                        home_stream.wait_event(copied)
                norms = cp.empty(stop - offset, dtype=cp.float64)
                _launch(cp, "atomic_noise_norms", stop - offset, (np.int64(rows), hashed, np.int64(column), norms))
                view = target[:, offset:stop]
                target_row, target_column = _strides(view)
                _launch(cp, "atomic_write_start", _grid(rows * (stop - offset)), (
                    moved, np.int64(rows), np.int64(stop - offset), view, np.int64(target_row),
                    np.int64(target_column), hashed, np.int64(column), norms, np.float64(share),
                ))
                del moved, norms
            del values


def atomic_basis(group: Any, layout: Any, rows: int, start: DeviceAtomicStart, seed: int):
    """The trial basis of a first solve whose columns lie on several devices or MPI ranks, formed from the atomic
    start (:meth:`DeviceAtomicStart.write_into`) where the random draws would have been: a
    :class:`.distributed_state.DistributedBasis` for the devices of one process, a
    :class:`.mpi_shared_basis.SharedBasis` (the columns of this rank) for the ranks of a shared basis."""

    cp, _ = require_cupy()
    from .distributed_state import DistributedBasis, SectorDeviceGroup, _as_layout

    layout = _as_layout(layout)
    rows = int(rows)
    if isinstance(group, SectorDeviceGroup):
        # (the row form of the block first, so that its two forms do not live beside the basis)
        if start.device_copies:
            group.map(lambda _index, device: start.prepare_columns(int(device)))
        else:
            start.prepare_columns()
        tall, _piece = group._capacities(layout, group.row_edges(rows), sent=())
        blocks = []
        for device, width in zip(group.devices, layout.widths, strict=True):
            with cp.cuda.Device(device):
                blocks.append(group._block(cp, (rows, width), tall))
        def write(index, _device):
            for column, offset, count in layout.spans(index):
                start.write_into(blocks[index][:, offset : offset + count], column, seed)

        if start.device_copies:
            # every device writes its own columns from its copies of B^T and C
            group.map(write)
        else:
            for index in range(len(group.devices)):
                write(index, None)
        for device in group.devices:
            with cp.cuda.Device(device):
                cp.cuda.get_current_stream().synchronize()
        return DistributedBasis(group, blocks, layout)
    from .mpi_shared_basis import SharedBasis

    with cp.cuda.Device(group.device):
        start.prepare_columns()
        block = group.allocate_columns(rows, layout)
        for column, offset, count in layout.spans(group.rank):
            start.write_into(block[:, offset : offset + count], column, seed)
        cp.cuda.get_current_stream().synchronize()
    return SharedBasis(group, block, layout)


def _ritz_chunks(
    cp: Any, transposed: DeviceRows, operator: Any, offsets, step: int, overlap: Any, projected: Any,
    projection: Any = None,
):
    """The chunks ``offset:offset + step`` of the lower triangles of ``S = B^T B`` and ``B^T H B`` (written into
    ``overlap`` and ``projected``): ``B^T`` times a dense chunk of ``B`` and of ``H B``.

    For a unit of irreducible representations on the rows of its sector (its operator's ``irrep_projection``, ``P``)
    the span is ``P B``: ``S = B^T P B`` and ``B^T P H P B = B^T H P B`` (``P`` is an orthogonal projector that
    commutes with ``H``), from the projected chunks.  ``projection``: that projector where ``operator`` does not
    carry it (the replica of another device of a group, ``_group_ritz``); else the operator's own."""

    if projection is None:
        projection = getattr(operator, "irrep_projection", None)
    count = int(transposed.shape[0])
    for offset in offsets:
        stop = min(int(offset) + int(step), count)
        width = stop - int(offset)
        dense = _rows_to_dense(cp, transposed, int(offset), width, "C")
        if projection is not None:
            projection.apply(dense, filtered=False)
        csr_times_dense(cp, transposed, dense, row_first=int(offset), out=overlap[offset:, offset:stop])
        del dense
        dense = _rows_to_dense(cp, transposed, int(offset), width, "F")
        if projection is not None:
            projection.apply(dense, filtered=False)
        applied = operator @ dense
        del dense
        applied = _c_ordered(cp, applied)
        csr_times_dense(cp, transposed, applied, row_first=int(offset), out=projected[offset:, offset:stop])
        del applied


def _summed(comm: Any, value: int) -> int:
    """The sum of ``value`` over the ranks of ``comm``, through a one-element buffer: the communicator of a device
    thread of a nested group (``mpi_nested_basis._DeviceComm``) carries the buffer collectives alone."""

    send = np.array([int(value)], dtype=np.int64)
    received = np.empty(1, dtype=np.int64)
    comm.Allreduce(send, received)
    return int(received[0])


def shared_atomic_start(group: Any, operator: Any, wanted: int, decided=None) -> DeviceAtomicStart | None:
    """The atomic start of a basis that the MPI ranks of ``group`` share, one device each
    (:class:`.mpi_shared_basis.MPIShardGroup`, and the virtual ranks of a nested group, one device thread of every
    rank: :meth:`.mpi_nested_basis.NestedShardGroup.atomic_trial_basis`).

    ``decided`` is the gate's ``(found, staged)`` for this sector, already taken once for the whole rank by
    :func:`sector_start_decision`.  A caller whose virtual ranks are DEVICE THREADS of one rank must pass it,
    because the threads share one source object and :meth:`_SectorBlocks.gated` is taken once: see that
    function.  ``None`` (the default) takes the decision here, which is right for one rank per device.

    Every rank builds the block of the sector (each needs all of ``B`` for the columns it holds) and forms its share
    of the chunks of the lower triangles of ``S`` and ``B^T H B`` with its replica of the operator; a sum over the
    ranks gives every rank both, the owner solves the small problem and sends ``C`` and the Ritz values to the
    others, so that every rank takes the same window and cycles.  The ranks take the start only where every one of
    them could form its part (else every rank draws its random columns, as before).  Where the functions of the
    structure give fewer pairs than the basis asks for but at least
    :func:`~parsec_python.Eigensolvers.atomic_start.partial_columns` of them, the start is ``partial``: its columns
    lead the random columns of the basis, as on one device.  A sector of a point group whose gate decided for it
    (``PARSEC_ATOMIC_START_MPI_SECTORS``, :func:`gate_sector_starts` over the ranks) takes the Ritz pairs that the
    gate staged, as a sector on one device does, instead of forming a step of its own; a sector the gate refused
    keeps the random start.  Under ``auto`` the floor of
    ``PARSEC_ATOMIC_START_MIN_SIZE`` decides (the same rows and columns on every rank, hence one decision); the
    open-shell guard does not, because ``auto`` gives a source only to the one sector of the identity of a
    structure without a point group, which keeps no symmetry that a random start would break
    (:func:`attach_atomic_start`, :func:`_sector_open_shell_guarded`).  Returns the start, or ``None`` on every rank.
    """

    if not atomic_start_requested() or getattr(operator, "atomic_start_blocked", False):
        return None
    cp, _ = require_cupy()
    comm = group.comm
    rank, size, owner = int(group.rank), int(group.size), int(group.owner)
    started = time.perf_counter()
    rows = int(operator.shape[0])
    source = getattr(operator, "atomic_start", None)
    guarded = isinstance(source, _SectorBlocks) and atomic_start_setting() == "auto"
    regrow = bool(getattr(operator, "atomic_start_regrow", False))
    if isinstance(source, _SectorBlocks):
        # A sector of a point group whose gate decided for it (its levels checked with those of the other sectors,
        # over the ranks: PARSEC_ATOMIC_START_MPI_SECTORS): its staged Ritz pairs, as on one device.  The ranks of
        # this sector built the same block and staged the same pairs, so they take the same start.
        found, staged = (source.regrown() if regrow else source.gated()) if decided is None else decided
        if found:
            start = None
            # Weighed before it is materialised, and weighed COLLECTIVELY: the ranks of one sector read their own
            # devices, so one of them refusing has to make all of them refuse or the basis would be part atomic.
            fits, need, budget = (
                staged_fits(cp, staged, rows, -(-int(wanted) // size), int(wanted))
                if staged is not None else (True, 0, 0)
            )
            if staged is not None and fits:
                # (the two figures the weighing compared, so that a measurement shows them and not only its
                # verdict: a diagnostic, hence behind the switch, as the build's figures are)
                memory_note(cp, "staged", rank, staged_bytes=need, basis_budget_bytes=budget, columns=int(wanted))
            if _summed(comm, 0 if fits else 1) != 0:
                text = (f"not taken: the staged start of this solve needs {need / float(1 << 30):.2f} GiB and the "
                        f"basis leaves {budget / float(1 << 30):.2f} GiB (weighed, not an out-of-memory)"
                        if not fits else "not taken: a rank had no room for the staged start of this solve")
                _no_room(operator)
                if forced():
                    raise RuntimeError(f"{ATOMIC_START_SWITCH}=on and {text[len('not taken: '):]}")
                start_note(rank, text)
                return _recorded(operator, None, 0.0)
            try:
                start = None if staged is None else staged.start(cp, int(wanted))
                if start is None and staged is not None and not regrow and 0 < int(staged.count) < int(wanted):
                    start = staged.start(cp, int(staged.count))
                    if start is not None:
                        start.partial = True
            except cp.cuda.memory.OutOfMemoryError:
                start = None
                _no_room(operator)
                cp.get_default_memory_pool().free_all_blocks()
                # (the floor under the weighing above: what its arithmetic missed)
                start_note(rank, "not taken: out of memory while the staged start was formed, although it was "
                                 "weighed and fitted")
            if staged is not None and (start is None or start.partial):
                _note_usable(source, staged.count)
            return _recorded(operator, start, 0.0 if staged is None or regrow else staged.build_seconds)
        if guarded and not _single_identity_sector(source.decomposition):
            # (a sector of a point group that the gate did not decide: the random start, as before)
            return None
    if guarded and not _large_enough(rows, int(wanted)):
        return None
    from parsec_python.Eigensolvers.atomic_start import partial_columns

    least = partial_columns(int(wanted))
    transposed = None
    try:
        # (a sector's source takes the fewest columns worth building; another callable gives what it has, and a
        # block of fewer columns than the basis leads its random columns all the same)
        block = None if source is None else (
            source(int(wanted), least=least) if isinstance(source, _SectorBlocks) else source(int(wanted)))
        if block is not None and int(block.shape[1]) >= least and int(block.shape[0]) == rows:
            transposed = _unit_rows_transposed(cp, block, rows, int(block.shape[1]))
        del block
    except cp.cuda.memory.OutOfMemoryError:
        transposed = None
        _no_room(operator)
        cp.get_default_memory_pool().free_all_blocks()
    count = -1 if transposed is None else int(transposed.shape[0])
    # (every rank built the same block: the ranks agree on its columns, or start at random)
    counts = comm.bcast(count if rank == owner else None, root=owner)
    if _summed(comm, 0 if count == counts and count >= least else 1) != 0:
        # (a structure whose tables hold too few functions for this basis: said in the report, not passed over)
        _too_few(operator, source, least)
        start_note(rank, f"not taken: the functions of the structure fill {max(count, 0)} of the {int(wanted)} "
                         f"columns of this basis, fewer than the {least} that lead its random columns"
                   if count < least else "not taken: another rank could not form its part")
        _recorded(operator, None, time.perf_counter() - started)
        return None
    held = min(count, int(wanted))
    build_seconds = time.perf_counter() - started
    ritz_started = time.perf_counter()
    failed = 0
    overlap = projected = None
    # The start may take no more than the trial basis this rank is about to allocate (start_budget), so that it
    # cannot raise the peak of the run; the chunks are shared out by their width, so every rank must take the same
    # one: the owner's, from its budget.  A rank whose own budget does not hold it refuses, and every rank starts
    # at random.
    budget = start_budget(cp, rows, -(-int(wanted) // size))
    block_bytes = int(transposed.nnz) * 12 + int(count) * count * 16
    chunk = chunk_budget(cp, budget, block_bytes, rows)
    step = comm.bcast(_chunk_width(rows, count, budget=chunk) if rank == owner and chunk is not None else None,
                      root=owner)
    if chunk is None:
        failed = 1
        _no_room(operator)
    elif step is None:
        # (the owner's own budget held no chunk: it counted that, and every rank starts at random)
        failed = 1
    try:
        if not failed:
            overlap = cp.zeros((count, count), dtype=cp.float64, order="F")
            projected = cp.zeros((count, count), dtype=cp.float64, order="F")
            _ritz_chunks(cp, transposed, operator, list(range(0, count, step))[rank::size], step, overlap, projected)
    except cp.cuda.memory.OutOfMemoryError:
        failed = 1
        overlap = projected = None
        _no_room(operator)
        cp.get_default_memory_pool().free_all_blocks()
    if _summed(comm, failed) != 0:
        text = ("not taken: no room on the device for its Ritz step beside the trial basis"
                if failed else "not taken: a rank had no room for its Ritz step")
        if forced():
            raise RuntimeError(
                f"{ATOMIC_START_SWITCH}=on and {text[len('not taken: '):]}; PARSEC_ATOMIC_START=auto takes the "
                f"random start instead where it does not fit")
        start_note(rank, text)
        _recorded(operator, None, time.perf_counter() - started)
        return None
    host_overlap = np.ascontiguousarray(cp.asnumpy(overlap))
    host_projected = np.ascontiguousarray(cp.asnumpy(projected))
    del overlap, projected
    total_overlap = np.empty_like(host_overlap)
    total_projected = np.empty_like(host_projected)
    comm.Allreduce(host_overlap, total_overlap)
    comm.Allreduce(host_projected, total_projected)
    del host_overlap, host_projected
    values = None
    if rank == owner:
        # Only the owner solves the small problem, and every other rank waits in the broadcast below: a failure
        # here must become a value of `None` - which every rank then reads as "no Ritz pairs" and answers with its
        # random columns - and never an exception, which would leave the others waiting until the run is killed.
        try:
            start = _solve_ritz(
                cp, transposed, cp.asarray(np.asfortranarray(total_overlap)),
                cp.asarray(np.asfortranarray(total_projected)), held,
            )
            if start is not None and start.count >= min(held, least):
                values = (np.asarray(start.values, dtype=np.float64), cp.asnumpy(start.coefficients))
            del start
        except Exception as error:  # noqa: BLE001 - the ranks of this basis are waiting on the broadcast
            if forced():
                raise
            start_note(rank, f"not taken: the Ritz solve of this basis failed on its owner "
                             f"({type(error).__name__}: {error})")
            values = None
            cp.get_default_memory_pool().free_all_blocks()
    del total_overlap, total_projected
    # (the Ritz values and C to every rank: the values as an object, the coefficients through their own buffer,
    # which a count x wanted matrix of a large sector fills with more than a hundred megabytes)
    shape = comm.bcast(None if values is None else (values[0].size, *values[1].shape), root=owner)
    if shape is None:
        start_note(rank, "not taken: the span of the functions held no Ritz pairs for this basis")
        _recorded(operator, None, build_seconds)
        return None
    ritz_values = comm.bcast(None if values is None else values[0], root=owner)
    coefficients = np.empty(shape[1:], dtype=np.float64, order="C") if values is None else (
        np.ascontiguousarray(values[1]))
    del values
    comm.Bcast(coefficients, root=owner)
    start = DeviceAtomicStart(
        values=np.asarray(ritz_values, dtype=np.float64),
        transposed=transposed,
        coefficients=cp.asarray(np.asfortranarray(coefficients)),
        count=int(coefficients.shape[1]),
        seconds=time.perf_counter() - ritz_started,
        projection=getattr(operator, "irrep_projection", None),
        partial=int(coefficients.shape[1]) < int(wanted),
    )
    del coefficients
    if start.partial:
        _note_usable(source, start.count)
    start_note(rank, f"taken, {int(start.count)} atomic columns of {int(wanted)}"
               + (f" ({int(wanted) - int(start.count)} random)" if start.partial else ""))
    memory_note(
        cp, "formed", rank,
        block_bytes=int(transposed.nnz) * 12, chunk_columns=int(step), chunks=_CHUNK_ARRAYS,
        chunk_bytes=_CHUNK_ARRAYS * rows * int(step) * 8,
        # (the ORDER of the small problem, so that no reader has to divide bytes to recover it, and the bytes
        # labelled with how many matrices they are: the overlap and the projected matrix, 2 n^2 x 8.  A line that
        # says "matrix bytes" where another print of the start means ONE matrix of n^2 x 8 is how two correct
        # readings of two correct lines disagreed on a cell's order, 2026-12-08.)
        functions=count, overlap_and_projected_bytes=2 * count * count * 8,
        budget_bytes=budget, basis_columns=-(-int(wanted) // size), basis_rows=rows,
        atomic_columns=int(start.count), wanted=int(wanted),
    )
    cp.get_default_memory_pool().free_all_blocks()
    return _recorded(operator, start, build_seconds)


@dataclass
class TransposedBlock:
    """A block ``B`` (``rows x n``) given by ``B^T`` as a :class:`DeviceRows` (the CSC form of ``B``), its columns of
    unit norm: what :class:`DeviceOrbitalBuilder` returns."""

    matrix: Any
    shape: tuple

    @property
    def nnz(self) -> int:
        return int(self.matrix.nnz)


def _unique_entries(cp: Any, keys: Any, values: Any):
    """The sorted unique keys of ``(keys, values)`` and the sums of the values of each key in the order they come
    (the stable sort of the library, then the module): the same bits on every call."""

    count = int(keys.size)
    order = cp.argsort(keys)
    blocks = _blocks(count)
    block_counts = cp.empty(blocks, dtype=cp.int32)
    unused_keys = cp.empty(1, dtype=cp.int64)
    unused_values = cp.empty(1, dtype=cp.float64)
    unused_offsets = cp.empty(1, dtype=cp.int64)
    _launch(cp, "atomic_runs", blocks, (
        np.int32(0), order, keys, values, np.int64(count), block_counts, unused_offsets, unused_keys, unused_values,
    ))
    host_counts = cp.asnumpy(block_counts).astype(np.int64)
    offsets = np.zeros(blocks, dtype=np.int64)
    np.cumsum(host_counts[:-1], out=offsets[1:])
    runs = int(host_counts.sum())
    unique_keys = cp.empty(runs, dtype=cp.int64)
    unique_values = cp.empty(runs, dtype=cp.float64)
    _launch(cp, "atomic_runs", blocks, (
        np.int32(1), order, keys, values, np.int64(count), block_counts, cp.asarray(offsets), unique_keys,
        unique_values,
    ))
    return unique_keys, unique_values


def _unit_columns(cp: Any, keys: Any, values: Any, columns: int, size: int) -> DeviceRows | None:
    """``B^T`` (rows of unit norm, the vanishing ones dropped) of the unique sorted keys ``column * size + row`` of the
    entries of ``B``; ``None`` where none is left."""

    count = int(keys.size)
    pointer = cp.empty(int(columns) + 1, dtype=cp.int64)
    indices = cp.empty(count, dtype=cp.int32)
    _launch(cp, "atomic_pointers", _grid(count + 1), (
        keys, np.int64(count), np.int64(size), np.int64(columns), pointer, indices,
    ))
    if int(columns) == 0:
        return None
    norms = cp.empty(int(columns), dtype=cp.float64)
    _launch(cp, "atomic_segment_norms", int(columns), (pointer, values, norms))
    host_norms = cp.asnumpy(norms)
    host_pointer = cp.asnumpy(pointer)
    held = host_norms > VANISHING_NORM
    kept = int(np.count_nonzero(held))
    if kept == 0:
        return None
    lengths = np.diff(host_pointer)[held]
    new_pointer = np.zeros(kept + 1, dtype=np.int64)
    np.cumsum(lengths, out=new_pointer[1:])
    scales = 1.0 / host_norms[held]
    total = int(new_pointer[-1])
    data = cp.empty(total, dtype=cp.float64)
    rows = cp.empty(total, dtype=cp.int32)
    device_pointer = cp.asarray(new_pointer)
    _launch(cp, "atomic_compact", kept, (
        cp.asarray(np.flatnonzero(held).astype(np.int64)), pointer, device_pointer, cp.asarray(scales), values,
        indices, data, rows,
    ))
    return DeviceRows(data, rows, device_pointer, (kept, int(size)))


def _unit_rows_transposed(cp: Any, block: Any, rows: int, count: int):
    """``B^T`` of a block (a :class:`TransposedBlock`, a device sparse matrix or a host one) as a :class:`DeviceRows`
    with rows of unit norm, the vanishing ones dropped; ``None`` for a complex or empty block.  A host block is
    summed, scaled and cut on the host."""

    import scipy.sparse as sp

    if isinstance(block, TransposedBlock):
        return block.matrix
    if not sp.issparse(block) and hasattr(block, "get"):
        block = block.get()
    if np.iscomplexobj(block.data):
        return None
    host = sp.csc_matrix(block, dtype=np.float64)
    host.sum_duplicates()
    host.sort_indices()
    columns = int(host.shape[1])
    lengths = np.diff(host.indptr).astype(np.int64)
    column_of = np.repeat(np.arange(columns, dtype=np.int64), lengths)
    norms = np.sqrt(np.bincount(column_of, weights=host.data * host.data, minlength=columns))
    held = norms > VANISHING_NORM
    kept = int(np.count_nonzero(held))
    if kept == 0:
        return None
    keep = held[column_of]
    data = host.data[keep] * np.repeat(1.0 / norms[held], lengths[held])
    pointer = np.zeros(kept + 1, dtype=np.int64)
    np.cumsum(lengths[held], out=pointer[1:])
    return DeviceRows(
        cp.asarray(data), cp.asarray(host.indices[keep].astype(np.int32)), cp.asarray(pointer), (kept, int(rows))
    )


def device_atomic_start(operator: Any, block: Any, wanted: int,
                        budget_columns: int | None = None) -> DeviceAtomicStart | None:
    """The Ritz pairs of :class:`DeviceAtomicStart` for ``operator`` (on the current device) and a block of orbitals.

    ``block`` is the host block (SciPy) or a :class:`TransposedBlock` (:class:`DeviceOrbitalBuilder`).  ``None``
    where it is empty or does not match the rows of the operator.  The columns are scaled to unit norm first (the
    overlap then has a unit diagonal).  The start holds at most ``wanted`` columns, fewer where the span has fewer.
    ``budget_columns``: the columns of the trial basis this start is for, against which its memory is measured
    (:func:`start_budget`); ``wanted`` by default, and the count of the first solve where the caller asks for every
    Ritz pair of the functions (:func:`gate_sector_starts`).
    """

    cp, _ = require_cupy()

    if block is None:
        return None
    rows, count = map(int, block.shape)
    if count == 0 or rows != int(operator.shape[0]):
        return None
    started = time.perf_counter()
    transposed = _unit_rows_transposed(cp, block, rows, count)
    if transposed is None:
        return None
    count = int(transposed.shape[0])
    # the start takes no more than the trial basis of this solve (start_budget), so that it cannot raise the peak
    chunk = chunk_budget(cp, start_budget(cp, rows, wanted if budget_columns is None else budget_columns),
                         int(transposed.nnz) * 12 + count * count * 16, rows)
    if chunk is None:
        _no_room(operator)
        return None
    # (a sparse product B^T B takes a library workspace of many times the block: dense chunks instead; only the
    # lower triangle of the two symmetric matrices is formed)
    overlap = cp.zeros((count, count), dtype=cp.float64, order="F")
    projected = cp.zeros((count, count), dtype=cp.float64, order="F")
    step = _chunk_width(rows, count, budget=chunk)
    _ritz_chunks(cp, transposed, operator, range(0, count, step), step, overlap, projected)
    start = _solve_ritz(cp, transposed, overlap, projected, wanted)
    if start is not None:
        start.seconds = time.perf_counter() - started
        start.projection = getattr(operator, "irrep_projection", None)
    return start


def group_atomic_start(group: Any, operator: Any, wanted: int) -> DeviceAtomicStart | None:
    """The atomic start of a sector whose basis the devices of ``group`` hold
    (:class:`.distributed_state.SectorDeviceGroup`), its Ritz step spread over them.

    The block is built on the owner and copied to every device; each device applies its operator (the owner's or
    its replica, which takes the owner's potential first) to its share of the chunks of ``B`` and forms their parts
    of the lower triangles of ``S`` and ``B^T H B``, which the owner gathers and solves.  The start then keeps a copy
    of ``B^T`` and ``C`` on every device (``device_copies``), from which each writes its columns of the basis.
    The same numbers as :func:`device_atomic_start`.
    """

    if not atomic_start_requested() or getattr(operator, "atomic_start_blocked", False):
        return None
    source = getattr(operator, "atomic_start", None)
    if source is None:
        return None
    cp, _ = require_cupy()
    started = time.perf_counter()
    rows = int(operator.shape[0])
    try:
        block = source(int(wanted))
        if block is None or int(block.shape[1]) < int(wanted) or int(block.shape[0]) != rows:
            _too_few(operator, source, int(wanted))
            return _recorded(operator, None, time.perf_counter() - started)
        transposed = _unit_rows_transposed(cp, block, rows, int(block.shape[1]))
        del block
        if transposed is None or int(transposed.shape[0]) < int(wanted):
            return _recorded(operator, None, time.perf_counter() - started)
        build_seconds = time.perf_counter() - started
        ritz_started = time.perf_counter()
        start = _group_ritz(cp, group, operator, transposed, int(wanted))
    except cp.cuda.memory.OutOfMemoryError:
        _no_room(operator)
        for device in group.devices:
            with cp.cuda.Device(device):
                cp.get_default_memory_pool().free_all_blocks()
        return _recorded(operator, None, time.perf_counter() - started)
    if start is not None:
        start.seconds = time.perf_counter() - ritz_started
        start.projection = getattr(operator, "irrep_projection", None)
        if start.count < int(wanted):
            _note_usable(source, start.count)
            start = None
    # the temporaries of the step back to the devices before the trial basis is allocated
    for device in group.devices:
        with cp.cuda.Device(device):
            cp.get_default_memory_pool().free_all_blocks()
    return _recorded(operator, start, build_seconds)


def _group_ritz(cp: Any, group: Any, operator: Any, transposed: DeviceRows, wanted: int) -> DeviceAtomicStart | None:
    count, rows = map(int, transposed.shape)
    owner = int(group.owner)
    cp.cuda.get_current_stream().synchronize()
    potential = cp.asnumpy(operator.effective_potential)
    copies = {owner: transposed}
    for device in group.devices:
        if int(device) == owner:
            continue
        copies[int(device)] = transposed.copy_to(cp, int(device))
        with cp.cuda.Device(device):
            group._operator(device).effective_potential.set(potential)
            cp.cuda.get_current_stream().synchronize()
    with cp.cuda.Device(owner):
        chunk = chunk_budget(cp, start_budget(cp, rows, -(-int(wanted) // max(len(group.devices), 1))),
                             int(transposed.nnz) * 12 + count * count * 16, rows)
        if chunk is None:
            _no_room(operator)
            return None
        step = _chunk_width(rows, count, budget=chunk)
    starts = list(range(0, count, step))
    parts: dict = {}
    # (the replicas of the other devices carry no projector of a unit: every device projects with the owner's,
    # whose tables IrrepProjection keeps per device, as the filter of the group does)
    projection = getattr(operator, "irrep_projection", None)

    def work(index, device):
        device = int(device)
        local = copies[device]
        own = group._operator(device)
        found = []
        for chunk in starts[index :: len(group.devices)]:
            stop = min(chunk + step, count)
            overlap_part = cp.empty((count - chunk, stop - chunk), dtype=cp.float64, order="F")
            projected_part = cp.empty((count - chunk, stop - chunk), dtype=cp.float64, order="F")
            _ritz_chunks(cp, local, own, (chunk,), step, _Offset(overlap_part, chunk), _Offset(projected_part, chunk),
                         projection=projection)
            found.append((chunk, stop, overlap_part, projected_part))
        parts[index] = found

    group.map(work)
    with cp.cuda.Device(owner):
        overlap = cp.zeros((count, count), dtype=cp.float64, order="F")
        projected = cp.zeros((count, count), dtype=cp.float64, order="F")
        for found in parts.values():
            for chunk, stop, overlap_part, projected_part in found:
                _copy_into(cp, cp.asarray(overlap_part), overlap[chunk:, chunk:stop])
                _copy_into(cp, cp.asarray(projected_part), projected[chunk:, chunk:stop])
        parts.clear()
        start = _solve_ritz(cp, transposed, overlap, projected, wanted)
        if start is None:
            return None
        copied = {owner: (transposed, start.coefficients)}
        for device in group.devices:
            if int(device) == owner:
                continue
            with cp.cuda.Device(device):
                copied[int(device)] = (copies[int(device)], cp.asarray(start.coefficients))
                cp.cuda.get_current_stream().synchronize()
        start.device_copies = copied
    return start


class _Offset:
    """A chunk ``(count - chunk) x width`` that stands for the columns ``chunk:`` of a ``count x count`` matrix:
    ``view[chunk:, chunk:stop]`` is the chunk itself (:func:`_ritz_chunks` of one chunk)."""

    def __init__(self, part: Any, chunk: int) -> None:
        self.part = part
        self.chunk = int(chunk)

    def __getitem__(self, key):
        rows, columns = key
        if rows.start != self.chunk or columns.start != self.chunk:
            raise IndexError("a chunk view takes only its own chunk")
        return self.part


def _solve_ritz(cp: Any, transposed: Any, overlap: Any, projected: Any, wanted: int) -> DeviceAtomicStart | None:
    """The lowest Ritz pairs (at most ``wanted``) of the lower triangles ``overlap`` and ``projected`` (Fortran-ordered
    device arrays, overwritten), as a start; ``None`` where the overlap holds no direction or a value is not
    finite."""

    count = int(overlap.shape[0])
    _launch(cp, "atomic_symmetrize", _grid(count * count), (overlap, np.int64(count), np.int32(0)))
    _launch(cp, "atomic_symmetrize", _grid(count * count), (projected, np.int64(count), np.int32(0)))
    # the problem the library is about to be given (a figure, so behind the diagnostic switch): the refusal below
    # names it too, because a solver that will not take a problem says nothing about its size by itself
    # The ORDER, the bytes of the ONE matrix of that order, and the LAYOUT: `xsyevd_bufferSize` takes `n` and
    # `lda`, and a bad leading dimension - classically a non-contiguous view, a slice or a transpose handed to the
    # routine - gives CUSOLVER_STATUS_INVALID_VALUE at exactly that call whatever the order.  So the layout is
    # printed beside the size, because the two causes are indistinguishable from the status alone.
    memory_note(cp, "ritz solve", None, functions=count, one_matrix_bytes=count * count * 8,
                dtype=str(overlap.dtype), shape=tuple(int(size) for size in overlap.shape),
                strides=tuple(int(step) for step in overlap.strides),
                c_contiguous=bool(overlap.flags.c_contiguous), f_contiguous=bool(overlap.flags.f_contiguous),
                owns_its_memory=bool(overlap.flags.owndata))
    try:
        values, vectors = cp.linalg.eigh(overlap)
    except Exception as error:  # noqa: BLE001 - any refusal of the library is a refusal of the start
        # A solver that will not take the problem is the memory terms' situation with another cause, and it is
        # handled the same way: the start is not taken, the reason is printed, and the first solve starts from
        # random vectors.  It must NOT raise: on a basis the MPI ranks share only the owner solves this problem,
        # and a raise there leaves the others waiting in the broadcast below it until their item is killed
        # (measured: the C1 record cell, 2026-12-08, cuSOLVER's xsyevd_bufferSize refusing with INVALID_VALUE at
        # the buffer-size query, one rank raising and the run hanging to its cap).
        del overlap
        text = (f"not taken: the library refused the Ritz solve of a {count} x {count} overlap "
                f"({count * count * 8 / float(1 << 30):.2f} GiB, {type(error).__name__}: {error}); this structure's "
                f"functions are above what that solve takes - the run goes on from random first vectors and is "
                f"correct, only without the SCF steps the start would have saved")
        if forced():
            raise RuntimeError(f"{ATOMIC_START_SWITCH}=on and {text[len('not taken: '):]}") from error
        start_note(None, text)
        return None
    del overlap
    host = cp.asnumpy(values)
    del values
    if not np.all(np.isfinite(host)):
        return None
    # canonical orthogonalization: the directions above OVERLAP_CUTOFF of the largest value (the last ones: eigh
    # sorts them)
    kept = host > OVERLAP_CUTOFF * max(float(host[-1]), 1.0e-300)
    first = int(np.argmax(kept)) if bool(np.any(kept)) else count
    width = count - first
    if width <= 0:
        return None
    transform = cp.empty((count, width), dtype=cp.float64, order="F")
    vector_row, vector_column = _strides(vectors)
    _launch(cp, "atomic_divide_columns", _grid(count * width), (
        vectors, np.int64(vector_row), np.int64(vector_column), np.int64(count), np.int64(width), np.int64(first),
        cp.asarray(np.sqrt(host[first:])), transform,
    ))
    del vectors
    reduced = transform.T @ projected @ transform
    del projected
    if not (reduced.flags.c_contiguous or reduced.flags.f_contiguous):
        reduced = _c_ordered(cp, reduced)
    _launch(cp, "atomic_symmetrize", _grid(width * width), (reduced, np.int64(width), np.int32(1)))
    theta, rotation = cp.linalg.eigh(reduced)
    del reduced
    held = min(int(wanted), int(theta.size))
    coefficients = transform @ rotation[:, :held]
    host_values = cp.asnumpy(theta)[:held].astype(np.float64)
    del rotation, transform, theta
    cp.cuda.get_current_stream().synchronize()
    if not np.all(np.isfinite(host_values)):
        return None
    return DeviceAtomicStart(
        values=host_values, transposed=transposed, coefficients=coefficients, count=held, seconds=0.0
    )


def _too_few(operator: Any, source: Any, least: int) -> None:
    """Count a first solve whose structure holds fewer pseudo-atomic functions than ``least`` of its basis, so that
    the random start is printed with a reason: a species whose table has no pseudo-atomic wavefunctions at all (a
    UPF file without ``PP_CHI``; the reader leaves its channels zero) gives none."""

    bound = getattr(source, "column_bound", None) if source is not None else None
    if bound is None and isinstance(source, _SectorBlocks):
        bound = source.source.column_bound
    if bound is None:
        return
    try:
        held = int(bound())
    except Exception:  # noqa: BLE001 - a source of a test without the count
        return
    if held >= int(least):
        return
    stats = getattr(operator, "timing_stats", None)
    if stats is not None and hasattr(stats, "atomic_start_too_few"):
        stats.atomic_start_too_few += 1


def forced() -> bool:
    """Whether ``PARSEC_ATOMIC_START=on`` forces the start: a refusal whose reason is the DEVICE's memory (no room
    for the Ritz step beside the basis, no room for the build of the block) then stops the run instead of taking the
    random start, so that two runs of one input on machines of different load cannot quietly converge to different
    answers in different numbers of steps (0.81 meV per atom and 19 against 13 steps on the 500-atom copper cell).

    Refusals that the STRUCTURE or the pseudopotential decide - fewer functions than the basis asks for, no Ritz
    pairs in the span, a file without wavefunctions, a partly filled group of degenerate levels - keep their printed
    fallback under ``on`` as under ``auto``: they are the same on every machine, so they are reproducible already.
    """

    return atomic_start_setting() == "on"


def start_note(rank: int | None, text: str) -> None:
    """One short line per rank saying what the pseudo-atomic start DID: taken with how many columns, or not taken
    and why.

    It is printed by default, as the other decisions of a run are (the mixing class of a cell, the refusals of this
    module).  The figures of the start's memory are an instrument, not a decision, and print only under the
    diagnostic switches (:func:`memory_note`).
    """

    print(f" NOTE pseudo-atomic start{'' if rank is None else f' rank {int(rank)}'}: {text}", flush=True)


def _memory_note_requested() -> bool:
    """Whether the figures of the start's memory are printed: a diagnostic, under ``PARSEC_MEMORY_CENSUS`` (which
    the memory measurements of the start set) or ``PARSEC_ATOMIC_START_GATE_NOTE``."""

    import os

    if os.environ.get("PARSEC_MEMORY_CENSUS", "").strip():
        return True
    return os.environ.get(GATE_NOTE_SWITCH, "").strip() not in ("", "0", "off", "false", "no")


def memory_note(cp: Any, label: str, rank: int | None = None, **numbers) -> None:
    """One line about the memory of the pseudo-atomic start, from every rank that forms one: what it holds, the
    budget it was given and what the pool and the device report at that moment.

    An instrument: it prints only under ``PARSEC_MEMORY_CENSUS`` or ``PARSEC_ATOMIC_START_GATE_NOTE``
    (:func:`_memory_note_requested`), so that the timing logs and the example outputs of a default run carry the
    short decision line of :func:`start_note` alone.  With a switch set it is what names a start that raises the
    peak of a run in the first minute instead of in the peak of its record (the 500-atom copper cell of the hard
    comparison held 17.6 GiB a rank more than its random start on sixteen GPUs, which no printed line said).
    ``numbers``: bytes, counts and seconds to name, in order.
    """

    if not _memory_note_requested():
        return
    pool = cp.get_default_memory_pool()
    try:
        free, total = cp.cuda.Device().mem_info
    except Exception:  # noqa: BLE001
        free = total = 0
    gib = 1 << 30
    items = " ".join(
        f"{name.replace('_', ' ')} {value / gib:.2f} GiB" if name.endswith("bytes") else f"{name.replace('_', ' ')} {value}"
        for name, value in numbers.items()
    )
    print(f" NOTE pseudo-atomic start{'' if rank is None else f' rank {int(rank)}'}: {label}: {items}; "
          f"pool used {pool.used_bytes() / gib:.2f} of {pool.total_bytes() / gib:.2f} GiB, "
          f"device free {free / gib:.2f} of {total / gib:.2f} GiB", flush=True)


def occupied_pairs_of(operator: Any) -> float | None:
    """The electron pairs of the run that the source of ``operator`` carries (``AtomicStart.occupied_pairs``), or
    ``None``: what :func:`~parsec_python.Eigensolvers.atomic_start.partial_window` tests a partial start against."""

    source = getattr(operator, "atomic_start", None)
    origin = getattr(source, "source", None)
    pairs = getattr(origin, "occupied_pairs", None)
    return None if pairs is None else float(pairs)


def _no_room(operator: Any) -> None:
    """Count a first solve whose start the device had no room for beside its basis (the random start instead;
    printed with the GPU timings, so that the start of a large cell is not dropped without a word)."""

    stats = getattr(operator, "timing_stats", None)
    if stats is not None and hasattr(stats, "atomic_start_no_room"):
        stats.atomic_start_no_room += 1


def _recorded(operator: Any, start: DeviceAtomicStart | None, build_seconds: float) -> DeviceAtomicStart | None:
    """Count the seconds of an atomic start on the record of ``operator``; returns ``start``."""

    stats = getattr(operator, "timing_stats", None)
    if stats is not None and hasattr(stats, "atomic_start_seconds"):
        stats.atomic_start_host_seconds += build_seconds
        if start is not None:
            stats.atomic_start_seconds += start.seconds
            stats.atomic_start_columns += int(start.count)
            stats.atomic_start_solves += 1
    return start


class DeviceOrbitalBuilder:
    """The block of the pseudo-atomic orbitals of a sector, built on the device of the sector.

    For a cluster grid (points ``(i + s) h``, rows from its lookup table) and a bulk cell of the default routines
    (points ``(i + s) S`` with the step vectors ``S``, rows from the lookup of ``i`` modulo the counts) every atom
    takes the box of integers around it, keeps the points within the radius of each channel and writes
    ``R_l Y_lm sqrt(dV)`` at their sector rows with the phase of the sector and ``1 / sqrt(|O_w|)``.  A point that
    the box of one atom holds several times modulo the counts is a periodic image of the atom, and its entries add
    up: the sum over the images of :func:`parsec_python.Eigensolvers.atomic_start.build_atomic_orbitals`.  The point
    formula is checked against the coordinates of the grid at preparation; another grid takes the host block
    (:attr:`reason`).
    """

    def __init__(self, source: Any) -> None:
        from parsec_python.Eigensolvers.atomic_start import species_channels

        self.source = source
        self.reason: str | None = None
        self.cluster = False
        self._device_tables: dict = {}
        try:
            self._describe(source.grid)
        except Exception as error:  # noqa: BLE001 - the host block then
            self.reason = f"grid not taken on the device ({error})"
            return
        indices = source._atom_indices()
        atoms = source.atoms if indices is None else [source.atoms[int(index)] for index in indices]
        self.positions = np.asarray([atom.position for atom in atoms], dtype=np.float64).reshape(-1, 3)
        self.symbols = np.asarray([atom.symbol for atom in atoms])
        self.channels = {}
        for symbol in sorted(set(self.symbols.tolist())):
            channels = species_channels(source.potentials[symbol], unoccupied=source.unoccupied)
            if any(channel.angular_momentum > 3 for channel in channels):
                self.reason = "a channel above l = 3"
                return
            self.channels[symbol] = channels
        self.sqrt_dv = float(np.sqrt(source.grid.volume_element))

    def _describe(self, grid: Any) -> None:
        from parsec_python.Grid.cluster import RealSpaceGrid
        from parsec_python.Grid.pbc import PeriodicRealSpaceGrid

        lookup = getattr(grid, "lookup", None)
        integers = getattr(grid, "integer_coordinates", None)
        if lookup is None or integers is None:
            raise ValueError("no lookup table")
        if self.source.lattice_vectors is None:
            if not isinstance(grid, RealSpaceGrid):
                raise ValueError("not a cluster grid")
            self.cluster = True
            self.steps = np.eye(3) * float(grid.spacing)
            self.shift = np.asarray(grid.settings.shift, dtype=np.float64)
            self.index_min = np.asarray(grid.index_min, dtype=np.int64)
        else:
            if type(grid) is not PeriodicRealSpaceGrid or getattr(grid.settings, "fortran_routines", False):
                raise ValueError("not a bulk cell of the default routines")
            self.steps = np.asarray(grid.step_vectors, dtype=np.float64)
            self.shift = np.asarray(grid.shift, dtype=np.float64)
            self.index_min = np.zeros(3, dtype=np.int64)
        self.counts = np.asarray(lookup.shape, dtype=np.int64)
        # the point formula and the lookup against the grid, at a sample of rows
        size = int(grid.size)
        sample = np.unique(np.concatenate((np.arange(min(size, 512)), np.linspace(0, size - 1, 512).astype(np.int64))))
        integer = np.asarray(integers[sample], dtype=np.int64)
        local = integer - self.index_min if self.cluster else np.mod(integer, self.counts)
        if np.any(local < 0) or np.any(local >= self.counts):
            raise ValueError("integer coordinates outside the lookup table")
        if not np.array_equal(np.asarray(lookup[local[:, 0], local[:, 1], local[:, 2]], dtype=np.int64), sample):
            raise ValueError("a lookup that does not give the rows of the points")
        cell_integer = integer if self.cluster else np.mod(integer, self.counts)
        formula = (cell_integer + self.shift) @ self.steps
        coordinates = np.asarray(grid.coordinates[sample], dtype=np.float64)
        if float(np.max(np.abs(formula - coordinates))) > 1.0e-8 * max(1.0, float(np.max(np.abs(coordinates)))):
            raise ValueError("points that the step formula does not give")
        self.lookup = lookup

    @property
    def available(self) -> bool:
        return self.reason is None

    def _tables(self, cp: Any):
        device = int(cp.cuda.Device().id)
        tables = self._device_tables.get(device)
        if tables is None:
            lookup = cp.asarray(np.ascontiguousarray(self.lookup, dtype=np.int64).ravel())
            radial = {
                symbol: [
                    (channel, cp.asarray(np.asarray(channel.radii, dtype=np.float64)),
                     cp.asarray(np.asarray(channel.radial, dtype=np.float64)))
                    for channel in channels
                ]
                for symbol, channels in self.channels.items()
            }
            geometry = cp.asarray(np.concatenate((np.asarray(self.steps, dtype=np.float64).ravel(), self.shift)))
            layout = cp.asarray(
                np.concatenate((self.counts, self.index_min, [1 if self.cluster else 0])).astype(np.int64)
            )
            tables = self._device_tables[device] = (lookup, radial, geometry, layout)
        return tables

    def _sector_rows(self, cp: Any, decomposition: Any, index: int):
        """The sector row (-1 outside) and the weight of every row of the full grid for sector ``index``."""

        reduction = decomposition.reduction
        full_to_wedge = cp.asarray(np.asarray(reduction.full_to_wedge, dtype=np.int64))
        sector_of_wedge = cp.asarray(np.asarray(decomposition.orbit_to_sector[index], dtype=np.int64))
        phases = cp.asarray(np.asarray(decomposition.phases[index], dtype=np.float64))
        scale = cp.asarray(1.0 / np.sqrt(np.asarray(reduction.multiplicities, dtype=np.float64)))
        count = int(full_to_wedge.size)
        sector_map = cp.empty(count, dtype=cp.int64)
        weights = cp.empty(count, dtype=cp.float64)
        _launch(cp, "atomic_sector_rows", _grid(count), (
            full_to_wedge, sector_of_wedge, phases, scale, np.int64(count), sector_map, weights,
        ))
        return sector_map, weights

    def block(self, decomposition: Any, representation: int | None):
        """The block of the orbitals in sector ``representation`` (every row of the grid without a decomposition)
        as a :class:`TransposedBlock`: columns that vanish there dropped, the others of unit norm.  ``None`` where
        none is left."""

        cp, _ = require_cupy()
        lookup, radial, geometry, layout = self._tables(cp)
        inverse = np.linalg.inv(self.steps)
        if decomposition is None:
            size = int(self.source.grid.size)
            sector_map = cp.empty(1, dtype=cp.int64)
            weights = cp.empty(1, dtype=cp.float64)
            sectored = 0
        else:
            index = int(representation)
            sector_map, weights = self._sector_rows(cp, decomposition, index)
            size = int(decomposition.sector_size(index))
            sectored = 1
        # one column range per atom and channel, in the order of the atoms (as on the host)
        widths = {
            symbol: [2 * channel.angular_momentum + 1 for channel in channels]
            for symbol, channels in self.channels.items()
        }
        per_atom = np.asarray([sum(widths[symbol]) for symbol in self.symbols.tolist()], dtype=np.int64)
        atom_starts = np.concatenate(([0], np.cumsum(per_atom)[:-1])).astype(np.int64) if per_atom.size else per_atom
        total = int(per_atom.sum())
        diagonal = float(np.linalg.norm(self.steps.sum(axis=0)))
        # the launches: every batch of atoms of a channel, its box of integers around each atom
        plan = []
        for symbol, channels in radial.items():
            members = np.flatnonzero(self.symbols == symbol)
            if not members.size:
                continue
            channel_offset = 0
            for channel, radii, table in channels:
                reach = np.ceil(channel.radius * np.linalg.norm(inverse, axis=0)).astype(np.int64) + 1
                axes = [np.arange(-int(r), int(r) + 1, dtype=np.int64) for r in reach]
                box = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
                box = box[np.linalg.norm(box @ self.steps, axis=1) <= channel.radius + 2.0 * diagonal]
                device_box = cp.asarray(np.ascontiguousarray(box, dtype=np.int32))
                batch = max(1, _BUILD_POINTS // max(int(box.shape[0]), 1))
                for first in range(0, members.size, batch):
                    chosen = members[first : first + batch]
                    centres = np.ascontiguousarray(self.positions[chosen])
                    bases = np.floor(centres @ inverse - self.shift).astype(np.int64)
                    plan.append(dict(
                        l=int(channel.angular_momentum), radius=float(channel.radius), radii=radii, table=table,
                        box=device_box, box_size=int(box.shape[0]), atoms=int(chosen.size),
                        centres=cp.asarray(centres), bases=cp.asarray(np.ascontiguousarray(bases)),
                        column_base=cp.asarray(atom_starts[chosen] + channel_offset),
                    ))
                channel_offset += 2 * channel.angular_momentum + 1
        if not plan or total == 0:
            return None
        edges = np.zeros(len(plan) + 1, dtype=np.int64)
        for number, launch in enumerate(plan):
            edges[number + 1] = edges[number] + _blocks(launch["atoms"] * launch["box_size"])
        block_counts = cp.empty(int(edges[-1]), dtype=cp.int32)
        unused_offsets = cp.empty(1, dtype=cp.int64)
        unused_keys = cp.empty(1, dtype=cp.int64)
        unused_values = cp.empty(1, dtype=cp.float64)

        tables = (geometry, layout, lookup, sector_map, weights)

        def arguments(mode, launch, counts, offsets, entry_base, keys, values, tables=tables):
            return (
                np.int32(mode), launch["bases"], launch["centres"], launch["column_base"], np.int64(launch["atoms"]),
                launch["box"], np.int64(launch["box_size"]), *tables,
                np.int32(sectored), np.float64(launch["radius"]), launch["radii"], launch["table"],
                np.int64(launch["radii"].size), np.float64(self.sqrt_dv), np.int32(launch["l"]), np.int64(size),
                counts, offsets, np.int64(entry_base), keys, values,
            )

        for number, launch in enumerate(plan):
            counts = block_counts[int(edges[number]) : int(edges[number + 1])]
            _launch(cp, "atomic_candidates", int(counts.size), arguments(
                0, launch, counts, unused_offsets, 0, unused_keys, unused_values))
        host_counts = cp.asnumpy(block_counts).astype(np.int64)
        entries = 0
        offsets = []
        for number, launch in enumerate(plan):
            counts = host_counts[int(edges[number]) : int(edges[number + 1])]
            starts = np.zeros(counts.size, dtype=np.int64)
            np.cumsum(counts[:-1], out=starts[1:])
            offsets.append((entries, starts))
            entries += int(counts.sum()) * (2 * launch["l"] + 1)
        if entries == 0:
            return None
        # the one allocation of the start that no budget could weigh before this point: the entry count is known
        # only after the counting pass above, and the sort of those entries is several times the block itself
        needed = build_workspace_bytes(entries)
        room = build_budget(cp)
        if needed > room:
            text = (f"not taken: building the block of {entries} entries would take "
                    f"{needed / float(1 << 30):.2f} GiB of workspace, and the device has "
                    f"{room / float(1 << 30):.2f} GiB free beside the margin")
            if forced():
                raise RuntimeError(
                    f"{ATOMIC_START_SWITCH}=on and {text[len('not taken: '):]}; "
                    f"PARSEC_ATOMIC_START=auto takes the random start instead where it does not fit")
            start_note(None, text)
            return None
        # (the two figures of a build that DOES fit: an instrument, so behind the diagnostic switch - it is what
        # says whether the conservative count of 64 bytes an entry leaves the start of a large cell alone)
        memory_note(cp, "build", None, entries=entries, workspace_bytes=needed, build_budget_bytes=room)
        keys = cp.empty(entries, dtype=cp.int64)
        values = cp.empty(entries, dtype=cp.float64)
        for number, launch in enumerate(plan):
            entry_base, starts = offsets[number]
            counts = block_counts[int(edges[number]) : int(edges[number + 1])]
            _launch(cp, "atomic_candidates", int(counts.size), arguments(
                1, launch, counts, cp.asarray(starts), entry_base, keys, values))
        del plan, block_counts, sector_map, weights, tables, arguments
        # the CSC form of B (the CSR form of B^T), its repeated entries (images of an atom, partners of a sector row)
        # summed in a fixed order
        unique_keys, unique_values = _unique_entries(cp, keys, values)
        del keys, values
        transposed = _unit_columns(cp, unique_keys, unique_values, total, size)
        del unique_keys, unique_values
        if transposed is None:
            return None
        return TransposedBlock(matrix=transposed, shape=(size, int(transposed.shape[0])))


def _unit_coordinates(decomposition: Any, representation: int | None):
    """``(decomposition, representation)`` of the block of a sector or unit: its own for a sector solved whole and for
    a unit of irreducible representations on the rows of its sector (whose projector the Ritz step applies), the one
    sector of its larger subgroup for a unit on partner rows (``partner_decomposition``: the rows its operator
    solves); ``None`` where neither gives them."""

    from parsec_python.Eigensolvers.atomic_start import sector_supported

    if decomposition is None:
        return None, None
    index = int(representation)
    partner = getattr(decomposition, "partner_cosets", None)
    if partner is not None and partner(index) is not None:
        unit = decomposition.partner_decomposition(index)
        return None if unit is None else (unit, 0)
    if not sector_supported(decomposition, index):
        return None
    return decomposition, index


def _block_source(source: Any, decomposition: Any, representation: int | None, wanted: int = 0, least: int | None = None):
    """The block of a first solve: on the device where :class:`DeviceOrbitalBuilder` takes the grid, else the host
    block of ``source``.  ``None`` without building anything where the functions of the atoms it takes (one per orbit)
    are fewer than ``least`` (``wanted`` by default): they cannot fill the basis of a sector.  ``least`` below
    ``wanted`` asks for a block that fills part of it (the leading columns of a basis whose others are random,
    :func:`shared_atomic_start`)."""

    least = int(wanted if least is None else least)
    if decomposition is not None:
        coordinates = _unit_coordinates(decomposition, representation)
        if coordinates is None:
            return None
        decomposition, representation = coordinates
    if source.column_bound() < least:
        return None
    if decomposition is not None:
        # the functions of a sector go about as its share of the grid: a sector that would get clearly fewer than it
        # asks for is not built
        share = float(decomposition.sector_size(int(representation))) / max(float(decomposition.full_size), 1.0)
        if source.function_count() * share < _EXPECTED_SHARE * least:
            return None
    builder = getattr(source, "device_builder", None)
    if builder is None:
        with source._lock:
            builder = getattr(source, "device_builder", None)
            if builder is None:
                builder = source.device_builder = DeviceOrbitalBuilder(source)
    if builder.available:
        source.requests += 1
        return builder.block(decomposition, representation)
    return source.block(decomposition, representation)


class _SectorBlocks:
    """The block source of the operator of one sector (or of the full grid): :func:`_block_source`, which it skips
    where a block of this sector gave fewer columns than a first solve asks for (the channels of a spin loop, a loop
    that starts again in the same sectors), and the start that :func:`gate_sector_starts` formed for it."""

    def __init__(self, source: Any, decomposition: Any, representation: int | None) -> None:
        self.source = source
        self.decomposition = decomposition
        self.representation = representation

    def _known(self) -> dict:
        with self.source._lock:
            return self.source.__dict__.setdefault("usable_columns", {})

    def _key(self):
        return (id(self.decomposition), self.representation)

    def __call__(self, wanted: int, least: int | None = None):
        least = int(wanted if least is None else least)
        known = self._known().get(self._key())
        if known is not None and known[1] < least:
            return None
        block = _block_source(self.source, self.decomposition, self.representation, wanted, least=least)
        if block is not None:
            self.note(int(block.shape[1]))
        return block

    def usable(self) -> int | None:
        """The columns that a start of this sector can fill (:meth:`note`), ``None`` before any block."""

        known = self._known().get(self._key())
        return None if known is None else int(known[1])

    def note(self, usable: int) -> None:
        """At most ``usable`` columns of a start fill a basis of this sector."""

        known = self._known()
        previous = known.get(self._key())
        if previous is None or int(usable) < previous[1]:
            # (the decomposition is held with its count, so that its id is not taken by another one meanwhile)
            known[self._key()] = (self.decomposition, int(usable))

    def gated(self):
        """``(found, start)``: whether :func:`gate_sector_starts` decided this sector, and its staged start (``None``:
        the random start).  Taken once; the staged start stays for a growth of the first solve (:meth:`regrown`)
        until :meth:`release_kept`."""

        with self.source._lock:
            gate = self.source.__dict__.get("gated_starts")
            if gate is None or self._key() not in gate:
                return False, None
            staged = gate.pop(self._key())[1]
            self._kept = staged
            return True, staged

    def regrown(self):
        """``(found, start)`` of a growth of the first solve: the staged start of the gate (all the Ritz pairs of the
        functions of this sector, on the host), ``(False, None)`` where the gate staged none."""

        staged = getattr(self, "_kept", None)
        return (False, None) if staged is None else (True, staged)

    def kept_count(self) -> int | None:
        """The Ritz pairs of the staged start a growth of the first solve can take, ``None`` without one."""

        staged = getattr(self, "_kept", None)
        return None if staged is None else int(staged.count)

    def release_kept(self) -> None:
        """Drop the staged start (after the first SCF step, when no growth of the first solve can follow)."""

        self._kept = None


def sector_start_decision(operator: Any):
    """The gate's ``(found, staged)`` for this sector, taken ONCE for a rank, or ``None`` where there is no gated
    source to take (the caller then lets :func:`shared_atomic_start` decide per virtual rank, as before).

    A rank whose virtual ranks are MPI ranks takes the decision inside :func:`shared_atomic_start`, one call per
    rank, and nothing else is needed.  A rank whose virtual ranks are the DEVICE THREADS of one rank
    (:meth:`.mpi_nested_basis.NestedShardGroup.atomic_trial_basis`, ``PARSEC_MPI_NESTED_SHARING=groups``) cannot:
    its threads are handed one and the same source object, and :meth:`_SectorBlocks.gated` POPS the gate's entry,
    so exactly one thread would be told ``found=True`` and would enter the collective of the staged branch
    (:func:`_summed`) while its siblings returned through a collective-free branch and left it waiting -- "a device
    thread of the rank finished while the others waited in a collective", every rank of an 8-node k18 run dead at
    49.4 s.  The divergence splits two ways, so both are closed by taking the decision here: under ``auto`` the
    siblings return ``None`` at the guard for a sector the gate did not decide, and with the setting forced ``on``
    they fall through and build a block of their own instead, which is worse than a hang because it is quiet.

    The invariant this restores is the one :meth:`.mpi_nested_basis.NestedShardGroup.atomic_trial_basis` already
    states -- either every thread has a start or none has -- and whose check the crash used to beat.
    """

    if not atomic_start_requested() or getattr(operator, "atomic_start_blocked", False):
        return None
    source = getattr(operator, "atomic_start", None)
    if not isinstance(source, _SectorBlocks):
        return None
    return source.regrown() if bool(getattr(operator, "atomic_start_regrow", False)) else source.gated()


def _note_usable(source: Any, usable: int) -> None:
    note = getattr(source, "note", None)
    if note is not None:
        note(int(usable))


def _large_enough(rows: int, wanted: int) -> bool:
    """Whether a basis of ``rows x wanted`` reaches ``PARSEC_ATOMIC_START_MIN_SIZE`` (the floor of ``auto``)."""

    from parsec_python.Eigensolvers.atomic_start import atomic_start_min_size

    return int(rows) * int(wanted) >= atomic_start_min_size()


def _refused(source: Any, reason: str, *records: Any) -> None:
    """Note why ``auto`` keeps the random start of an open shell (on the timing records, printed with the timings)."""

    origin = getattr(source, "source", source)
    try:
        origin.refusal = reason
    except AttributeError:
        pass
    for stats in records:
        if stats is not None and hasattr(stats, "atomic_start_seconds"):
            stats._atomic_start_refusal = reason


def _single_identity_sector(decomposition: Any) -> bool:
    """Whether ``decomposition`` is one sector of the identity over the whole grid: a structure without a point
    group, whose one sector holds every level of the run."""

    if decomposition is None:
        return False
    try:
        return (int(decomposition.representation_count) == 1
                and int(decomposition.sector_size(0)) == int(decomposition.full_size))
    except (AttributeError, TypeError, ValueError):  # a decomposition that does not say
        return False


def _sector_open_shell_guarded(decomposition: Any) -> bool:
    """Whether the open-shell guard of ``auto`` applies to the sectors of ``decomposition``.

    The guard keeps the random start where a group of degenerate levels holds the Fermi level, because a start that
    keeps the symmetry of the structure reaches the symmetric state of an open shell (Fe2 15.6 mRy, ferromagnetic Mn2
    38 mRy above the state of the random start) which random vectors leave.  One sector of the identity over the whole
    grid - a structure without a point group - keeps no symmetry that random vectors would break, and its degenerate
    groups are the levels of a metal at the electronic temperature of the run (a 256-atom copper cell at 1,000 K
    holds hundreds of levels within the 25 mRy of the tolerance), so the guard does not apply there; the measurements
    of the displaced cells show the same converged energy from both starts.  Every other decomposition, and the full
    grid of a solver without sectors (which may hold a symmetric structure), keeps the guard.
    """

    return not _single_identity_sector(decomposition)


def _open_shell_reason(values, weights, origin: Any) -> str | None:
    """Why the levels ``values`` of a start (``weights``: of their sectors) keep the random start, or ``None``."""

    pairs = getattr(origin, "occupied_pairs", None)
    if pairs is None:
        return None
    tolerance = float(getattr(origin, "level_tolerance", 1.0e-4))
    if not open_shell(values, pairs, weights, tolerance):
        return None
    return (f"an open shell: a group of degenerate levels of the start (spacing below {tolerance:.2e} Ry) holds the "
            f"Fermi level of {pairs:g} electron pairs")


class _StagedStart:
    """A start of :func:`gate_sector_starts`, on the host until its sector asks for it."""

    def __init__(self, cp: Any, start: DeviceAtomicStart, build_seconds: float) -> None:
        rows = start.transposed
        self.values = np.asarray(start.values, dtype=np.float64)
        self.data, self.indices, self.indptr = rows.data.get(), rows.indices.get(), rows.indptr.get()
        self.shape = tuple(int(size) for size in rows.shape)
        self.coefficients = cp.asnumpy(start.coefficients)
        self.count = int(start.count)
        self.seconds = float(start.seconds)
        self.build_seconds = float(build_seconds)
        self.projection = start.projection

    def start(self, cp: Any, wanted: int) -> DeviceAtomicStart | None:
        """The start of ``wanted`` columns on the current device, ``None`` where the span holds fewer."""

        if self.count < int(wanted):
            return None
        rows = DeviceRows(cp.asarray(self.data), cp.asarray(self.indices), cp.asarray(self.indptr), self.shape)
        return DeviceAtomicStart(
            values=self.values[: int(wanted)].copy(),
            transposed=rows,
            coefficients=cp.asarray(np.asfortranarray(self.coefficients[:, : int(wanted)])),
            count=int(wanted),
            seconds=self.seconds,
            projection=self.projection,
        )


def operator_atomic_start(operator: Any, wanted: int) -> DeviceAtomicStart | None:
    """The atomic start of a first solve of ``operator``: where ``PARSEC_ATOMIC_START`` asks for one, the operator
    carries a source (``operator.atomic_start``, a callable that returns its block or ``None``) and its functions
    fill the ``wanted`` columns of the basis.  ``None`` otherwise: the first solve then starts from random vectors
    as before (a sector whose margins ask for more states than the atomic functions of its representation give, the
    sectors of a small molecule for one).

    Under ``auto`` the source of a prepared system (:func:`attach_atomic_start`) also keeps the random start of a
    basis below ``PARSEC_ATOMIC_START_MIN_SIZE`` and of an open shell (:func:`open_shell`: the levels of the start of
    the full grid here, those of all the sectors in :func:`gate_sector_starts`)."""

    if not atomic_start_requested() or getattr(operator, "atomic_start_blocked", False):
        return None
    source = getattr(operator, "atomic_start", None)
    if source is None:
        return None
    # a sector that grows in the spectral bracket of its first solve, which took the start (the gate decided it):
    # the start of the larger count from the same functions (CuPyEigvalSolver.allow_atomic_regrow), the gate's
    # staged Ritz pairs where it kept them
    regrow = bool(getattr(operator, "atomic_start_regrow", False))
    cp, _ = require_cupy()
    stats = getattr(operator, "timing_stats", None)
    guarded = isinstance(source, _SectorBlocks) and atomic_start_setting() == "auto"
    started = time.perf_counter()
    start = block = None
    if isinstance(source, _SectorBlocks):
        found, staged = source.regrown() if regrow else source.gated()
    else:
        found, staged = False, None
    if guarded and not found:
        # (a sector the gate decided takes its start whatever its size: the gate runs where a sector of the run
        # reaches the floor, and the other sectors' starts are formed by then)
        if not _large_enough(int(operator.shape[0]), int(wanted)):
            return None
        if (
            source.decomposition is not None
            and not regrow
            and not _single_identity_sector(source.decomposition)
        ):
            # a sector whose levels the gate did not check with the others (a first solve that the gate does not
            # precede: the CHEBFF fallback of a CHEBDAV first solve): the random start.  One sector of the identity
            # over the whole grid has nothing to be checked with - it holds every level of the run, and its
            # structure keeps no symmetry for the open-shell guard - so it takes its start ungated, which is what a
            # run of the MPI runner does (the gate runs in one process only, symmetry.py)
            return None
    if found:
        # the sectors' starts formed together and the levels of all of them checked (gate_sector_starts)
        # Weighed against the basis of THIS solve before it is materialised (a growth asks for it again on a fuller
        # device, and what it leaves resident lives while the grown basis is allocated): :func:`staged_fits`.
        fits, need, budget = (
            staged_fits(cp, staged, int(operator.shape[0]), int(wanted), int(wanted))
            if staged is not None else (True, 0, 0)
        )
        if staged is not None and fits:
            memory_note(cp, "staged", None, staged_bytes=need, basis_budget_bytes=budget, columns=int(wanted))
        if not fits:
            text = (f"not taken: the staged start of this solve needs {need / float(1 << 30):.2f} GiB and the basis "
                    f"leaves {budget / float(1 << 30):.2f} GiB (weighed, not an out-of-memory)")
            _no_room(operator)
            if forced():
                raise RuntimeError(f"{ATOMIC_START_SWITCH}=on and {text[len('not taken: '):]}")
            start_note(None, text)
            return _recorded(operator, None, 0.0)
        try:
            start = None if staged is None else staged.start(cp, int(wanted))
            if start is None and staged is not None and not regrow and 0 < int(staged.count) < int(wanted):
                # fewer pairs than the basis of the first solve, the other sectors started: all of them lead its
                # random columns, so that its lowest levels are those of the start as in the other sectors
                start = staged.start(cp, int(staged.count))
                if start is not None:
                    start.partial = True
        except cp.cuda.memory.OutOfMemoryError:
            start = None
            _no_room(operator)
            cp.get_default_memory_pool().free_all_blocks()
            # (the floor under the weighing above: what its arithmetic missed)
            start_note(None, "not taken: out of memory while the staged start was formed, although it was weighed "
                             "and fitted")
        if staged is not None and (start is None or start.partial):
            _note_usable(source, staged.count)
        # (the orbitals of a growth's start were built and counted for its first solve)
        return _recorded(operator, start, 0.0 if staged is None or regrow else staged.build_seconds)
    try:
        block = source(int(wanted))
        cp.cuda.get_current_stream().synchronize()
        if block is None or int(block.shape[1]) < int(wanted):
            _too_few(operator, source, int(wanted))
        if block is not None and int(block.shape[1]) >= int(wanted):
            start = device_atomic_start(operator, block, wanted)
            if start is not None and start.count < int(wanted):
                _note_usable(source, start.count)
                start = None
    except cp.cuda.memory.OutOfMemoryError:
        # no room for the block beside the trial basis: the random start, as before (and a stop under ``on``,
        # whose point is that the device must not decide the answer: :func:`forced`)
        if forced():
            raise
        block = start = None
        _no_room(operator)
        cp.get_default_memory_pool().free_all_blocks()
    if start is not None and guarded and source.decomposition is None:
        reason = _open_shell_reason(start.values, None, source.source)
        if reason is not None:
            _refused(source, reason, stats)
            start.seconds = 0.0
            start = None
    build_seconds = time.perf_counter() - started - (0.0 if start is None else start.seconds)
    del block
    # the temporaries of the step back to the device before the trial basis is allocated
    cp.get_default_memory_pool().free_all_blocks()
    return _recorded(operator, start, build_seconds)


MPI_SECTORS_SWITCH = "PARSEC_ATOMIC_START_MPI_SECTORS"
MPI_SECTORS_DEFAULT = "auto"
#: A diagnostic (``PARSEC_ATOMIC_START_GATE_NOTE=1``): every rank prints one line with the sectors it owns, the
#: levels of the run the gate read and the decision it reached, so that a measurement can show that the ranks
#: decided alike.  It changes no number.
GATE_NOTE_SWITCH = "PARSEC_ATOMIC_START_GATE_NOTE"


def mpi_sector_gate() -> bool:
    """``PARSEC_ATOMIC_START_MPI_SECTORS``: whether the sectors of a point group take the pseudo-atomic start under
    ``auto`` in the MPI runner, their levels checked together over the ranks (:func:`gate_sector_starts` with a
    communicator).

    ``auto`` (the default since 2026-12-08, by measurement): the gate of one process, over the ranks - every rank
    posts the levels of the sectors it owns in one allgather, the open shell of the whole run is judged on the
    gathered levels as in one process, and a sector whose levels the gate could not read keeps the random start.
    Measured on the three largest systems of the benchmarks, each an off / gate / off2 triple on the same nodes with the
    two off rows agreeing to 0.45-0.8 s: the T_d nanodiamond k17 (18,525 atoms) 11 -> 10 steps and 167.99 -> 150.77 s
    (-10.2 %) with the peak 62 MiB LOWER, k18 (21,951 atoms) -7.6 % with the peak 136 MiB lower, and the diamond
    22^3 cell at Gamma (85,184 atoms) -7.7 % with the peak 2.683 GiB HIGHER (the start's row form must live while
    the basis of a sector is filled from it; backlog M22 (f)).  Energies 4.4e-9, 3.7e-9 and 2.0e-10 Ry per atom
    apart, five orders inside chemical accuracy.  A cell whose device cannot afford the start keeps the random one
    and says so (:func:`start_budget`, :func:`build_budget`), so the capacity of a run is unchanged by this default.
    ``off``: the random start of those sectors, bit for bit as before.  An unknown value is an error.
    """

    import os

    value = os.environ.get(MPI_SECTORS_SWITCH, MPI_SECTORS_DEFAULT).strip().lower() or MPI_SECTORS_DEFAULT
    if value not in ("off", "auto"):
        raise ValueError(f"{MPI_SECTORS_SWITCH} must be off or auto, not {value!r}")
    return value == "auto"


def _gathered_levels(comm: Any, held: dict, unknown: list, ready: bool) -> tuple[dict, list, bool]:
    """The levels of the started sectors and the unit indices whose levels are not known, of every rank of ``comm``,
    and whether every rank could take part.

    Every rank sends ``{representation: Ritz values}`` of its own sectors, its own unknown units and whether it was
    in a position to form them (``ready``: it owns sectors whose source knows the electron pairs of the run); the
    union is the same on every rank, and so is the decision that follows from it.  Ranks that share a sector send
    the same values for it (they built the same block), so the union holds one entry per sector.  **Every** rank
    posts this one collective, including a rank that owns no sector, so that none of them waits for another.
    """

    parts = comm.allgather((held, list(unknown), bool(ready)))
    levels: dict = {}
    missing: list = []
    agreed = False
    for part_levels, part_unknown, part_ready in parts:
        for index, values in part_levels.items():
            levels.setdefault(int(index), np.asarray(values, dtype=np.float64))
        missing.extend(int(index) for index in part_unknown)
        # (a rank that owns sectors and could form their starts: the gate decides where at least one did and none
        # of those that own sectors could not)
        agreed = agreed or part_ready
        if part_levels and not part_ready:
            agreed = False
    return levels, sorted(set(missing)), agreed


def gate_sector_starts(solver: Any, counts, comm: Any = None) -> None:
    """Form the atomic starts of all the sectors of a first symmetry solve before any of them runs (``auto``).

    Every sector of ``solver`` (:class:`.symmetry.CuPySymmetrySCFEigensolver` on one process) takes the Ritz pairs of
    all its functions on its device: a unit of irreducible representations too (``PARSEC_ORBITAL_IRREPS``), on its
    partner rows or projected by its projector (:func:`_unit_coordinates`), so that the levels of every unit are
    known.  Their levels, each counted with the weight of its sector, are filled with the electron pairs of the run.
    Where a group of degenerate levels holds the Fermi level (:func:`open_shell`: the partners of a representation that
    the abelian sectors split, a level of a weighted sector), or where the levels of a unit are not known (the pairs
    filled into the others would end above the Fermi level: the two units of weight 3 of a Td nanodiamond hold three
    quarters of its states), every sector keeps the random start, bit for bit; else each sector takes its start
    (staged on the host meanwhile) where it fills the basis, a sector below ``PARSEC_ATOMIC_START_MIN_SIZE`` as
    well; nothing is formed where no sector reaches that floor.  The staged start of a sector stays on the host for
    a growth of its first solve (:meth:`_SectorBlocks.regrown`) until the first later pass.  Once per solver, before
    a CHEBFF first solve only
    (``symmetry.py``; :func:`operator_atomic_start` refuses a sector the gate did not decide under ``auto``).

    ``comm``: the communicator over which the sectors of the run are divided (the MPI runner,
    ``PARSEC_ATOMIC_START_MPI_SECTORS=auto``).  Every rank forms the starts of the sectors it owns and the levels of
    all the sectors travel once (:func:`_gathered_levels`, one ``allgather`` of a few kilobytes per sector), so that
    the decision is the rule above on the levels of the whole run and the same on every rank.  The memory of the
    step is bounded as it is for one sector (:func:`start_budget`, against the basis of that sector's first solve).

    What the gate covers, and what it refuses (the same in one process and over the ranks):

    * **Weighted sectors** of a subgroup (``T_d`` solved in ``D2d``, a sector of weight 2 or 3): every level counts
      with the weight of its sector in the open-shell test (``solver._sector_weight_array``), as the occupations of
      the run do.
    * **Units of irreducible representations** (``PARSEC_ORBITAL_IRREPS``): a unit solved on the rows of its sector
      takes that sector's block in the range of its projector, a unit solved on partner rows the one sector of its
      larger subgroup (:func:`_unit_coordinates`).  A unit for which neither gives coordinates leaves the Fermi
      level of the start unplaceable, and then **every** sector of the run keeps the random start with a printed
      reason - never a start on a part of the levels.
    * **Spin-polarized runs** never reach the gate under ``auto``: the source of a prepared system is ``None`` for
      them (:func:`atomic_start_source`, measured: the spin loops took more steps and the open shells reached the
      symmetric state), so their sectors keep the random start whatever this switch says.
    * **A sector several ranks share**: each of them forms the same block and the same Ritz step on its own device,
      so each stages the same pairs; the chunk width of that step follows from the free memory of its device
      (:func:`start_budget`), so two ranks whose devices report different free memory can form it in a different
      number of chunks and their coefficients can differ in the last bits.  Each column of the trial basis is
      written by the rank that owns it, so no column is mixed, and the decision does not depend on it (the gathered
      levels keep one contributor per sector, in rank order); the span, the SCF path and the converged state are
      unaffected.
    * **Fixed occupations** (``occup.in``, ``Fix_Number_Eigenvalues``): the test fills the lowest levels with
      ``electrons / 2`` pairs, which is the rule of one process as well - a file that occupies other levels is
      therefore tested as if it filled the lowest ones.  The counts of ``Fix_Number_Eigenvalues`` are frozen after
      the first solve, which the gate precedes.
    """

    if getattr(solver, "_atomic_start_gated", False):
        return
    solver._atomic_start_gated = True
    if not atomic_start_requested() or atomic_start_setting() != "auto":
        return
    operators = list(getattr(solver, "_operators", ()) or ())
    sources = [None if operator is None else getattr(operator, "atomic_start", None) for operator in operators]
    # the sectors this process solves (an MPI rank owns a part of them; the others' operators are None)
    owned = [index for index, source in enumerate(sources) if isinstance(source, _SectorBlocks)]
    if not operators or (comm is None and len(owned) != len(operators)):
        return
    origin = sources[owned[0]].source if owned else None
    decomposition = solver.decomposition
    counts = [int(count) for count in counts]
    # (the rows a unit solves: its partner rows, the rows of its sector for the others)
    rows_of = getattr(decomposition, "solved_size", None) or decomposition.sector_size
    # Whether this rank is in a position to form the starts of its sectors.  A rank of the runner that owns no
    # sector, or whose source does not know the electron pairs of the run, forms nothing - and still posts the one
    # collective below, so that the other ranks do not wait for it.
    ready = bool(owned) and getattr(origin, "occupied_pairs", None) is not None and len(counts) == len(operators)
    if ready and not any(_large_enough(rows_of(index), counts[index]) for index in range(len(operators))):
        ready = False
    if not ready and comm is None:
        return
    cp, _ = require_cupy()
    devices = list(getattr(solver, "_sector_device_ids", None) or [int(cp.cuda.Device().id)] * len(operators))
    streams = getattr(solver, "_streams", None)
    found: dict = {}

    # the units whose levels the start cannot know (no coordinates for their block, or no room for its step): the
    # electron pairs could not be placed among the levels of the others
    unknown: list = []

    def form(index: int) -> None:
        operator, source = operators[index], sources[index]
        started = time.perf_counter()
        staged = None
        if _unit_coordinates(source.decomposition, source.representation) is None:
            unknown.append(index)
            found[index] = None
            return
        with cp.cuda.Device(devices[index]):
            stream = streams[index] if streams is not None else cp.cuda.get_current_stream()
            with stream:
                try:
                    # (every function of the sector: its levels count whatever its first solve asks for)
                    block = source(0)
                    stream.synchronize()
                    build = time.perf_counter() - started
                    start = None
                    if block is not None:
                        start = device_atomic_start(operator, block, int(block.shape[1]),
                                                    budget_columns=counts[index])
                    del block
                    if start is not None:
                        # (the Ritz pairs of all the functions: what a growth of the first solve can fill)
                        source.note(int(start.count))
                        staged = _StagedStart(cp, start, build)
                    del start
                except cp.cuda.memory.OutOfMemoryError:
                    staged = None
                    _no_room(operator)
                    unknown.append(index)
                cp.get_default_memory_pool().free_all_blocks()
        found[index] = staged

    by_device: dict = {}
    for index in (owned if ready else ()):
        by_device.setdefault(int(devices[index]), []).append(index)
    if not by_device:
        pass
    elif len(by_device) == 1:
        for index in owned:
            form(index)
    else:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(len(by_device)) as pool:
            list(pool.map(lambda indices: [form(index) for index in indices], by_device.values()))
    weights = getattr(solver, "_sector_weight_array", None)
    weights = np.ones(len(operators)) if weights is None else np.asarray(weights, dtype=np.float64)
    held = [index for index in owned if found.get(index) is not None]
    # the levels of every sector of the RUN: this process's, and over the ranks where they divide the sectors
    levels = {index: found[index].values for index in held}
    if comm is not None:
        levels, unknown, agreed = _gathered_levels(comm, levels, unknown, ready)
        if not agreed:
            # (no rank could form a start, or one that owns sectors could not: every sector keeps the random start,
            # as before - nothing is staged, so every first solve draws its random vectors)
            return
    reason = None
    if unknown:
        reason = (f"the levels of unit {min(unknown) + 1} are not known, so that the Fermi level of the start cannot "
                  "be placed")
    elif levels and _sector_open_shell_guarded(decomposition):
        order = sorted(levels)
        reason = _open_shell_reason(
            np.concatenate([levels[index] for index in order]),
            np.concatenate([np.full(levels[index].size, weights[index]) for index in order]),
            origin,
        )
    # (a rank that owns no sector has no record of its own and nothing to stage: it followed the decision above)
    if not owned:
        return
    stats = getattr(operators[owned[0]], "timing_stats", None)
    if reason is not None:
        # (the record of the run beside that of the first sector: the sums of the sectors carry no text)
        _refused(sources[owned[0]], reason, stats, getattr(solver, "timing_stats", None))
        if stats is not None and hasattr(stats, "atomic_start_host_seconds"):
            stats.atomic_start_host_seconds += sum(found[index].build_seconds + found[index].seconds for index in held)
    import os

    if os.environ.get(GATE_NOTE_SWITCH, "").strip() not in ("", "0", "off", "false", "no"):
        # (a diagnostic: what this rank owns, what the gate read of the whole run and what it decided)
        columns = {index: int(found[index].count) for index in held}
        if reason is not None:
            decision = f"refused ({reason})"
        elif not held:
            # (the gate's rule refuses nothing when there is nothing to judge: say so, instead of "start taken"
            # beside "levels of 0 sectors" and an empty column map - the lines printed above this one, at each
            # sector's own formation, carry the reason)
            decision = "no start formed on this rank: every sector of it was refused at its formation (see above)"
        else:
            decision = "start taken"
        print(f"NOTE pseudo-atomic gate rank {0 if comm is None else int(comm.rank)}: sectors {sorted(owned)}, "
              f"levels of {len(levels)} sectors of the run, {decision}, columns {columns}", flush=True)
    gate = {}
    for index in owned:
        source = sources[index]
        # (a sector below the floor takes its start too: the starts of all the sectors are formed by now, and a run
        # that mixed random sectors with started ones grew its random ones again later, Au20 shifted off its centre)
        staged = None if reason is not None else found[index]
        # (the decomposition is held with the start, so that its id is not taken by another one meanwhile)
        gate[source._key()] = (source.decomposition, staged)
    for holder in {id(sources[index].source): sources[index].source for index in owned}.values():
        with holder._lock:
            holder.__dict__["gated_starts"] = gate


def atomic_start_source(reference: Any, reduction: Any = None):
    """The :class:`parsec_python.Eigensolvers.atomic_start.AtomicStart` of a prepared system (cluster or cell at the
    Gamma point), or ``None`` where ``PARSEC_ATOMIC_START`` is off or the system is not one it takes."""

    from parsec_python.Eigensolvers.atomic_start import (
        AtomicStart,
        atomic_start_cycles_setting,
        atomic_start_min_size,
        degeneracy_tolerance,
    )

    # the switches are read here, at the preparation, so that a value they do not know stops the run before the SCF
    atomic_start_cycles_setting()
    atomic_start_min_size()
    from .group_start import device_group_start_setting

    device_group_start_setting()
    if not atomic_start_requested():
        return None
    grid = getattr(reference, "grid", None)
    atoms = getattr(reference, "atoms", None)
    potentials = getattr(reference, "pseudopotentials", None)
    problem = getattr(reference, "input", None)
    if grid is None or not atoms or not potentials or problem is None:
        return None
    cell = getattr(problem, "periodic_cell", None)
    lattice_vectors = None
    builder_atoms = tuple(atoms)
    if cell is not None:
        lattice_vectors = np.asarray(cell.lattice_vectors, dtype=np.float64)
        if not getattr(grid, "is_confined_periodic", False):
            from parsec_python.SCF import pbc as periodic

            builder_atoms = tuple(periodic.atoms_for_cell_builders(lattice_vectors, atoms))
    scf = getattr(problem, "scf", None)
    spin = bool(getattr(scf, "spin_polarized", False))
    if spin and atomic_start_setting() == "auto":
        # a spin loop keeps its random start under auto: where the start fired, the spin loops took more steps (O2
        # 54 -> 58, C7N 27 -> 29, Fe13 87 -> 115) and open shells reached the symmetric state (ferromagnetic Mn2
        # 38 mRy above the random start's)
        return None
    electrons = float(getattr(reference, "electron_count", 0.0) or 0.0)
    states = getattr(scf, "number_of_states", None)
    if states is None:
        states = int(np.ceil(0.5 * electrons)) + 1
    buffer = int(getattr(getattr(problem, "eigensolver", None), "subspace_buffer", 0) or 0)
    representatives = None if reduction is None else getattr(reduction, "atom_representatives", None)
    if representatives is None and reduction is not None and cell is None:
        representatives = _loose_cluster_orbits(reduction, builder_atoms, grid)
    source = AtomicStart(
        grid,
        builder_atoms,
        potentials,
        states=int(states) + buffer,
        lattice_vectors=lattice_vectors,
        periodic_dimensions=3 if cell is None else int(getattr(cell, "dimensions", 3)),
        representatives=representatives,
    )
    if not spin and electrons > 0.0:
        # the guard of auto against an open shell (open_shell): the electron pairs and the spacing of a group of
        # levels at the electronic temperature of the run (a fixed-occupation run, Fermi_Temp < 0, has none)
        temperature = getattr(scf, "fermi_temperature_kelvin", None)
        if temperature is not None and float(temperature) < 0.0:
            temperature = None
        source.occupied_pairs = 0.5 * electrons
        source.level_tolerance = degeneracy_tolerance(temperature)
    return source


#: The distance (bohr) within which an image of an atom counts as its partner for the orbits of the start.
_LOOSE_ORBIT_TOLERANCE = 1.0e-3


def _loose_cluster_orbits(reduction: Any, atoms, grid) -> np.ndarray | None:
    """One atom per orbit of a cluster under the Abelian group of its sectors, within a loose tolerance.

    The sectors keep the projectors of every atom where the atoms keep their group only to more than 1e-6 bohr
    (``driver._sectors_keep_orbits``); for a start vector the orbits within :data:`_LOOSE_ORBIT_TOLERANCE` serve:
    the functions of the other atoms of an orbit add nothing in a sector of a one-dimensional character.
    """

    from ..Symmetry.axis_reflection import PointGroupReduction, _atom_orbits, abelian_sector_operations

    if isinstance(reduction, PointGroupReduction) or int(getattr(reduction, "group_order", 1)) <= 1:
        return None
    if getattr(reduction, "translations", None) is not None:
        return None
    try:
        orbits = _atom_orbits(tuple(atoms), abelian_sector_operations(reduction), None, grid, _LOOSE_ORBIT_TOLERANCE)
    except Exception:  # noqa: BLE001 - every atom then
        return None
    return None if orbits is None else np.asarray(orbits[0], dtype=np.int64)


def attach_atomic_start(
    implementation: Any, reference: Any, decomposition: Any = None, *, mpi_context: Any = None
) -> int:
    """Give the eigensolver operators of an accelerated system the source of their pseudo-atomic start.

    The sector operators of a symmetry eigensolver take the block of their sector, the operator of the full grid
    the block of the full grid.  Returns the operators that got one (none where the switch is off).

    In the MPI runner (``mpi_context``) under ``auto`` a run of ONE sector of the identity over the whole grid takes
    one - a structure without a point group, whose ranks share that sector (:func:`shared_atomic_start`): all its
    levels are the levels of that one sector, so its start is decided as the start of a full grid on one device is.
    The sectors of a point group take one there only under ``PARSEC_ATOMIC_START_MPI_SECTORS=auto``
    (:func:`mpi_sector_gate`), whose gate checks the levels of all the sectors over the ranks; with its ``off``
    (the default) those runs keep the random start of before, bit for bit.  ``on`` attaches in either case, as
    before.
    """

    if mpi_context is not None and atomic_start_setting() == "auto":
        from parsec_python.Eigensolvers.atomic_start import atomic_start_cycles_setting, atomic_start_min_size

        # (the switches read at the preparation all the same, so that a value they do not know stops the run)
        atomic_start_cycles_setting()
        atomic_start_min_size()
        from .group_start import device_group_start_setting

        device_group_start_setting()
        if not _single_identity_sector(decomposition) and not mpi_sector_gate():
            # (a run with sectors keeps the random start of auto in the runner unless
            # PARSEC_ATOMIC_START_MPI_SECTORS=auto lets their levels be checked together over the ranks)
            return 0
    symmetry = getattr(implementation, "symmetry_eigensolver", None)
    reduction = None if decomposition is None else getattr(decomposition, "reduction", None)
    source = atomic_start_source(reference, reduction if symmetry is not None else None)
    if source is None:
        return 0
    # PARSEC_DEFAULT_FIRST_SOLVE=auto (Input/first_solve_default.py): a CHEBDAV first solve that this start fills runs
    # CHEBFF from it in its place (CuPyEigvalSolver.solve)
    atomic_chebff = bool(
        getattr(getattr(getattr(reference, "input", None), "eigensolver", None), "atomic_first_solve", False)
        # (an input of the MPI runner that names no Eigensolver keeps its CHEBDAV first solve, as before: that
        # default was measured for one process, PARSEC_DEFAULT_FIRST_SOLVE)
        and mpi_context is None
    )
    attached = 0
    if symmetry is not None:
        for representation, operator in enumerate(getattr(symmetry, "_operators", ()) or ()):
            if operator is None:
                continue
            operator.atomic_start = _SectorBlocks(source, symmetry.decomposition, representation)
            operator.atomic_chebff = atomic_chebff
            attached += 1
        symmetry.atomic_start_source = source
        symmetry.atomic_chebff = atomic_chebff
        return attached
    solver = getattr(implementation, "eigenproblem_solver", None)
    operator = getattr(solver, "operator", None)
    if operator is not None and hasattr(operator, "timing_stats"):
        operator.atomic_start = _SectorBlocks(source, None, None)
        operator.atomic_chebff = atomic_chebff
        attached += 1
    return attached


__all__ = [
    "DeviceAtomicStart",
    "DeviceOrbitalBuilder",
    "DeviceRows",
    "atomic_basis",
    "group_atomic_start",
    "atomic_start_source",
    "attach_atomic_start",
    "device_atomic_start",
    "gate_sector_starts",
    "mpi_sector_gate",
    "memory_note",
    "occupied_pairs_of",
    "operator_atomic_start",
    "sector_start_decision",
    "shared_atomic_start",
    "start_note",
]
