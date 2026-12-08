"""CPU tests of the sector basis that MPI ranks share (molecular dynamics on several nodes).

The exchanges themselves need GPUs and an MPI launch: the check script
``benchmarks/check_mpi_shared_basis.py`` runs them under srun.  Here the
assignment of the one sector, the switch of the MPI context, the row blocks
and exchange rounds, and the launch reading of the runner.
"""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from parsec_python.Eigensolvers.lapack_random import LapackRandom
from parsec_python.acceleration.Eigensolvers.chebyshev import subspace_filter_blocks, uniform_filter_blocks
from parsec_python.acceleration.Eigensolvers.distributed_state import (
    ColumnLayout,
    SectorDeviceGroup,
    interleaved_ranges,
)
from parsec_python.acceleration.Eigensolvers.mpi_shared_basis import (
    _RowExchange,
    _skip,
    exchange_bytes,
    row_edges,
    shared_ritz_route,
    shared_transport,
)
from parsec_python.acceleration.benchmarks.mpi_full_scf import _ranks_per_node_of_launch
from parsec_python.acceleration.experimental.mpi_scf import MPISCFError, MPISectorContext, sector_device_groups
from parsec_python.acceleration.tests.test_mpi_domain import _Comm, _World


class SharedSectorAssignmentTests(unittest.TestCase):
    def test_every_rank_owns_the_one_sector_on_its_first_device(self):
        for rank in range(4):
            self.assertEqual(sector_device_groups(1, 4, rank, (0,), shared=True), {0: (0,)})
            self.assertEqual(sector_device_groups(1, 4, rank, (2, 3), shared=True), {0: (2,)})
        # Several sectors: the group of consecutive ranks of each (8 ranks, 4 sectors: two ranks each).
        self.assertEqual(sector_device_groups(4, 8, 3, (0,), shared=True), {1: (0,)})
        with self.assertRaisesRegex(ValueError, "at least one rank per sector"):
            sector_device_groups(4, 3, 0, (0,), shared=True)
        # Without the switch the former rule still refuses more ranks than sectors.
        with self.assertRaises(ValueError):
            sector_device_groups(1, 4, 0, (0,))

    def test_the_context_shares_one_sector_among_several_ranks(self):
        for size, representations, shared in ((4, 1, True), (1, 1, False), (2, 4, False)):
            world = _World(size)

            def configure(rank):
                context = MPISectorContext(_Comm(world, rank))
                groups = context.configure(representations, (0,) if representations == 1 else (0, 1))
                return context.shared, context.owned_sectors, groups

            with ThreadPoolExecutor(max_workers=size) as pool:
                results = [future.result(timeout=25) for future in [pool.submit(configure, r) for r in range(size)]]
            for flag, owned, groups in results:
                self.assertEqual(flag, shared)
                if shared:
                    self.assertEqual(owned, (0,))
                    self.assertEqual(groups, {0: (0,)})

    def test_more_ranks_share_several_sectors_in_disjoint_groups_with_one_gpu_per_rank(self):
        from parsec_python.acceleration.experimental.mpi_scf import sector_rank_groups
        from parsec_python.acceleration.tests.thread_mpi import run_ranks

        for size, sectors in ((3, 2), (8, 4), (11, 4), (16, 4)):
            expected = sector_rank_groups(sectors, size)

            def configure(ctx):
                context = MPISectorContext(ctx.comm)
                context.gpu_per_rank = True
                context.configure(sectors, (0,))
                self.assertTrue(context.shared)
                self.assertEqual(len(context.owned_sectors), 1)
                sector = context.owned_sectors[0]
                self.assertEqual(tuple(context.sector_comm.allgather(ctx.rank)), expected[sector])
                self.assertEqual(context.sector_owners, tuple(group[0] for group in expected))
                return sector

            with self.subTest(size=size, sectors=sectors):
                result = run_ranks(size, configure)
                self.assertEqual(sorted(result), sorted(s for s, group in enumerate(expected) for _ in group))

    def test_rank_groups_balance_all_ranks_without_empty_sectors(self):
        from parsec_python.acceleration.experimental.mpi_scf import sector_rank_groups

        for sectors in (1, 2, 4, 8):
            for size in (1, 3, 8, 17, 64):
                groups = sector_rank_groups(sectors, size)
                self.assertEqual(len(groups), sectors)
                self.assertTrue(all(groups))
                if size >= sectors:
                    self.assertEqual([r for group in groups for r in group], list(range(size)))
                    self.assertLessEqual(max(map(len, groups)) - min(map(len, groups)), 1)
                else:
                    self.assertEqual(groups, tuple((s % size,) for s in range(sectors)))

    def test_sector_values_are_merged_once_and_the_states_stay_on_their_ranks(self):
        from dataclasses import dataclass

        import numpy as np

        from parsec_python.acceleration.tests.thread_mpi import run_ranks

        @dataclass
        class Result:
            eigenvalues: object
            vectors: object
            state: object
            handover: object = None

        def run(ctx):
            context = MPISectorContext(ctx.comm)
            context.gpu_per_rank = True
            context.configure(4, (0,))
            sector = context.owned_sectors[0]
            local = Result(np.array([sector + 0.5]), object(), object())
            context._apply = lambda *args: {sector: local}
            merged = context._execute_counted(None, "solve", {"representations": (0, 1, 2, 3)}, None)
            if ctx.rank == 0:
                self.assertEqual(set(merged), {0, 1, 2, 3})
                self.assertIs(merged[0], local)
                for index in (1, 2, 3):
                    np.testing.assert_array_equal(merged[index].eigenvalues, [index + 0.5])
                    self.assertIsNone(merged[index].vectors)
                    self.assertIsNone(merged[index].state)
            else:
                self.assertIsNone(merged)

        run_ranks(11, run)

    def test_more_ranks_than_several_sectors_still_fails_with_one_rank_per_node(self):
        world = _World(3)

        def configure(rank):
            context = MPISectorContext(_Comm(world, rank))
            with self.assertRaises(MPISCFError):
                context.configure(2, (0,))

        with ThreadPoolExecutor(max_workers=3) as pool:
            for future in [pool.submit(configure, r) for r in range(3)]:
                future.result(timeout=25)


class ExchangeRoundTests(unittest.TestCase):
    def test_row_blocks_cover_the_rows_once(self):
        for rows, size in ((10, 4), (10007, 16), (3, 4)):
            edges = row_edges(rows, size)
            self.assertEqual(edges[0], 0)
            self.assertEqual(edges[-1], rows)
            heights = [b - a for a, b in zip(edges, edges[1:])]
            self.assertLessEqual(max(heights) - min(heights), 1)

    def test_rounds_move_every_column_of_every_rank_once(self):
        blocks = uniform_filter_blocks(203, 6, 10)
        layout = ColumnLayout(interleaved_ranges(blocks, 4))
        for width in (1, 7, 24, 1000):
            plan = _RowExchange(SimpleNamespace(size=4, rank=1), layout, 10007, width)
            moved = [0] * 4
            for step in range(plan.rounds):
                for rank, count in enumerate(plan.counts(step)):
                    moved[rank] += count
            self.assertEqual(moved, list(layout.widths))
            self.assertEqual(plan.own, row_edges(10007, 4)[2] - row_edges(10007, 4)[1])

    def test_the_later_plans_keep_whole_blocks_on_every_rank(self):
        # The layout of the first solve serves the later passes and every trimmed count.
        blocks = uniform_filter_blocks(1752, 6, 30)
        layout = ColumnLayout(interleaved_ranges(blocks, 16))
        for count in (1752, 1750, 1000, 997):
            leading = layout.leading(count)
            later = subspace_filter_blocks(count, 6, 15, 3)
            self.assertIsNotNone(SectorDeviceGroup._whole_block_partitions(leading, later), count)

    def test_skipping_the_stream_reaches_the_seed_of_the_drawn_values(self):
        drawn = LapackRandom()
        drawn.uniform_0_1(12345)
        self.assertEqual(tuple(_skip(LapackRandom().seed, 12345)), tuple(drawn.seed))

    def test_the_block_storage_moves_columns_to_rows_and_back_in_place(self):
        """Every rank's memory as one flat array: the moves of the block route never overwrite what they still need."""
        import numpy as np

        cases = []
        blocks = uniform_filter_blocks(203, 6, 10)
        for size in (3, 4):
            cases.append((1013, ColumnLayout(interleaved_ranges(blocks, size)), size))
        # Uneven contiguous shares, an empty rank and a trimmed layout.
        cases.append((517, ColumnLayout(((0, 40), (40, 41), (41, 101), (101, 101))), 4))
        cases.append((517, ColumnLayout(interleaved_ranges(blocks, 4)).leading(150), 4))
        for rows, layout, size in cases:
            states = layout.columns
            basis = np.random.default_rng(size).standard_normal((rows, states))
            for width in (1, 3, 11, 64, 1000):
                with self.subTest(rows=rows, size=size, width=width, widths=layout.widths):
                    plans = [_RowExchange(SimpleNamespace(size=size, rank=r), layout, rows, width) for r in range(size)]
                    memory, columns, row_blocks = [], [], []
                    for rank, plan in enumerate(plans):
                        offset, capacity = plan.block_storage()
                        flat = np.full(capacity, np.nan)
                        local = flat[: rows * layout.widths[rank]].reshape((layout.widths[rank], rows)).T
                        for column, start, count in layout.spans(rank):
                            local[:, start : start + count] = basis[:, column : column + count]
                        memory.append(flat)
                        columns.append(local)
                        row_blocks.append(flat[offset : offset + plan.own * states].reshape((states, plan.own)).T)
                    order, starts = plans[0].round_order()

                    def exchange(sends, counts):
                        # sends[r]: (buffer, counts per destination); returns what every rank receives, by source.
                        received = []
                        for target in range(size):
                            pieces = []
                            for source in range(size):
                                buffer, sent = sends[source]
                                first = sum(sent[:target])
                                pieces.append(buffer[first : first + sent[target]])
                            received.append(np.concatenate(pieces) if pieces else np.zeros(0))
                        return received

                    for step in reversed(range(plans[0].rounds)):
                        sends = []
                        for rank, plan in enumerate(plans):
                            send, send_counts, _receive, _counts = plan.pack_columns(np, columns[rank], step,
                                                                                    receive=np.zeros(1))
                            sends.append((send, send_counts))
                        for rank, piece in enumerate(exchange(sends, None)):
                            region = row_blocks[rank].T[starts[step] : starts[step + 1]].reshape(-1)
                            region[: piece.size] = piece
                    for rank, plan in enumerate(plans):
                        edges = row_edges(rows, size)
                        expected = basis[edges[rank] : edges[rank + 1]][:, order]
                        np.testing.assert_array_equal(row_blocks[rank], expected)
                    for step in range(plans[0].rounds):
                        sends = []
                        for rank, plan in enumerate(plans):
                            counts = plan.counts(step)
                            region = row_blocks[rank].T[starts[step] : starts[step + 1]].reshape(-1)
                            sends.append((region.copy(), [plan.own * c for c in counts]))
                        for rank, piece in enumerate(exchange(sends, None)):
                            plans[rank].unpack_columns(piece, step, columns[rank])
                    for rank in range(size):
                        for column, start, count in layout.spans(rank):
                            np.testing.assert_array_equal(columns[rank][:, start : start + count],
                                                          basis[:, column : column + count])


class BasisAllocationReuseTests(unittest.TestCase):
    """``PARSEC_CUPY_SECTOR_BASIS_REUSE``: the basis of a sector solved again takes the allocation of the one it
    replaces (M2 of the backlog).

    A rank that owns two sectors of a large cell holds both their bases on its device (measured on 16 A100 at
    64,000 atoms: two shares of 36.97 GB and 4.9 GB of group buffers of an 85.09 GB card), and a growth of the
    spectral bracket gave the old allocation of one of them back to the driver and asked for a new one of nearly
    the same size: 36,734,976,000 B where the allocation just given up was 36,937,728,000 B.  Offered, that
    allocation serves the new basis and the driver is asked for nothing.
    """

    def setUp(self):
        # These are about the reuse alone: the room that one growth needs has its own test below, and with it
        # every allocation here would be the wider one.
        from parsec_python.acceleration.Eigensolvers.mpi_shared_basis import SECTOR_GROWTH_RESERVE_ENV

        self.enterContext(patch.dict(os.environ, {SECTOR_GROWTH_RESERVE_ENV: "off"}))

    def _group(self, route="rows", width=4, size=3, rank=0):
        from parsec_python.acceleration.Eigensolvers.mpi_shared_basis import MPIShardGroup

        group = object.__new__(MPIShardGroup)
        group.rank, group.size = rank, size
        group.devices = tuple(range(size))
        group.device = 0
        group.local_devices = (0,)
        group.ritz_route = route
        group._offered = None
        group.reused_allocations = 0
        group._buffers = {}
        return group

    def _module(self, allocations):
        """A stand-in for CuPy that counts the allocations it is asked for and views the memory it is given."""

        from types import SimpleNamespace

        import numpy as np

        base = [1 << 40]

        class Memory:
            def __init__(self, elements):
                self.size = 8 * int(elements)
                self.ptr = base[0]
                base[0] += self.size + (1 << 20)

        class Pointer:
            def __init__(self, memory, offset=0):
                self.mem = memory
                self.ptr = memory.ptr + offset

        class Array:
            def __init__(self, shape, memptr):
                self.shape = tuple(int(value) for value in shape)
                self.size = int(np.prod(self.shape))
                self.nbytes = 8 * self.size
                self.ndim = len(self.shape)
                self.dtype = np.dtype(np.float64)
                self.data = memptr
                self.flags = SimpleNamespace(f_contiguous=True)

        def empty(shape, dtype=None, order="F"):
            shape = (shape,) if isinstance(shape, int) else tuple(shape)
            allocations.append(int(np.prod(shape)))
            return Array(shape, Pointer(Memory(int(np.prod(shape)))))

        def ndarray(shape, dtype=None, memptr=None, order="F"):
            return Array(shape, memptr)

        return SimpleNamespace(empty=empty, ndarray=ndarray, float64=np.float64)

    def test_the_new_basis_takes_the_allocation_of_the_one_it_replaces(self):
        from parsec_python.acceleration.Eigensolvers import mpi_shared_basis

        allocations = []
        module = self._module(allocations)
        group = self._group()
        layout = ColumnLayout(((0, 4), (4, 8), (8, 12)))
        with patch.object(mpi_shared_basis, "require_cupy", lambda: (module, None)):
            first = group.allocate_columns(100, layout)
            self.assertEqual(allocations, [400])
            # The growth of this cell: the same rows, one column fewer for this rank.
            self.assertEqual(group.offer_basis_allocation(first), 400)
            grown = group.allocate_columns(100, ColumnLayout(((0, 3), (3, 7), (7, 11))))
            # Nothing was asked of the driver, and the new block lives at the address of the old allocation.
            self.assertEqual(allocations, [400])
            self.assertEqual(grown.data.ptr, first.data.ptr)
            self.assertEqual(grown.shape, (100, 3))
            self.assertEqual(group.reused_allocations, 1)
            # The offer is cleared by the allocation that took it: the next one allocates again.
            self.assertIsNone(group._offered)
            group.allocate_columns(100, layout)
            self.assertEqual(allocations, [400, 400])

    def test_a_basis_that_does_not_fit_the_old_allocation_falls_back_to_a_new_one(self):
        from parsec_python.acceleration.Eigensolvers import mpi_shared_basis

        allocations = []
        module = self._module(allocations)
        group = self._group()
        with patch.object(mpi_shared_basis, "require_cupy", lambda: (module, None)):
            first = group.allocate_columns(100, ColumnLayout(((0, 4), (4, 8), (8, 12))))
            self.assertEqual(group.offer_basis_allocation(first), 400)
            # A growth that really grows beyond the room of the old allocation: six columns of 100 rows.
            grown = group.allocate_columns(100, ColumnLayout(((0, 6), (6, 12), (12, 18))))
            self.assertEqual(allocations, [400, 600])
            self.assertNotEqual(grown.data.ptr, first.data.ptr)
            self.assertEqual(group.reused_allocations, 0)
            self.assertIsNone(group._offered)
            # So does a basis of more rows, which is what a new grid gives.
            self.assertEqual(group.offer_basis_allocation(first), 400)
            taller = group.allocate_columns(200, ColumnLayout(((0, 4), (4, 8), (8, 12))))
            self.assertEqual(allocations, [400, 600, 800])
            self.assertNotEqual(taller.data.ptr, first.data.ptr)

    def test_the_switch_and_what_cannot_be_offered(self):
        from parsec_python.acceleration.Eigensolvers import mpi_shared_basis
        from parsec_python.acceleration.Eigensolvers.mpi_shared_basis import (
            SECTOR_BASIS_REUSE_ENV, sector_basis_reuse_setting,
        )

        for value, expected in (("off", "off"), (" AUTO ", "auto"), ("", "auto")):
            with patch.dict(os.environ, {SECTOR_BASIS_REUSE_ENV: value}):
                self.assertEqual(sector_basis_reuse_setting(), expected)
        with patch.dict(os.environ, {SECTOR_BASIS_REUSE_ENV: "yes"}):
            with self.assertRaisesRegex(ValueError, "must be auto or off"):
                sector_basis_reuse_setting()
        allocations = []
        module = self._module(allocations)
        group = self._group()
        layout = ColumnLayout(((0, 4), (4, 8), (8, 12)))
        with patch.object(mpi_shared_basis, "require_cupy", lambda: (module, None)):
            first = group.allocate_columns(100, layout)
            # Off: nothing is offered and the next basis is a new allocation.
            with patch.dict(os.environ, {SECTOR_BASIS_REUSE_ENV: "off"}):
                self.assertEqual(group.offer_basis_allocation(first), 0)
            self.assertIsNone(group._offered)
            with patch.object(mpi_shared_basis, "require_cupy", lambda: (module, None)):
                group.allocate_columns(100, layout)
            self.assertEqual(allocations, [400, 400])
            # Nothing to offer: no block, and a block whose memory cannot be read (a host array).
            import numpy as np

            self.assertEqual(group.offer_basis_allocation(None), 0)
            self.assertEqual(group.offer_basis_allocation(np.zeros((4, 4), order="F")), 0)
            self.assertIsNone(group._offered)


class GrowthReserveTests(unittest.TestCase):
    """``PARSEC_CUPY_SECTOR_GROWTH_RESERVE``: the room that one growth of the spectral bracket needs.

    The reuse above succeeds only where the allocation of the old basis holds the grown one, and the room that a
    layout happens to leave is 0 to 26 columns: on the 64,000-atom cell of M2 two of the growing sectors asked
    for three and five columns more than their allocation held and fell back to a block of their own, which the
    card could not give.  The room is the solver's own growth law and not a number of this cell.
    """

    def test_the_room_is_the_law_of_the_solver(self):
        from parsec_python.acceleration.Eigensolvers.mpi_shared_basis import growth_reserve_columns
        from parsec_python.acceleration.Eigensolvers.symmetry import regrown_count

        # A rank of the 64,000-atom cell holds 1,313 of the 3,938 states of its sector, over three ranks; the
        # growth asks for regrown_count(3938, 6) = 4,023 states, 1,341 columns a rank -- 28 more than it holds.
        self.assertEqual(regrown_count(3938, 6), 4023)
        reserve = growth_reserve_columns(1313, 6, 3, True)
        self.assertGreaterEqual(1313 + reserve, -(-4023 // 3))
        self.assertEqual(reserve, 30)
        # It is of the order of the 2 % of the law, and the layout of that cell already left 25 columns of it,
        # so the allocation grows by five columns of 1,338: 0.4 %.
        self.assertLess(reserve, 0.025 * 1313 + 4)
        # The share of any count behind that width is covered, whatever the rounding of the two shares.
        for count in range(3 * 1313 - 2, 3 * 1313 + 1):
            self.assertGreaterEqual(1313 + reserve, -(-regrown_count(count, 6) // 3))
        # One device, and a width that no growth can divide: the law holds there too.
        self.assertGreaterEqual(100 + growth_reserve_columns(100, 6, 1, True), regrown_count(100, 6))
        self.assertEqual(growth_reserve_columns(0, 6, 3, True), 0)
        # And no room at all for a sector that keeps its full margin: its growth is by half, which no reserve
        # carries, so a run whose margins are not cut allocates what it allocates today.
        self.assertEqual(growth_reserve_columns(1313, 6, 3, False), 0)
        self.assertEqual(growth_reserve_columns(1313, 6, 3), 30)

    def test_the_switch_and_the_default_increment(self):
        from parsec_python.acceleration.Eigensolvers.mpi_shared_basis import (
            DEFAULT_GROWTH_INCREMENT, SECTOR_GROWTH_RESERVE_ENV, growth_reserve_columns,
            sector_growth_reserve_setting,
        )

        for value, expected in (("off", "off"), (" AUTO ", "auto"), ("", "auto")):
            with patch.dict(os.environ, {SECTOR_GROWTH_RESERVE_ENV: value}):
                self.assertEqual(sector_growth_reserve_setting(), expected)
        with patch.dict(os.environ, {SECTOR_GROWTH_RESERVE_ENV: "yes"}):
            with self.assertRaisesRegex(ValueError, "must be auto or off"):
                sector_growth_reserve_setting()
        with patch.dict(os.environ, {SECTOR_GROWTH_RESERVE_ENV: "off"}):
            self.assertEqual(growth_reserve_columns(1313, 6, 3, True), 0)
        # The default increment is the input's subspace buffer, and a buffer of none still leaves a column.
        self.assertEqual(DEFAULT_GROWTH_INCREMENT, 6)
        self.assertGreaterEqual(growth_reserve_columns(1313, 0, 3, True), 1)

    def test_an_allocation_carries_the_room_and_the_first_solve_hands_in_the_buffer(self):
        import inspect

        from parsec_python.acceleration.Eigensolvers import distributed_state, mpi_shared_basis

        source = inspect.getsource(mpi_shared_basis.MPIShardGroup.allocate_columns)
        self.assertIn("wanted = max(needed, self.growth_storage(rows, layout))", source)
        self.assertIn('bool(getattr(self, "growth_reserve_wanted", False))',
                      inspect.getsource(mpi_shared_basis.MPIShardGroup.growth_storage))
        # The offer is tested against what this basis needs, with no reserve of its own in it.
        self.assertIn("if offered is not None and needed and offered[1] >= needed:", source)
        # The subspace buffer of the run does NOT come from the settings of a sector solve, which carry zero
        # (symmetry: sector_settings = replace(settings, safety_buffer=0)); it reaches the group from the margin
        # fitting of the run, which is also what says whether the margin was cut.
        self.assertNotIn("group.growth_increment = int(getattr(settings",
                         inspect.getsource(distributed_state))
        from parsec_python.acceleration.Eigensolvers import symmetry

        marker = inspect.getsource(symmetry.CuPySymmetrySCFEigensolver._mark_growth_reserve)
        self.assertIn("group.growth_reserve_wanted = bool(int(representation) in cut)", marker)
        self.assertIn("group.growth_increment = increment", marker)
        remember = inspect.getsource(symmetry.CuPySymmetrySCFEigensolver._remember_margin_fraction)
        self.assertIn("self._growth_increment = max(1, int(increment))", remember)
        self.assertIn("self._mark_growth_reserve(representation)",
                      inspect.getsource(symmetry.CuPySymmetrySCFEigensolver._run_one_sector))


class GrowthServedInPlaceTests(unittest.TestCase):
    """The two calls must agree: what the first allocation is given is what the grown basis asks for.

    The first run of the reserve served two sectors of the 64,000-atom cell in place and
    ran out of memory on three ranks of two others, because the grown call asked the old allocation to hold the
    grown columns **plus a reserve for a further growth** and plus the storage of the grown layout: 1,373
    columns against the 1,368 the first allocation had.  Since then the offer is tested against what the basis
    itself needs and a new allocation carries the storage of the layout after one growth, both from the same
    law, so the test below walks every rank of a group from the first width to the grown one and the offer is
    taken every time.
    """

    ROWS = 3_456_000

    def _module(self, allocations):
        return BasisAllocationReuseTests._module(self, allocations)

    def _group(self, size, rank, increment=6, route="block"):
        from parsec_python.acceleration.Eigensolvers.mpi_shared_basis import MPIShardGroup

        group = object.__new__(MPIShardGroup)
        group.rank, group.size = rank, size
        group.devices = tuple(range(size))
        group.device = 0
        group.local_devices = (0,)
        group.ritz_route = route
        group._offered = None
        group.reused_allocations = 0
        group.reserved_columns = 0
        group.growth_increment = increment
        group.growth_reserve_wanted = True
        group._buffers = {}
        return group

    @staticmethod
    def _layout(count, size):
        from parsec_python.acceleration.Eigensolvers.distributed_state import ColumnLayout

        width = -(-int(count) // int(size))
        edges = [min(int(count), index * width) for index in range(int(size) + 1)]
        edges[-1] = int(count)
        return ColumnLayout(tuple(zip(edges[:-1], edges[1:])))

    def _walk(self, count, size, increment=6, route="block"):
        """Allocate at ``count``, offer, allocate at the grown count: the columns each call asked the driver for."""

        from parsec_python.acceleration.Eigensolvers import mpi_shared_basis
        from parsec_python.acceleration.Eigensolvers.symmetry import regrown_count

        grown = regrown_count(count, increment)
        asked = []
        for rank in range(size):
            allocations = []
            module = self._module(allocations)
            group = self._group(size, rank, increment, route)
            with patch.object(mpi_shared_basis, "require_cupy", lambda: (module, None)):
                first = group.allocate_columns(self.ROWS, self._layout(count, size))
                self.assertEqual(group.offer_basis_allocation(first), allocations[0])
                second = group.allocate_columns(self.ROWS, self._layout(grown, size))
                self.assertEqual(group.reused_allocations, 1, f"rank {rank} of {size} did not take the offer")
                self.assertEqual(second.data.ptr, first.data.ptr)
                self.assertEqual(len(allocations), 1, f"rank {rank} of {size} asked the driver twice")
            asked.append(allocations[0] // self.ROWS)
        return grown, asked

    def test_every_rank_of_the_cells_sectors_takes_the_offer(self):
        # The four growing sectors of the 64,000-atom cell, each shared by three ranks, with the counts from the
        # run's own notes and refusals (3,938 -> 4,023, 3,905 -> 3,990, 3,901 -> 3,986, 3,923 -> 4,008).
        for count, expected in ((3938, 4023), (3905, 3990), (3901, 3986), (3923, 4008)):
            with self.subTest(count=count):
                grown, asked = self._walk(count, 3)
                self.assertEqual(grown, expected)
                # Every allocation holds the grown share of its rank, and no more than a few columns above it.
                share = -(-grown // 3)
                self.assertTrue(all(share <= columns <= share + 40 for columns in asked), (asked, share))
        # The two sectors that have two ranks each, and the one sector of a cell without symmetry on sixteen.
        for size in (2, 3, 16):
            with self.subTest(size=size):
                self._walk(3938, size)
        # Counts that no rank count divides, and a subspace buffer of another size.
        for count in (3937, 3939, 4000, 101):
            with self.subTest(count=count):
                self._walk(count, 3)
        for increment in (1, 6, 20):
            with self.subTest(increment=increment):
                self._walk(3938, 3, increment=increment)
        # The routes that keep the columns alone take the offer as well.
        self._walk(3938, 3, route="rows")

    def test_what_the_reserve_costs_on_the_cell(self):
        # One rank's share of the 64,000-atom cell: 1,338 columns today, 1,366 with the room of one growth.
        from parsec_python.acceleration.Eigensolvers import mpi_shared_basis
        from parsec_python.acceleration.Eigensolvers.mpi_shared_basis import SECTOR_GROWTH_RESERVE_ENV

        today, reserved = [], []
        for store, environment in ((today, {SECTOR_GROWTH_RESERVE_ENV: "off"}), (reserved, {})):
            allocations = []
            module = self._module(allocations)
            group = self._group(3, 0)
            with patch.dict(os.environ, environment),                     patch.object(mpi_shared_basis, "require_cupy", lambda: (module, None)):
                group.allocate_columns(self.ROWS, self._layout(3938, 3))
            store.append(allocations[0] // self.ROWS)
        # The synthetic layout here has equal shares, where a row block needs no room of its own, so the two
        # numbers are the columns alone: 1,313 today and 30 more with the room of one growth (the growth of a
        # share, 29 columns, and the one column that covers the rounding of the grown layout).
        self.assertEqual(today, [1313])
        self.assertEqual(reserved, [1343])
        self.assertEqual(reserved[0] - today[0], -(-(4023 - 3938) // 3) + 1)
        # On the run's own layout, whose shares differ and whose row block therefore takes 25 columns of room,
        # the same rule gives 1,369 columns where today's allocation holds 1,338: 31 columns, 2.3 % of a block,
        # 0.86 GB a block and 1.71 GB on a card that holds two of them.  Two blocks and the group's buffers then
        # stand at 80.7 GB of the 85.09 a card has -- which is where the run that failed stood through its whole
        # first step (80.5 to 80.8 GB), so the room is inside what the cell has to spare.
        self.assertAlmostEqual(31 * self.ROWS * 8 / 1e9, 0.857, places=3)
        self.assertAlmostEqual((2 * 1369 * self.ROWS * 8 + 4.9e9) / 1e9, 80.6, places=1)


class GrowthReserveThroughTheRunnerTests(unittest.TestCase):
    """The whole way from the margin fitting to the two allocations, as the runner walks it.

    The unit tests above hand ``allocate_columns`` its inputs; the run does not.  ``_fit_sector_margins`` runs on
    the root alone and fills ``_margin_cut`` there, while a worker only answers the ``sector_margin`` command
    with the fraction of its own devices -- and kept nothing of it before 2026-12-07.  So on every worker the
    room of one growth was "not worth taking", the first bases were allocated without it, and the growths of the
    64,000-atom cell were refused for want of three to five columns (2.7 node-hours).  This test
    walks the real pieces: the command handler of the runner, the mark it leaves on the group, and the two
    allocations of every rank of this cell's placement.
    """

    ROWS = 3_456_000
    #: The placement of the 64,000-atom cell (its parsec.out): ten weighted sectors over sixteen ranks.
    PLACEMENT = {4: (0, 1), 0: (2, 3, 4), 6: (2, 3, 4), 1: (5, 6, 7), 7: (5, 6, 7), 2: (8, 9, 10),
                 8: (8, 9, 10), 3: (11, 12, 13), 9: (11, 12, 13), 5: (14, 15)}
    #: The first counts of its growing sectors and the counts their growth asked for (the run's own notes).
    COUNTS = {1: (3938, 4023), 3: (3923, 4008), 0: (3981, 3990), 2: (3977, 3986)}

    def _solver(self, rank, groups):
        from parsec_python.acceleration.Eigensolvers.symmetry import CuPySymmetrySCFEigensolver

        solver = object.__new__(CuPySymmetrySCFEigensolver)
        solver._owned_representations = tuple(sorted(groups))
        solver._operators = [
            SimpleNamespace(_mpi_shared_group=groups[sector]) if sector in groups else None
            for sector in range(10)
        ]
        return solver

    def _group(self, size, rank):
        from parsec_python.acceleration.Eigensolvers.mpi_shared_basis import MPIShardGroup

        group = object.__new__(MPIShardGroup)
        group.rank, group.size = rank, size
        group.devices = tuple(range(size))
        group.device = 0
        group.local_devices = (0,)
        group.ritz_route = "block"
        group._offered = None
        group.reused_allocations = 0
        group.reserved_columns = 0
        group.growth_increment = 0   # as a rank starts: the run's own value arrives with the margin fitting
        group.growth_reserve_wanted = False
        group.sector = None
        group._allocation_said = True   # the line of a first allocation is tested separately
        group._buffers = {}
        return group

    def test_every_rank_of_the_cells_placement_serves_its_growth_in_place(self):
        import io
        from contextlib import redirect_stderr

        from parsec_python.acceleration.Eigensolvers import mpi_shared_basis
        from parsec_python.acceleration.experimental.mpi_scf import MPISectorContext

        walk = GrowthServedInPlaceTests
        for sector, (count, grown) in self.COUNTS.items():
            ranks = self.PLACEMENT[sector]
            for rank in ranks:
                with self.subTest(sector=sector, rank=rank):
                    group = self._group(len(ranks), ranks.index(rank))
                    solver = self._solver(rank, {sector: group})
                    # The command of the runner, as the root's margin fitting asks it of this rank: its devices
                    # hold six tenths of the margin, so the counts of its sectors are cut.
                    context = object.__new__(MPISectorContext)
                    with patch.object(type(solver), "_margin_fraction_local", lambda *_a, **_k: 0.6):
                        answer = context._apply(solver, "sector_margin", ([0] * 10, [count] * 10, 6), None)
                    self.assertAlmostEqual(answer, 0.6)
                    self.assertIn(sector, getattr(solver, "_margin_cut", {}))
                    # The solve of the sector marks its group, and then the two allocations must agree.
                    solver._mark_growth_reserve(sector)
                    self.assertTrue(group.growth_reserve_wanted)
                    self.assertEqual(group.sector, sector)
                    # The subspace buffer of the run travelled with the fraction, so the room is the law's.
                    self.assertEqual(group.growth_increment, 6)
                    allocations = []
                    module = walk._module(self, allocations)
                    with patch.object(mpi_shared_basis, "require_cupy", lambda: (module, None)):
                        stream = io.StringIO()
                        with redirect_stderr(stream):
                            first = group.allocate_columns(self.ROWS, walk._layout(count, len(ranks)))
                            group.offer_basis_allocation(first)
                            second = group.allocate_columns(self.ROWS, walk._layout(grown, len(ranks)))
                    self.assertEqual(group.reused_allocations, 1,
                                     f"sector {sector} rank {rank} did not take the offer")
                    self.assertEqual(second.data.ptr, first.data.ptr)
                    self.assertEqual(len(allocations), 1)

    def test_a_rank_that_keeps_its_full_margin_records_nothing(self):
        from parsec_python.acceleration.experimental.mpi_scf import MPISectorContext

        group = self._group(3, 0)
        solver = self._solver(5, {1: group})
        context = object.__new__(MPISectorContext)
        with patch.object(type(solver), "_margin_fraction_local", lambda *_a, **_k: 1.0):
            self.assertAlmostEqual(context._apply(solver, "sector_margin", ([0] * 10, [3938] * 10, 6), None), 1.0)
        self.assertEqual(getattr(solver, "_margin_cut", {}), {})
        solver._mark_growth_reserve(1)
        self.assertFalse(group.growth_reserve_wanted)

    def test_the_first_allocation_of_a_share_says_what_it_holds(self):
        import io
        from contextlib import redirect_stderr

        from parsec_python.acceleration.Eigensolvers import mpi_shared_basis

        walk = GrowthServedInPlaceTests
        for wanted, expected in ((True, "taken"), (False, "not taken")):
            group = self._group(3, 0)
            group.growth_reserve_wanted = wanted
            group.sector = 1
            group.growth_increment = 6   # as the margin fitting of the run told it
            group._allocation_said = False
            allocations = []
            module = walk._module(self, allocations)
            with patch.object(mpi_shared_basis, "require_cupy", lambda: (module, None)):
                stream = io.StringIO()
                with redirect_stderr(stream):
                    group.allocate_columns(self.ROWS, walk._layout(3938, 3))
                    group.allocate_columns(self.ROWS, walk._layout(3938, 3))
            text = stream.getvalue()
            self.assertEqual(text.count("NOTE: sector 1 on rank 0 of 3 allocates"), 1, text)
            self.assertIn(f"the room of one growth {expected}", text)
            self.assertIn("subspace buffer 6", text)
            if wanted:
                # 30 columns with the buffer of the run, where a buffer of zero would reserve 28: the law is
                # the increment and 2 % of the count (a run printed "subspace buffer 0").
                self.assertIn("allocates 1343 columns for its 1313 (30 of room)", text)
            self.assertIn("of room)", text)


class BasisAllocationReuseOnADeviceTests(unittest.TestCase):
    """The same reuse on a real device: the memory of the replaced basis serves the new one and the pool is
    asked for nothing (``PARSEC_CUPY_SECTOR_BASIS_REUSE``)."""

    def setUp(self):
        from parsec_python.acceleration.backends.cupy import cupy_available
        from parsec_python.acceleration.Eigensolvers.mpi_shared_basis import SECTOR_GROWTH_RESERVE_ENV

        if not cupy_available():
            self.skipTest("CuPy and a CUDA device are required")
        # As above: the reuse alone, so that the addresses and the pool's bytes are those of the plain blocks.
        self.enterContext(patch.dict(os.environ, {SECTOR_GROWTH_RESERVE_ENV: "off"}))

    def _group(self):
        from parsec_python.acceleration.Eigensolvers.mpi_shared_basis import MPIShardGroup

        group = object.__new__(MPIShardGroup)
        group.rank, group.size = 0, 1
        group.devices = (0,)
        group.device = 0
        group.local_devices = (0,)
        group.ritz_route = "rows"
        group._offered = None
        group.reused_allocations = 0
        group._buffers = {}
        return group

    def test_the_replacement_keeps_the_address_and_the_pool_does_not_grow(self):
        import cupy as cp

        group = self._group()
        pool = cp.get_default_memory_pool()
        with cp.cuda.Device(0):
            pool.free_all_blocks()
            first = group.allocate_columns(4096, ColumnLayout(((0, 8),)))
            first[...] = 1.0
            cp.cuda.get_current_stream().synchronize()
            address, held = int(first.data.ptr), int(pool.total_bytes())
            self.assertEqual(group.offer_basis_allocation(first), 4096 * 8)
            # The basis itself is gone; the offer holds its memory, as the window between the two does.
            del first
            grown = group.allocate_columns(4096, ColumnLayout(((0, 7),)))
            self.assertEqual(int(grown.data.ptr), address)
            self.assertEqual(int(pool.total_bytes()), held)
            self.assertEqual(group.reused_allocations, 1)
            self.assertIsNone(group._offered)
            # It is an ordinary basis: every column of it is written before it is read.
            grown[...] = 2.0
            cp.cuda.get_current_stream().synchronize()
            self.assertTrue(bool((grown == 2.0).all()))
            # One that does not fit comes from the pool, at another address.
            self.assertEqual(group.offer_basis_allocation(grown), 4096 * 8)
            wider = group.allocate_columns(4096, ColumnLayout(((0, 12),)))
            self.assertNotEqual(int(wider.data.ptr), address)
            self.assertEqual(group.reused_allocations, 1)
            del grown, wider
            pool.free_all_blocks()


class SettingTests(unittest.TestCase):
    def test_transport_and_buffer_settings(self):
        with patch.dict(os.environ, {"MPICH_GPU_SUPPORT_ENABLED": "1"}, clear=False):
            os.environ.pop("PARSEC_MPI_SHARED_TRANSPORT", None)
            self.assertEqual(shared_transport(), "cuda")
        with patch.dict(os.environ, {"MPICH_GPU_SUPPORT_ENABLED": "0", "PARSEC_MPI_SHARED_TRANSPORT": "auto"}):
            self.assertEqual(shared_transport(), "host")
        with patch.dict(os.environ, {"PARSEC_MPI_SHARED_TRANSPORT": "fast"}):
            with self.assertRaisesRegex(ValueError, "auto, cuda or host"):
                shared_transport()
        with patch.dict(os.environ, {"PARSEC_MPI_SHARED_EXCHANGE_BYTES": "4096"}):
            self.assertEqual(exchange_bytes(), 4096)
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PARSEC_MPI_SHARED_RITZ", None)
            # auto: the route of the group, the two row blocks unless it names rounds (a periodic cell).
            self.assertEqual(shared_ritz_route(), "rows")
            self.assertEqual(shared_ritz_route("rounds"), "rounds")
            with self.assertRaisesRegex(ValueError, "rows, rounds or block"):
                shared_ritz_route("slabs")
        for value, default, expected in (("rounds", "rows", "rounds"), ("rows", "rounds", "rows"),
                                         ("auto", "rounds", "rounds"), ("auto", "rows", "rows")):
            with patch.dict(os.environ, {"PARSEC_MPI_SHARED_RITZ": value}):
                self.assertEqual(shared_ritz_route(default), expected)
        with patch.dict(os.environ, {"PARSEC_MPI_SHARED_RITZ": "slabs"}):
            with self.assertRaisesRegex(ValueError, "auto, rows, rounds or block"):
                shared_ritz_route()

    def test_ranks_per_node_of_the_launch(self):
        for value, expected in (("4", 4), ("4(x2)", 4), ("1", 1), ("2,1", 2), ("", 1), ("x", 1)):
            with patch.dict(os.environ, {"SLURM_NTASKS_PER_NODE": value}):
                self.assertEqual(_ranks_per_node_of_launch(), expected)
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SLURM_NTASKS_PER_NODE", None)
            self.assertEqual(_ranks_per_node_of_launch(), 1)


class _ThreadWorld:
    """Ranks as threads of one process: the collectives of :class:`MPIShardGroup` on host buffers."""

    def __init__(self, size):
        import threading

        self.size = size
        self.barrier = threading.Barrier(size, timeout=60)
        self.slots = [None] * size
        self.condition = threading.Condition()
        self.messages = {}

    def post(self, key, value):
        with self.condition:
            self.messages.setdefault(key, []).append(value)
            self.condition.notify_all()

    def take(self, key):
        with self.condition:
            if not self.condition.wait_for(lambda: self.messages.get(key), timeout=60):
                raise TimeoutError(f"no message {key}")
            return self.messages[key].pop(0)

    def share(self, rank, value):
        self.slots[rank] = value
        self.barrier.wait()
        values = list(self.slots)
        self.barrier.wait()
        return values


class _ThreadComm:
    def __init__(self, world, rank):
        self.world, self.rank, self.size = world, rank, world.size

    def bcast(self, value, root=0):
        import copy

        return copy.deepcopy(self.world.share(self.rank, value)[root])

    def allreduce(self, value):
        return sum(self.world.share(self.rank, value))

    def send(self, value, dest, tag=0):
        import copy

        self.world.post((self.rank, dest, tag), copy.deepcopy(value))

    def recv(self, source, tag=0):
        return self.world.take((source, self.rank, tag))

    def Send(self, buffer, dest, tag=0):
        self.world.post((self.rank, dest, tag), buffer.copy())

    def Recv(self, buffer, source, tag=0):
        buffer[...] = self.world.take((source, self.rank, tag))

    def Bcast(self, buffer, root=0):
        buffer[...] = self.world.share(self.rank, buffer.copy())[root]

    def Allreduce(self, send, receive):
        values = self.world.share(self.rank, send.copy())
        total = values[0].copy()
        for value in values[1:]:
            total += value
        receive[...] = total

    def Alltoallv(self, send_spec, receive_spec):
        send, (send_counts, send_offsets) = send_spec[0], send_spec[1]
        receive, (receive_counts, receive_offsets) = receive_spec[0], receive_spec[1]
        shared = self.world.share(self.rank, (send.copy(), send_counts, send_offsets))
        for source, (buffer, counts, offsets) in enumerate(shared):
            count = int(counts[self.rank])
            if count != int(receive_counts[source]):
                raise RuntimeError("send and receive counts differ")
            start = int(receive_offsets[source])
            receive[start : start + count] = buffer[int(offsets[self.rank]) : int(offsets[self.rank]) + count]


class SharedRitzRouteValueTests(unittest.TestCase):
    def test_the_block_route_is_a_value_of_the_setting(self):
        with patch.dict(os.environ, {"PARSEC_MPI_SHARED_RITZ": "block"}):
            self.assertEqual(shared_ritz_route("rows"), "block")
        with patch.dict(os.environ, {"PARSEC_MPI_SHARED_RITZ": "auto"}):
            self.assertEqual(shared_ritz_route("block"), "block")
        with patch.dict(os.environ, {"PARSEC_MPI_SHARED_RITZ": "inplace"}):
            with self.assertRaises(ValueError):
                shared_ritz_route("rows")


class SharedRitzRoundsTests(unittest.TestCase):
    """The Rayleigh--Ritz step of a shared basis in rounds (PARSEC_MPI_SHARED_RITZ=rounds) against the two row
    blocks, with ranks as threads on one device and the host-staged transport."""

    rows, states, size = 1201, 97, 3

    def setUp(self):
        from parsec_python.acceleration.backends.cupy import cupy_available

        if not cupy_available():
            self.skipTest("CuPy and a CUDA device are required")
        import numpy as np
        import scipy.sparse as sp

        generator = np.random.default_rng(11)
        diagonal = generator.uniform(-2.0, 6.0, self.rows)
        off = generator.uniform(-1.0, 1.0, self.rows - 1)
        self.hamiltonian = sp.diags((off, diagonal, off), (-1, 0, 1), format="csr")
        self.matrix = generator.standard_normal((self.rows, self.states))

    def run_ranks(self, route, matrix, *, per_round=None, helper=None, failing_rank=None, world=None, padded=False,
                  orthonormal=False, eigh=None, settings=None):
        import cupy as cp
        import cupyx.scipy.sparse as csp
        import numpy as np

        from parsec_python.acceleration.Eigensolvers.mpi_shared_basis import MPIShardGroup, SharedBasis
        from parsec_python.acceleration.Eigensolvers.rayleigh_ritz import GeneralizedRitzStabilityError

        world = _ThreadWorld(self.size) if world is None else world
        blocks = uniform_filter_blocks(self.states, 6, 10)

        class Operator:
            def __init__(self, hamiltonian):
                self.effective_potential = cp.zeros(1)
                self.hamiltonian = csp.csr_matrix(hamiltonian)

            def apply_into(self, block, out):
                out[...] = self.hamiltonian @ block

        class Failing(Operator):
            def apply_into(self, block, out):
                raise RuntimeError("the operator of this rank failed")

        def run(rank):
            with cp.cuda.Device(0):
                operator = (Failing if rank == failing_rank else Operator)(self.hamiltonian)
                group = MPIShardGroup(_ThreadComm(world, rank), operator, transport="host")
                layout = group.column_layout(blocks)
                local = np.concatenate([matrix[:, c : c + n] for c, _o, n in layout.spans(rank)], axis=1)
                if padded:
                    block = group.allocate_columns(self.rows, layout)
                    block[...] = cp.asarray(local)
                else:
                    block = cp.asfortranarray(cp.asarray(local))
                basis = SharedBasis(group, block, layout)
                try:
                    if orthonormal:
                        values, rotated, _whitened = group.orthonormal_ritz(operator, basis, None)
                    else:
                        values, rotated, _whitened = group.ritz(operator, basis, stages=False)
                except GeneralizedRitzStabilityError as error:
                    return "refused", local, cp.asnumpy(error.filtered.local), layout, group.separate_row_blocks
                same = rotated.local.data.ptr == block.data.ptr
                plan = _RowExchange(group, layout, self.rows, group._round_width(self.rows))
                needed = int(SectorDeviceGroup._room(block) < plan.block_storage()[1])
                return (np.asarray(values), local, cp.asnumpy(rotated.local), layout,
                        (group.separate_row_blocks, same, needed), int(getattr(_whitened, "size", 0)))

        environment = {"PARSEC_MPI_SHARED_RITZ": route}
        if helper is not None:
            environment["PARSEC_CUPY_RITZ_CONDITION_HELPER"] = helper
        if eigh is not None:
            environment["PARSEC_MPI_SHARED_EIGH_HELPER"] = eigh
        environment.update(settings or {})
        if per_round is not None:
            environment["PARSEC_MPI_SHARED_EXCHANGE_BYTES"] = str(8 * self.rows * per_round)
        with patch.dict(os.environ, environment):
            if per_round is None:
                os.environ.pop("PARSEC_MPI_SHARED_EXCHANGE_BYTES", None)
            with ThreadPoolExecutor(self.size) as pool:
                return list(pool.map(run, range(self.size)))

    @staticmethod
    def whole(results):
        import numpy as np

        layout = results[0][3]
        basis = np.empty((results[0][2].shape[0], layout.columns))
        for rank, (_values, _local, rotated, _layout, _blocks, *_rest) in enumerate(results):
            for column, offset, count in layout.spans(rank):
                basis[:, column : column + count] = rotated[:, offset : offset + count]
        return basis

    def test_the_rounds_give_the_ritz_pairs_of_the_two_row_blocks(self):
        import numpy as np
        from scipy.linalg import eigh

        overlap = self.matrix.T @ self.matrix
        projection = self.matrix.T @ (self.hamiltonian @ self.matrix)
        expected = eigh(projection, overlap, eigvals_only=True)
        reference = self.run_ranks("rows", self.matrix)
        reference_basis = self.whole(reference)
        for per_round in (None, 5, 1):
            with self.subTest(per_round=per_round):
                results = self.run_ranks("rounds", self.matrix, per_round=per_round)
                for values, *_ in results:
                    np.testing.assert_allclose(values, reference[0][0], rtol=0.0, atol=1.0e-11 * np.abs(expected).max())
                    np.testing.assert_allclose(values, expected, rtol=0.0, atol=1.0e-10 * np.abs(expected).max())
                basis = self.whole(results)
                # Ritz vectors of a simple spectrum: the same up to their signs.
                signs = np.sign(np.sum(basis * reference_basis, axis=0))
                np.testing.assert_allclose(basis * signs, reference_basis, atol=1.0e-9)
                np.testing.assert_allclose(basis.T @ basis, np.eye(self.states), atol=1.0e-10)

    def test_the_block_route_gives_the_values_of_the_rounds_in_one_share(self):
        import numpy as np

        for per_round in (None, 5, 1):
            reference = self.run_ranks("rounds", self.matrix, per_round=per_round)
            reference_basis = self.whole(reference)
            for padded in (True, False):
                with self.subTest(per_round=per_round, padded=padded):
                    results = self.run_ranks("block", self.matrix, per_round=per_round, padded=padded)
                    for ours, theirs in zip(results, reference):
                        # The same overlap and projection: the same Ritz values, bit for bit.
                        np.testing.assert_array_equal(ours[0], theirs[0])
                        separate, same, needed = ours[4]
                        self.assertEqual(separate, needed)
                        self.assertTrue(same)
                    # A padded block always has the room; an unpadded one lacks it on some rank (a row block of its own).
                    self.assertEqual(sum(ours[4][2] for ours in results) > 0, not padded)
                    basis = self.whole(results)
                    signs = np.sign(np.sum(basis * reference_basis, axis=0))
                    np.testing.assert_allclose(basis * signs, reference_basis, atol=1.0e-10)
                    np.testing.assert_allclose(basis.T @ basis, np.eye(self.states), atol=1.0e-10)

    def test_the_block_route_orthonormalizes_in_place_before_its_ritz_step(self):
        import numpy as np

        reference = self.run_ranks("rows", self.matrix, orthonormal=True)
        reference_basis = self.whole(reference)
        for padded in (True, False):
            with self.subTest(padded=padded):
                results = self.run_ranks("block", self.matrix, per_round=5, padded=padded, orthonormal=True)
                scale = np.abs(reference[0][0]).max()
                for ours, theirs in zip(results, reference):
                    np.testing.assert_allclose(ours[0], theirs[0], rtol=0.0, atol=1.0e-11 * scale)
                    self.assertTrue(ours[4][1])
                basis = self.whole(results)
                signs = np.sign(np.sum(basis * reference_basis, axis=0))
                np.testing.assert_allclose(basis * signs, reference_basis, atol=1.0e-9)

    def test_the_condition_number_on_the_next_rank_changes_no_bit(self):
        import numpy as np

        for route in ("rows", "rounds", "block"):
            with self.subTest(route=route):
                beside = self.run_ranks(route, self.matrix, per_round=5)
                alone = self.run_ranks(route, self.matrix, per_round=5, helper="off")
                for ours, theirs in zip(beside, alone):
                    np.testing.assert_array_equal(ours[0], theirs[0])
                    np.testing.assert_array_equal(ours[2], theirs[2])

    def test_the_eigensolve_on_another_rank_changes_no_bit(self):
        import numpy as np

        from parsec_python.acceleration.Eigensolvers import mpi_shared_basis

        for helper in ("auto", "off"):
            for orthonormal in (False, True):
                with self.subTest(helper=helper, orthonormal=orthonormal):
                    seen = []
                    original = mpi_shared_basis.MPIShardGroup._solve_eigh_for_owner

                    def recorded(group, packed):
                        seen.append(group.rank)
                        return original(group, packed)

                    with patch.object(mpi_shared_basis.MPIShardGroup, "_solve_eigh_for_owner", recorded):
                        beside = self.run_ranks("block", self.matrix, per_round=5, helper=helper, eigh="on",
                                                padded=True, orthonormal=orthonormal)
                    alone = self.run_ranks("block", self.matrix, per_round=5, helper=helper, eigh="off",
                                           padded=True, orthonormal=orthonormal)
                    # The rank after the condition helper (rank 2), or after the root without one (rank 1).
                    self.assertEqual(set(seen), {2 if helper == "auto" else 1})
                    for ours, theirs in zip(beside, alone):
                        np.testing.assert_array_equal(ours[0], theirs[0])
                        np.testing.assert_array_equal(ours[2], theirs[2])

    def test_the_coefficients_in_the_pair_and_the_lean_scratch_change_no_bit(self):
        """The two memory settings of the dense stage: the same Ritz values and the same rotated columns."""

        import numpy as np

        before = self.run_ranks("block", self.matrix, per_round=5, padded=True, settings={
            "PARSEC_MPI_SHARED_COEFFICIENT_BUFFER": "own", "PARSEC_CUPY_RITZ_DENSE_SCRATCH": "full"})
        for buffer in ("own", "pair"):
            for scratch in ("full", "lean"):
                with self.subTest(buffer=buffer, scratch=scratch):
                    results = self.run_ranks("block", self.matrix, per_round=5, padded=True, settings={
                        "PARSEC_MPI_SHARED_COEFFICIENT_BUFFER": buffer,
                        "PARSEC_CUPY_RITZ_DENSE_SCRATCH": scratch})
                    for ours, theirs in zip(results, before):
                        np.testing.assert_array_equal(ours[0], theirs[0])
                        np.testing.assert_array_equal(ours[2], theirs[2])
                    # The whitened projected Hamiltonian: the root keeps it with a buffer of its own and
                    # hands back an empty array where the coefficients took its memory.
                    self.assertEqual(results[0][5] > 0, buffer == "own")
                    self.assertEqual([ours[5] for ours in results[1:]], [0] * (self.size - 1))
        # The fallback of a refused step takes the same two settings (the factor of every pass is
        # broadcast in the memory of its overlap).
        for buffer in ("own", "pair"):
            with self.subTest(buffer=buffer, orthonormal=True):
                results = self.run_ranks("block", self.matrix, per_round=5, padded=True, orthonormal=True,
                                         settings={"PARSEC_MPI_SHARED_COEFFICIENT_BUFFER": buffer})
                reference = self.run_ranks("block", self.matrix, per_round=5, padded=True, orthonormal=True,
                                           settings={"PARSEC_MPI_SHARED_COEFFICIENT_BUFFER": "own",
                                                     "PARSEC_CUPY_RITZ_DENSE_SCRATCH": "full"})
                for ours, theirs in zip(results, reference):
                    np.testing.assert_array_equal(ours[0], theirs[0])
                    np.testing.assert_array_equal(ours[2], theirs[2])

    def test_a_broadcast_into_a_given_buffer_takes_no_array_of_its_own(self):
        import cupy as cp
        import numpy as np

        from parsec_python.acceleration.Eigensolvers.mpi_shared_basis import MPIShardGroup

        world = _ThreadWorld(self.size)
        states = 23
        generator = np.random.default_rng(31)
        matrix = cp.asfortranarray(cp.asarray(generator.standard_normal((states, states))))
        order = generator.permutation(states)

        def run(rank):
            with cp.cuda.Device(0):
                class Operator:
                    effective_potential = cp.zeros(1)

                group = MPIShardGroup(_ThreadComm(world, rank), Operator(), transport="host", ritz_route="block")
                pair = cp.zeros((2, states, states), dtype=cp.float64)
                given = group._coefficient_buffer(pair)
                result = group._broadcast_matrix(matrix if rank == group.owner else None, states,
                                                 into=given, order=order)
                return (cp.asnumpy(result), result.flags.f_contiguous,
                        result.data.ptr == pair[1].data.ptr, cp.asnumpy(pair[0]).any())

        with patch.dict(os.environ, {"PARSEC_MPI_SHARED_RITZ": "block"}):
            with ThreadPoolExecutor(self.size) as pool:
                results = list(pool.map(run, range(self.size)))
        expected = cp.asnumpy(matrix)[:, order]
        for values, fortran, same, touched in results:
            np.testing.assert_array_equal(values, expected)
            self.assertTrue(fortran)
            self.assertTrue(same)
            self.assertFalse(touched)

    def test_an_error_of_one_rank_goes_to_the_failure_handler(self):
        import threading

        from parsec_python.acceleration.Eigensolvers import mpi_shared_basis

        world = _ThreadWorld(self.size)
        calls, lock = [], threading.Lock()

        def handler(group, error):
            with lock:
                calls.append((group.rank, type(error).__name__, str(error)))
            # The other ranks wait at a collective; a real handler ends the job (MPI Abort).
            world.barrier.abort()

        mpi_shared_basis.set_failure_handler(handler)
        try:
            for route in ("rows", "rounds", "block"):
                with self.subTest(route=route):
                    calls.clear()
                    world.barrier.reset()
                    with self.assertRaises(Exception):
                        self.run_ranks(route, self.matrix, per_round=5, failing_rank=1, world=world)
                    self.assertEqual(calls[0], (1, "RuntimeError", "the operator of this rank failed"))
        finally:
            mpi_shared_basis.set_failure_handler(None)

    def test_a_refused_step_leaves_the_filtered_columns_intact(self):
        import numpy as np

        # Two columns alike: an overlap far beyond the condition limit.
        matrix = self.matrix.copy()
        matrix[:, 40] = matrix[:, 3] + 1.0e-9 * matrix[:, 40]
        from parsec_python.acceleration.Eigensolvers import mpi_shared_basis

        calls = []
        # A refusal that every rank raises together is no failure of some ranks.
        mpi_shared_basis.set_failure_handler(lambda group, error: calls.append(error))
        try:
            for route, padded in (("rows", False), ("rounds", False), ("block", True), ("block", False)):
                for helper, eigh in (("auto", "on"), ("off", "on"), ("auto", "off")):
                    with self.subTest(route=route, helper=helper, padded=padded, eigh=eigh):
                        for values, local, filtered, _layout, _blocks in self.run_ranks(
                            route, matrix, per_round=5, helper=helper, padded=padded, eigh=eigh
                        ):
                            self.assertEqual(values, "refused")
                            np.testing.assert_array_equal(filtered, local)
        finally:
            mpi_shared_basis.set_failure_handler(None)
        self.assertEqual(calls, [])


class _PlainComm:
    """A communicator that only knows its rank and size (the refusal below makes no collective call)."""

    def __init__(self, rank, size):
        self.rank, self.size = rank, size


class SharedDenseRefusalTests(unittest.TestCase):
    """A run whose first Ritz step cannot fit the device is refused with the numbers (PARSEC_CUPY_SECTOR_MEMORY_REFUSAL)."""

    rows, states, size = 2048, 97, 4

    def setUp(self):
        from parsec_python.acceleration.backends.cupy import cupy_available

        if not cupy_available():
            self.skipTest("CuPy and a CUDA device are required")

    def group(self, rank):
        import cupy as cp

        from parsec_python.acceleration.Eigensolvers.mpi_shared_basis import MPIShardGroup

        class Operator:
            effective_potential = cp.zeros(1)

        return MPIShardGroup(_PlainComm(rank, self.size), Operator(), transport="host", ritz_route="block")

    def test_the_setting_is_auto_or_off(self):
        from parsec_python.acceleration.Eigensolvers.mpi_shared_basis import dense_refusal_setting

        self.assertEqual(dense_refusal_setting(), "auto")
        with patch.dict(os.environ, {"PARSEC_CUPY_SECTOR_MEMORY_REFUSAL": "off"}):
            self.assertEqual(dense_refusal_setting(), "off")
        with patch.dict(os.environ, {"PARSEC_CUPY_SECTOR_MEMORY_REFUSAL": "maybe"}):
            with self.assertRaises(ValueError):
                dense_refusal_setting()

    def test_the_matrices_counted_per_rank_kind(self):
        from parsec_python.acceleration.Eigensolvers.mpi_shared_basis import _CUSOLVER_SYEVD_MATRICES

        with patch.dict(os.environ, {"PARSEC_MPI_SHARED_RITZ": "block"}):
            counted = [self.group(rank)._dense_stage_matrices() for rank in range(self.size)]
        # The root: the pair, the factor and the eigenvectors; its two helpers: the pair and cuSOLVER's work
        # array; every other rank: the pair alone.
        self.assertEqual(counted, [4.0, 2.0 + _CUSOLVER_SYEVD_MATRICES, 2.0 + _CUSOLVER_SYEVD_MATRICES, 2.0])
        with patch.dict(os.environ, {"PARSEC_MPI_SHARED_RITZ": "block",
                                     "PARSEC_MPI_SHARED_EIGH_HELPER": "off",
                                     "PARSEC_CUPY_RITZ_CONDITION_HELPER": "off"}):
            self.assertEqual([self.group(rank)._dense_stage_matrices() for rank in range(self.size)],
                             [4.0, 2.0, 2.0, 2.0])

    def refuse(self, rank, free_bytes, total_bytes, cached_bytes=0):
        """Run the check with the driver's figures and the pool's cached bytes given, not read.

        The check adds what CuPy's pool still holds to the free bytes, and a process that has run
        other tests before this one has a pool full of cached blocks (on an A100 enough to make any
        of these cases fit), so the pool is given here as well.
        """

        import cupy as cp

        from parsec_python.acceleration.Eigensolvers.mpi_shared_basis import _RowExchange

        group = self.group(rank)
        layout = group.column_layout(uniform_filter_blocks(self.states, 6, 10))
        plan = _RowExchange(group, layout, self.rows, group._round_width(self.rows))
        columns = cp.zeros((self.rows, layout.widths[rank]), dtype=cp.float64, order="F")
        pool = SimpleNamespace(free_bytes=lambda: int(cached_bytes))
        with patch.object(cp.cuda.runtime, "memGetInfo", lambda: (free_bytes, total_bytes)), \
                patch.object(cp, "get_default_memory_pool", lambda: pool):
            group._refuse_dense_stage_that_cannot_fit(cp, plan, self.states, columns)

    def test_a_step_that_fits_is_not_refused(self):
        import contextlib
        import io

        with patch.dict(os.environ, {"PARSEC_MPI_SHARED_RITZ": "block"}):
            for rank in range(self.size):
                printed = io.StringIO()
                with contextlib.redirect_stderr(printed):
                    self.refuse(rank, 16 << 30, 32 << 30)
                # The numbers are a NOTE of every rank whether or not the step fits (a run killed inside
                # its first solve leaves nothing else behind).
                note = printed.getvalue()
                self.assertIn("dense stage of the shared basis", note)
                self.assertIn("97 states", note)
                self.assertIn("round buffers against", note)
            # The cached bytes of the pool count as available: a step that the driver's free bytes
            # alone would refuse is not refused where the pool holds enough for it (which is why the
            # run of these tests on an A100, in a process whose pool was full, refused nothing).
            for rank in range(self.size):
                self.refuse(rank, 1 << 20, 24 << 30, cached_bytes=16 << 30)

    def test_a_step_that_cannot_fit_is_refused_with_the_numbers(self):
        with patch.dict(os.environ, {"PARSEC_MPI_SHARED_RITZ": "block"}):
            # Free memory below the round buffers of this plan: every rank refuses.
            for rank in range(self.size):
                with self.subTest(rank=rank):
                    with self.assertRaises(MemoryError) as caught:
                        self.refuse(rank, 1 << 20, 24 << 30)
                    message = str(caught.exception)
                    self.assertIn("97 x 97 matrices", message)
                    self.assertIn("round buffers", message)
                    self.assertIn("ranks share the sector", message)
                    self.assertIn("PARSEC_CUPY_SECTOR_MEMORY_REFUSAL=off", message)
            # A device whose matrices alone would not fit at any rank count says so.
            with self.assertRaises(MemoryError) as caught:
                self.refuse(0, 1 << 20, (1 << 20) + (1 << 10))
            self.assertIn("no rank count", str(caught.exception))
            # The switch off keeps the former out-of-memory.
            with patch.dict(os.environ, {"PARSEC_CUPY_SECTOR_MEMORY_REFUSAL": "off"}):
                self.refuse(0, 1 << 20, 24 << 30)


class OneMemoryRefusalSwitchTests(unittest.TestCase):
    """``PARSEC_CUPY_SECTOR_MEMORY_REFUSAL`` is one switch with one reader, and it governs both refusals.

    The refusal before a growth of the spectral bracket (``symmetry``, the resident state vectors) and the refusal
    before the first Rayleigh-Ritz step of a shared basis (this module, the ``m x m`` matrices and round buffers)
    were written on two branches with the same variable name and a reader each.  At the integration of 7 December
    2026 the second was made to call the first, so that a user who turns the switch off turns both off and a value
    the switch does not know is refused once, in one place.
    """

    def readers(self):
        from parsec_python.acceleration.Eigensolvers.mpi_shared_basis import dense_refusal_setting
        from parsec_python.acceleration.Eigensolvers.symmetry import sector_memory_refusal_setting

        return sector_memory_refusal_setting, dense_refusal_setting

    def test_both_refusals_read_the_same_value(self):
        states, dense = self.readers()
        for value, expected in ((None, "auto"), ("auto", "auto"), ("off", "off"), ("OFF", "off"), ("", "auto")):
            environment = {} if value is None else {"PARSEC_CUPY_SECTOR_MEMORY_REFUSAL": value}
            with patch.dict(os.environ, environment, clear=value is None):
                self.assertEqual(states(), expected)
                self.assertEqual(dense(), expected)

    def test_both_refuse_a_value_the_switch_does_not_know(self):
        states, dense = self.readers()
        with patch.dict(os.environ, {"PARSEC_CUPY_SECTOR_MEMORY_REFUSAL": "maybe"}):
            for reader in (states, dense):
                with self.assertRaises(ValueError) as raised:
                    reader()
                # The one message, from the one reader, naming the variable the user set.
                self.assertIn("PARSEC_CUPY_SECTOR_MEMORY_REFUSAL", str(raised.exception))

    def test_the_dense_reader_is_the_state_reader(self):
        """Not two readers that agree: the second delegates, so a change of contract cannot part them."""

        states, dense = self.readers()
        import parsec_python.acceleration.Eigensolvers.symmetry as symmetry_module

        with patch.object(symmetry_module, "sector_memory_refusal_setting", lambda: "sentinel"):
            self.assertEqual(dense(), "sentinel")

    def test_the_variable_name_lives_in_one_place(self):
        from parsec_python.acceleration.Eigensolvers import mpi_shared_basis
        from parsec_python.acceleration.Eigensolvers.symmetry import SECTOR_MEMORY_REFUSAL_ENV

        self.assertEqual(SECTOR_MEMORY_REFUSAL_ENV, "PARSEC_CUPY_SECTOR_MEMORY_REFUSAL")
        source = Path(mpi_shared_basis.__file__).read_text(encoding="utf-8")
        # The name may be named in prose (the docstring of dense_refusal_setting says which switch it reads),
        # but this module must not read the environment for it any more.
        self.assertNotIn('os.environ.get("PARSEC_CUPY_SECTOR_MEMORY_REFUSAL"', source)
        self.assertNotIn("os.environ.get('PARSEC_CUPY_SECTOR_MEMORY_REFUSAL'", source)


class ShiftedCholeskyTests(unittest.TestCase):
    """The three shifted Cholesky QR passes of the fallback of a shared basis, on the host and on the device."""

    @staticmethod
    def basis(rows=3000, columns=200, condition=1.0e11):
        import numpy as np

        generator = np.random.default_rng(3)
        left, _ = np.linalg.qr(generator.standard_normal((rows, columns)))
        right, _ = np.linalg.qr(generator.standard_normal((columns, columns)))
        return (left * np.logspace(0, -np.log10(condition), columns)) @ right.T

    def test_the_host_passes_are_those_of_before(self):
        import numpy as np

        from parsec_python.acceleration.Eigensolvers.mpi_shared_basis import _host_shifted_cholesky

        matrix = self.basis(400, 50, 1.0e6)
        overlap = matrix.T @ matrix
        # The former statements of the fallback, operation for operation.
        expected = 0.5 * (overlap + overlap.T)
        shift = 11.0 * (400 * 50 + 50 * 51) * np.finfo(float).eps
        expected = np.linalg.cholesky(expected + shift * np.linalg.norm(expected, 2) * np.eye(50))
        np.testing.assert_array_equal(_host_shifted_cholesky(overlap, 400, shifted=True), expected)

    def test_the_device_passes_orthonormalize_an_ill_conditioned_basis_in_place(self):
        from parsec_python.acceleration.backends.cupy import cupy_available

        if not cupy_available():
            self.skipTest("CuPy and a CUDA device are required")
        import cupy as cp
        import numpy as np

        from parsec_python.acceleration.Eigensolvers.mpi_shared_basis import (
            _device_shifted_cholesky,
            _solve_lower_transpose_in_place,
        )

        matrix = self.basis()
        rows = cp.asfortranarray(cp.asarray(matrix))
        pointer = rows.data.ptr
        for step in range(3):
            factor = _device_shifted_cholesky(rows.T @ rows, matrix.shape[0], shifted=step == 0)
            _solve_lower_transpose_in_place(factor, rows)
        self.assertEqual(rows.data.ptr, pointer)
        result = cp.asnumpy(rows)
        np.testing.assert_allclose(result.T @ result, np.eye(matrix.shape[1]), atol=1.0e-13)
        # The same column space.
        self.assertLess(np.linalg.norm(matrix - result @ (result.T @ matrix)) / np.linalg.norm(matrix), 1.0e-13)
        with self.assertRaises(np.linalg.LinAlgError):
            _device_shifted_cholesky(-cp.eye(4), 4, shifted=False)

    def test_the_small_solve_in_the_given_gram_arrays_changes_no_bit(self):
        from parsec_python.acceleration.backends.cupy import cupy_available

        if not cupy_available():
            self.skipTest("CuPy and a CUDA device are required")
        import cupy as cp
        import numpy as np

        from parsec_python.acceleration.Eigensolvers.rayleigh_ritz import (
            GeneralizedRitzStabilityError,
            solve_whitened_ritz_on_device,
        )

        generator = np.random.default_rng(5)
        for condition in (1.0e2, 1.0e5):
            matrix = cp.asarray(self.basis(700, 61, condition))
            hamiltonian = cp.asarray(np.diag(generator.uniform(-3.0, 5.0, 700)))
            # Lower triangles only, as the Gram products leave them, with garbage above.
            pair = cp.stack((cp.tril(matrix.T @ matrix), cp.tril(matrix.T @ (hamiltonian @ matrix))))
            pair += cp.triu(cp.asarray(generator.standard_normal((2, 61, 61))), 1)
            given = cp.ascontiguousarray(pair.copy())
            try:
                theirs = solve_whitened_ritz_on_device(pair[0], pair[1])
            except GeneralizedRitzStabilityError:
                with self.assertRaises(GeneralizedRitzStabilityError):
                    solve_whitened_ritz_on_device(given[0], given[1], overwrite_grams=True)
                continue
            ours = solve_whitened_ritz_on_device(given[0], given[1], overwrite_grams=True)
            for left, right in zip(ours, theirs):
                np.testing.assert_array_equal(cp.asnumpy(left), cp.asnumpy(right))
            # The whitened matrix is formed in the second given array, F-ordered.
            self.assertEqual(ours[2].data.ptr, given[1].data.ptr)
            self.assertTrue(ours[2].flags.f_contiguous)
            # An eigensolver elsewhere (here: in place on a copy, as the eigh helper solves it) changes no bit.
            from parsec_python.acceleration.Eigensolvers.rayleigh_ritz import eigh_in_place

            again = cp.ascontiguousarray(pair.copy())
            handed = []

            def elsewhere(whitened):
                handed.append(cp.asnumpy(whitened))
                return eigh_in_place(cp.asfortranarray(whitened.copy(order="F")))

            beside = solve_whitened_ritz_on_device(again[0], again[1], overwrite_grams=True, eigensolver=elsewhere)
            for left, right in zip(beside, theirs):
                np.testing.assert_array_equal(cp.asnumpy(left), cp.asnumpy(right))
            # The whitened matrix is left as it was handed over.
            np.testing.assert_array_equal(handed[0], cp.asnumpy(beside[2]))
            # The given arrays now hold the symmetric matrices.  (With the lean scratch, the default of
            # this solve since 2026-12-07, the first of them holds the audit product instead, since the
            # audit is formed in its memory: test_the_lean_dense_scratch_changes_no_bit, which also shows
            # that the values, the coefficients and the whitened matrix are those of this one bit for bit.)
            with patch.dict(os.environ, {"PARSEC_CUPY_RITZ_DENSE_SCRATCH": "full"}):
                full = cp.ascontiguousarray(pair.copy())
                solve_whitened_ritz_on_device(full[0], full[1], overwrite_grams=True)
            np.testing.assert_array_equal(cp.asnumpy(full[0]), cp.asnumpy(cp.tril(pair[0]) + cp.tril(pair[0], -1).T))

    def test_the_lean_dense_scratch_changes_no_bit(self):
        """The factor read Fortran-ordered, the back solve with its transpose and the audit in tiles."""

        from parsec_python.acceleration.backends.cupy import cupy_available

        if not cupy_available():
            self.skipTest("CuPy and a CUDA device are required")
        import cupy as cp
        import numpy as np

        from parsec_python.acceleration.Eigensolvers.rayleigh_ritz import (
            GeneralizedRitzStabilityError,
            dense_scratch_lean,
            solve_whitened_ritz_on_device,
        )

        generator = np.random.default_rng(17)
        states = 61
        matrix = cp.asarray(self.basis(700, states, 1.0e4))
        hamiltonian = cp.asarray(np.diag(generator.uniform(-3.0, 5.0, 700)))
        pair = cp.ascontiguousarray(
            cp.stack((cp.tril(matrix.T @ matrix), cp.tril(matrix.T @ (hamiltonian @ matrix))))
        )
        results = {}
        for scratch in ("full", "lean"):
            with patch.dict(os.environ, {"PARSEC_CUPY_RITZ_DENSE_SCRATCH": scratch}):
                self.assertEqual(dense_scratch_lean(), scratch == "lean")
                given = cp.ascontiguousarray(pair.copy())
                values, coefficients, whitened = solve_whitened_ritz_on_device(
                    given[0], given[1], overwrite_grams=True)
                # The whitened matrix is the second given array with either scratch.
                self.assertEqual(whitened.data.ptr, given[1].data.ptr)
                results[scratch] = (cp.asnumpy(values), cp.asnumpy(coefficients), cp.asnumpy(whitened),
                                    cp.asnumpy(given[0]))
        # The values, the coefficients and the whitened matrix: bit for bit those of the full scratch.
        for ours, theirs in zip(results["lean"][:3], results["full"][:3]):
            np.testing.assert_array_equal(ours, theirs)
        # The first given array holds |C.T S C - I| of that solve, where the full scratch left the
        # symmetric overlap: every entry inside the audit's limit, against an overlap of order one.
        self.assertLess(np.abs(results["lean"][3]).max(), 5.0e-10)
        np.testing.assert_array_equal(results["full"][3], results["full"][3].T)
        self.assertGreater(np.abs(results["full"][3]).max(), 1.0e-3)
        # An overlap beyond the condition limit is refused with either scratch.
        ill = cp.asarray(self.basis(600, 40, 1.0e5))
        for scratch in ("full", "lean"):
            with patch.dict(os.environ, {"PARSEC_CUPY_RITZ_DENSE_SCRATCH": scratch}):
                with self.assertRaises(GeneralizedRitzStabilityError):
                    solve_whitened_ritz_on_device(
                        cp.ascontiguousarray(ill.T @ ill), cp.ascontiguousarray(ill.T @ ill),
                        overwrite_grams=True)
        with patch.dict(os.environ, {"PARSEC_CUPY_RITZ_DENSE_SCRATCH": "neither"}):
            with self.assertRaises(ValueError):
                dense_scratch_lean()

    def test_the_eigensolve_and_the_transposition_in_place_change_no_bit(self):
        from parsec_python.acceleration.backends.cupy import cupy_available

        if not cupy_available():
            self.skipTest("CuPy and a CUDA device are required")
        import cupy as cp
        import numpy as np

        from parsec_python.acceleration.Eigensolvers.mpi_shared_basis import _device_condition_number
        from parsec_python.acceleration.Eigensolvers.rayleigh_ritz import _transpose_in_place, eigh_in_place

        generator = np.random.default_rng(9)
        half = cp.asarray(generator.standard_normal((301, 301)))
        symmetric = half + half.T
        values, vectors = cp.linalg.eigh(symmetric)
        matrix = cp.asfortranarray(symmetric.copy())
        pointer = matrix.data.ptr
        ours, result = eigh_in_place(matrix)
        self.assertEqual(result.data.ptr, pointer)
        np.testing.assert_array_equal(cp.asnumpy(ours), cp.asnumpy(values))
        np.testing.assert_array_equal(cp.asnumpy(result), cp.asnumpy(vectors))
        only = eigh_in_place(cp.asfortranarray(symmetric.copy()), vectors=False)
        np.testing.assert_array_equal(cp.asnumpy(only), cp.asnumpy(cp.linalg.eigvalsh(symmetric)))
        # The condition number in the memory of a C-ordered overlap, read F-ordered: the same number.
        overlap = half.T @ half
        self.assertEqual(_device_condition_number(overlap.copy(), in_place=True)(), _device_condition_number(overlap)())
        for order in ("F", "C"):
            block = cp.asarray(generator.standard_normal((257, 257)), order=order)
            expected = cp.array(block.T, order=order)
            _transpose_in_place(block)
            np.testing.assert_array_equal(cp.asnumpy(block), cp.asnumpy(expected))

    def test_the_condition_number_of_the_small_solve_comes_from_the_device(self):
        from parsec_python.acceleration.backends.cupy import cupy_available

        if not cupy_available():
            self.skipTest("CuPy and a CUDA device are required")
        import cupy as cp
        import numpy as np

        from parsec_python.acceleration.Eigensolvers.mpi_shared_basis import _device_condition_number
        from parsec_python.acceleration.Eigensolvers.rayleigh_ritz import (
            GeneralizedRitzStabilityError,
            solve_whitened_ritz_on_device,
        )

        for condition in (1.0e3, 1.0e5):
            matrix = cp.asarray(self.basis(600, 40, condition))
            overlap = matrix.T @ matrix
            self.assertAlmostEqual(_device_condition_number(overlap)() / condition**2, 1.0, places=4)
        # Within the limit (1e8) the coefficients are those of the solve that estimates by itself.
        matrix = cp.asarray(self.basis(600, 40, 1.0e3))
        overlap, projection = matrix.T @ matrix, matrix.T @ (2.0 * matrix)
        ours = solve_whitened_ritz_on_device(overlap, projection, condition=_device_condition_number)
        theirs = solve_whitened_ritz_on_device(overlap, projection)
        for left, right in zip(ours, theirs):
            np.testing.assert_array_equal(cp.asnumpy(left), cp.asnumpy(right))
        # Beyond it the solve is refused.
        matrix = cp.asarray(self.basis(600, 40, 1.0e5))
        with self.assertRaises(GeneralizedRitzStabilityError):
            solve_whitened_ritz_on_device(matrix.T @ matrix, matrix.T @ matrix, condition=_device_condition_number)
        self.assertEqual(_device_condition_number(-cp.eye(3))(), float("inf"))


if __name__ == "__main__":
    unittest.main()
