"""The exact exchange of the weighted sectors of a point group on several MPI ranks
(``PARSEC_ORBITAL_GROUP_HYBRID_MPI``, ``SCF/hybrid_mpi.py``).

The ranks are threads of this process with the communicator of :mod:`test_exchange_mpi` (host copies, all on the
device of the laptop); each owns the weighted sectors ``sector % size``.  A model Hamiltonian of a Td structure is
solved in the weighted sectors of D2d (weights 1, 1, 3, 3), whose sectors of weight 3 hold one partner of a level
and enter the exchange through their coset images: the ``W`` of every sector, ``E_x``, ``xi`` of the ACE and the band
sums of the operator must be those of the weighted route of one process
(:func:`~parsec_python.acceleration.Hamiltonian.exchange_device.apply_device_exchange`) to round-off, with two and
three ranks and with a rank that owns no sector, and ``E_x`` must be that of the abelian sectors of the same
structure.  An image reads the columns of its sector, so on a rank that does not own it it reads the replica the
build broadcasts and sends no message of its own; the blocks of the window of the outer DIIS carry the partners
each of their states stands for.  The host tests check the index map of the image blocks, the refusal of the switch
and the memory plan with the weights.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from parsec_python.acceleration.backends.cupy import cupy_available

from .test_exchange_mpi import _Comm, _World, _run_ranks, _selection
from .test_hybrid_weighted_device import _cut, _expansion, _model, _occupation, _sector_states

#: The switches the weighted route of several ranks needs.
_ON = {"PARSEC_ORBITAL_GROUP_HYBRID": "auto", "PARSEC_ORBITAL_GROUP_HYBRID_MPI": "auto"}


class ImageIndexTests(unittest.TestCase):
    """The map from the blocks of a plan to the sectors whose columns they read (host)."""

    @staticmethod
    def _channel(images: int):
        from parsec_python.acceleration.Hamiltonian.exchange_device import ChannelOrbitals, OrbitalSector

        def sector(representation, states, vectors):
            return OrbitalSector(representation, 0, vectors, np.arange(len(states)), np.asarray(states),
                                 SimpleNamespace(rows=4))

        sectors = (sector(0, [0, 1], "a"), sector(1, [2], "b"))
        made = tuple(sector(1, [2], "b") for _ in range(images))
        return ChannelOrbitals(sectors, np.ones(3), 2.0, 8, 1.0, partner_counts=np.array([1.0, 1.0, 3.0]),
                               pair_shares=np.array([1.0, 1.0, 1.0 / 3.0]), images=made, weighting=object(),
                               image_sources=tuple(1 for _ in range(images)))

    def test_source_positions(self) -> None:
        from parsec_python.acceleration.Hamiltonian.exchange_device import ChannelOrbitals

        # without images every block reads its own sector
        plain = ChannelOrbitals((), np.zeros(0), 2.0, 8, 1.0)
        self.assertEqual(plain.source_positions(), ())
        channel = self._channel(2)
        self.assertEqual(channel.source_positions(), (0, 1, 1, 1))
        self.assertIs(channel.source(2), channel.images[0])
        self.assertIs(channel.source(1), channel.sectors[1])
        # an image that does not name its sector is refused, not guessed
        channel.image_sources = (1,)
        with self.assertRaises(ValueError):
            channel.source_positions()

    def test_refresh_images(self) -> None:
        channel = self._channel(2)
        replica, columns = "replica", np.array([7])
        channel.sectors[1].vectors = replica
        channel.sectors[1].local = columns
        # only the images of the named sector follow it; then all of them
        channel.refresh_images(0)
        self.assertEqual([image.vectors for image in channel.images], ["b", "b"])
        channel.refresh_images(1)
        for image in channel.images:
            self.assertIs(image.vectors, replica)
            self.assertIs(image.local, columns)
        channel.sectors[1].vectors = None
        channel.refresh_images()
        self.assertEqual([image.vectors for image in channel.images], [None, None])

    def test_the_weighting_is_made_once_per_reduction(self) -> None:
        # The memory plan asks for the weights before the SCF and a channel asks for the images during it: both go
        # through DeviceExchange.weighting_of, so the group table and the multiplicities are formed once.
        from parsec_python.acceleration.Hamiltonian.exchange_device import WeightedExchange
        from parsec_python.acceleration.SCF.hybrid import DeviceExchange

        _grid, _hamiltonian, abelian, reduction = _model("Td", 0.5, spacing=0.8, radius=2.5)
        exchange = object.__new__(DeviceExchange)
        exchange.weightings = {}
        exchange.sectors = SimpleNamespace(decomposition=SimpleNamespace(reduction=reduction))
        first = exchange.weighting_of(reduction)
        self.assertIsInstance(first, WeightedExchange)
        self.assertIs(exchange.weighting_of(reduction), first)
        weights = exchange._planned_sector_weights()
        self.assertEqual(sorted(weights.values()), [1.0, 1.0, 3.0, 3.0])
        self.assertEqual(list(exchange.weightings), [id(reduction)])
        # an abelian group asks for no weights at all (the arithmetic of before)
        exchange.sectors = SimpleNamespace(decomposition=SimpleNamespace(reduction=abelian))
        self.assertIsNone(exchange._planned_sector_weights())
        # and neither do the units of PARSEC_ORBITAL_IRREPS, which hold part of a character
        object.__setattr__(reduction, "sector_projected", (0,))
        try:
            exchange.sectors = SimpleNamespace(decomposition=SimpleNamespace(reduction=reduction))
            self.assertIsNone(exchange._planned_sector_weights())
        finally:
            object.__setattr__(reduction, "sector_projected", None)

    def test_the_memory_plan_counts_the_states_with_the_weights(self) -> None:
        from parsec_python.acceleration.Hamiltonian.exchange_device import planned_exchange_bytes

        rows = {0: 100, 1: 100, 2: 100, 3: 100}
        arguments = dict(full_size=400, box_points=0, kernels=["coulomb"], sector_rows=rows,
                         sector_devices={index: 0 for index in rows}, devices=(0,), states=80, channels=1,
                         batch_size=1)
        plain = planned_exchange_bytes(**arguments)
        weighted = planned_exchange_bytes(**arguments, sector_weights={0: 1.0, 1: 1.0, 2: 3.0, 3: 3.0})
        # 80 states over four sectors of equal rows: 20 columns each without the weights, 10 with them
        # (sum_t rows_t w_t = 800), which is what the weighted sectors of Td over D2d hold; the expansions, the
        # plan and the tile work are the same either way
        self.assertEqual(plain[0] - weighted[0], 4 * 8 * 100 * ((20 + 8) - (10 + 8)))
        # weights of one are the arithmetic of before, bit for bit
        self.assertEqual(planned_exchange_bytes(**arguments, sector_weights={index: 1.0 for index in rows}), plain)


@unittest.skipUnless(cupy_available(), "CuPy with a usable CUDA device is required")
class WeightedDistributedExchangeTests(unittest.TestCase):
    """``W``, ``E_x``, the ACE and the band sums of a weighted channel on several ranks."""

    @classmethod
    def setUpClass(cls) -> None:
        grid, hamiltonian, abelian, weighted = _model("Td", 0.5)
        cls.grid = grid
        cls.hamiltonian = hamiltonian
        cls.reduction = weighted
        cls.abelian = abelian
        values = np.linalg.eigh(hamiltonian.toarray())[0]
        cls.cut = _cut(values, 10)
        cls.top = _cut(values, int(np.searchsorted(values, cls.cut)) + 4)

    # ----- the channels ------------------------------------------------------------

    def _states(self, reduction):
        """``(decomposition, [(representation, values, vectors)])`` of the sectors of ``reduction`` up to ``top``."""

        return _sector_states(self.grid, self.hamiltonian, reduction, self.top)

    def _channel(self, cp, reduction, *, weighted: bool, smearing=None):
        """The :class:`ChannelOrbitals` of the sectors of ``reduction`` on device 0, and its decomposition."""

        from parsec_python.acceleration.Hamiltonian.exchange_device import (
            ChannelOrbitals,
            OrbitalSector,
            WeightedExchange,
        )

        decomposition, found = self._states(reduction)
        weighting = WeightedExchange(reduction) if weighted else None
        sectors, occupations, start = [], [], 0
        for representation, sector_values, sector_vectors in found:
            count = sector_values.size
            with cp.cuda.Device(0):
                basis = cp.ascontiguousarray(cp.asarray(sector_vectors))
            sectors.append(
                OrbitalSector(representation, 0, basis, np.arange(count), np.arange(start, start + count),
                              _expansion(decomposition, representation))
            )
            weight = 1.0 if weighting is None else weighting.sector_weight(representation)
            occupations.append(_occupation(sector_values, self.cut, smearing) * weight)
            start += count
        joined = np.concatenate(occupations)
        arguments = (tuple(sectors), joined, 2.0, int(self.grid.size), float(self.grid.volume_element))
        channel = ChannelOrbitals(*arguments) if weighting is None else weighting.channel(*arguments)
        return channel, decomposition

    def _solvers(self, batch=4):
        from parsec_python.acceleration.Hamiltonian.exchange_device import DevicePairSolvers

        return DevicePairSolvers(self.grid, (("coulomb", 1.0, None),), 6, batch, parity=True)

    # ----- the ranks ---------------------------------------------------------------

    def _service(self, rank, comm, decomposition, channel, *, batch=4):
        from parsec_python.acceleration.SCF.hybrid_mpi import MPIExchangeService

        count = decomposition.representation_count
        topology = tuple({sector: (0,) for sector in range(owner, count, comm.size)} for owner in range(comm.size))
        retained = {
            sector.representation: SimpleNamespace(vectors=sector.vectors, handover=None)
            for sector in channel.sectors
            if sector.representation % comm.size == rank
        }
        sectors = SimpleNamespace(
            decomposition=decomposition,
            _sector_device_ids=(0,) * count,
            _mpi_retained_results=retained,
            _operators=[None] * count,
        )
        context = SimpleNamespace(comm=comm, topology=topology)
        solvers = self._solvers(batch)
        exchange = SimpleNamespace(devices=(0,), expansions={}, bound=None, _solvers={},
                                   operators=lambda: {},
                                   pair_solvers=lambda _system, _definition: solvers)
        return MPIExchangeService(context, exchange, sectors, self.grid, None)

    def _distributed(self, size, decomposition, channel, *, two_steps=False, window=False):
        """The build of ``channel`` on ``size`` thread ranks; per rank its ``W``, ``xi``, band sums and record."""

        import cupy as cp

        representations, columns = _selection(channel)
        world = _World(size)
        selection = dict(id=1, channel=None, representations=representations, columns=columns,
                         occupations=channel.occupations, spin_weight=2.0,
                         volume_element=float(self.grid.volume_element))

        def work(rank):
            service = self._service(rank, _Comm(world, rank), decomposition, channel)
            self.assertIsNotNone(service.weighting)
            service.handle("exx_channel", dict(channels=[selection]))
            entry = service.objects[1]
            self.assertTrue(entry.orbitals.images)
            numbers = []
            if two_steps:
                numbers.append(service.handle("exx_apply", dict(channel=1, id=2, columns="occupied", known=None)))
                numbers.append(service.handle("exx_apply", dict(channel=1, id=3, columns="all", known=2)))
            else:
                numbers.append(service.handle("exx_apply", dict(channel=1, id=3, columns="all", known=None)))
            application = service.objects[3]
            owned = {
                sector.representation: cp.asnumpy(application.applied[index])
                for index, sector in enumerate(application.orbitals.sectors)
                if service.owners[sector.representation] == rank
            }
            service.handle("exx_compress", dict(channels=[dict(application=3, id=4, energy=1.0)], fraction=0.25))
            xi = {representation: cp.asnumpy(block)
                  for representation, block in service.objects[4].projectors.items()}
            band = service.handle("exx_band", dict(pairs=[dict(operator=4, channel=1)]))
            blocks = {}
            if window:
                keys = {sector.representation: 100 + sector.representation for sector in channel.sectors}
                service.handle("exx_copy", dict(channels=[dict(channel=1, blocks=keys)]))
                blocks = {
                    representation: (float(service.objects[key].occupations.sum()),
                                     int(service.objects[key].vectors.shape[1]))
                    for representation, key in keys.items()
                    if key in service.objects
                }
            record = service.record()
            service.objects[4].release()
            service.handle("exx_trim", {})
            return dict(numbers=numbers, applied=owned, xi=xi, band=band, blocks=blocks, record=record,
                        left=len(service.objects))

        with patch.dict(os.environ, _ON):
            return _run_ranks(size, work)

    # ----- the comparisons ---------------------------------------------------------

    def _compare(self, size, *, two_steps=False, window=False, smearing=None):
        import cupy as cp

        from parsec_python.acceleration.Hamiltonian.exchange_device import (
            apply_device_exchange,
            compress_device_exchange,
        )

        weighted, decomposition = self._channel(cp, self.reduction, weighted=True, smearing=smearing)
        solvers = self._solvers()
        reference = apply_device_exchange(weighted, solvers, (0,), columns="all")
        applied = {sector.representation: cp.asnumpy(reference.applied[index])
                   for index, sector in enumerate(weighted.sectors)}
        energy, pair_solves = float(reference.energy), int(reference.pair_solves)
        operator = compress_device_exchange(reference, fraction=0.25)
        projectors = {representation: cp.asnumpy(block)
                      for representation, block in operator.projectors.items()}
        expected_band = operator.band_energy(weighted, scaled=False)
        results = self._distributed(size, decomposition, weighted, two_steps=two_steps, window=window)
        root = results[0]
        self.assertAlmostEqual(root["numbers"][0]["energy"], energy, delta=1e-11 * abs(energy))
        self.assertEqual(sum(item["pair_solves"] for item in root["numbers"]), pair_solves)
        scale = max(float(np.abs(block).max()) for block in applied.values())
        seen = set()
        for result in results:
            for representation, block in result["applied"].items():
                self.assertNotIn(representation, seen)
                seen.add(representation)
                self.assertLess(float(np.abs(block - applied[representation]).max()), 1e-11 * scale)
        self.assertEqual(seen, set(applied))
        for result in results:
            for representation, block in result["xi"].items():
                expected = projectors[representation]
                self.assertLess(float(np.abs(block - expected).max()), 1e-10 * float(np.abs(expected).max()))
        sums = root["band"][0]
        total = 0.0
        for key in sorted(sums):
            total += sums[key]
        self.assertAlmostEqual(-2.0 * total, expected_band, delta=1e-11 * abs(expected_band))
        self.assertEqual([result["left"] for result in results], [0] * size)
        return results, energy, weighted

    def test_all_columns_on_two_and_three_ranks(self) -> None:
        for size in (2, 3):
            with self.subTest(ranks=size):
                results, _energy, _channel = self._compare(size)
                # the images read the replicas of the sectors the build ships; no message of their own
                moved = sum(item["record"]["transport_bytes"]["reduce_sent"] for item in results)
                self.assertGreater(moved, 0)

    def test_occupied_columns_then_their_completion(self) -> None:
        for overlap in ("1", "0"):
            with self.subTest(overlap=overlap), patch.dict(
                os.environ, {"PARSEC_MPI_EXCHANGE_OVERLAP": overlap}
            ):
                self._compare(2, two_steps=True)

    def test_smeared_occupations(self) -> None:
        # A Fermi tail brings more occupied states, so more sectors stand for their coset images and the image
        # blocks of the plan are more numerous: the indices past the sectors and the replicas they read must hold.
        results, _energy, channel = self._compare(3, smearing=0.05)
        self.assertGreaterEqual(len(channel.images), 2 * (int(channel.weighting.partners.cosets) - 1))
        self.assertEqual(len(channel.image_sources), len(channel.images))
        del results

    def test_a_rank_without_sectors_solves_tiles(self) -> None:
        # Five ranks and four weighted sectors: rank 4 owns none and still takes tiles.
        results, _energy, _channel = self._compare(5)
        self.assertEqual(results[4]["applied"], {})
        self.assertGreater(results[4]["record"]["pair_solves"], 0)

    def test_the_energy_is_that_of_the_abelian_sectors(self) -> None:
        import cupy as cp

        from parsec_python.acceleration.Hamiltonian.exchange_device import apply_device_exchange

        plain, _decomposition = self._channel(cp, self.abelian, weighted=False)
        reference = apply_device_exchange(plain, self._solvers(), (0,), columns="all")
        _results, energy, _channel = self._compare(2)
        self.assertAlmostEqual(energy, float(reference.energy), delta=1e-9 * abs(energy))

    def test_the_window_blocks_carry_the_partners_of_their_states(self) -> None:
        import cupy as cp

        from parsec_python.SCF.fock_diis import window_occupation_floor

        results, _energy, channel = self._compare(2, window=True)
        partner = channel.partner_occupations()
        expected = {}
        for sector in channel.sectors:
            weights = partner[sector.states]
            kept = weights[weights > window_occupation_floor()]
            if kept.size:
                expected[sector.representation] = (float(kept.sum()), int(kept.size))
        found = {}
        for result in results:
            found.update(result["blocks"])
        self.assertEqual(sorted(found), sorted(expected))
        for representation, (total, count) in expected.items():
            self.assertAlmostEqual(found[representation][0], total, places=12)
            self.assertEqual(found[representation][1], count)
        # and they are per partner: a sector of weight 3 has occupations of at most one, not three
        weights = {sector.representation: float(channel.weighting.sector_weight(sector.representation))
                   for sector in channel.sectors}
        self.assertIn(3.0, set(weights.values()))
        for representation, (total, count) in found.items():
            self.assertLessEqual(total, count + 1.0e-9)
        del cp

    def test_the_final_release_leaves_nothing_of_a_weighted_channel_on_any_rank(self) -> None:
        """The path of the guard's fallback: `release_build_memory(final=True)` -> `exx_trim` with `final`.

        `driver._SpinSectorFallback.replace_with_abelian` sends it on every rank before the abelian sectors are
        prepared on the same devices, so nothing of the weighted channel may be left behind -- and a coset image
        holds the same arrays as its sector, so an image that kept its reference would pin a replica on a device
        after the sector had let go of it (the defect `_release` was fixed for).
        """

        import cupy as cp

        weighted, decomposition = self._channel(cp, self.reduction, weighted=True)
        representations, columns = _selection(weighted)
        world = _World(2)
        selection = dict(id=1, channel=None, representations=representations, columns=columns,
                         occupations=weighted.occupations, spin_weight=2.0,
                         volume_element=float(self.grid.volume_element))

        def work(rank):
            service = self._service(rank, _Comm(world, rank), decomposition, weighted)
            service.handle("exx_channel", dict(channels=[selection]))
            service.handle("exx_apply", dict(channel=1, id=3, columns="all", known=None))
            service.handle("exx_compress", dict(channels=[dict(application=3, id=4, energy=1.0)], fraction=0.25))
            entry = service.objects[1]
            # the images and the sectors hold arrays before the release (a foreign sector holds its replica)
            held = sum(1 for source in entry.orbitals.all_sources() if source.vectors is not None)
            images = len(entry.orbitals.images)
            service.objects[4].release()
            service.handle("exx_trim", {"final": True})
            left_vectors = [source.vectors for source in entry.orbitals.all_sources()]
            return dict(held=held, images=images, left=sorted(service.objects),
                        vectors_left=sum(1 for v in left_vectors if v is not None))

        with patch.dict(os.environ, _ON):
            results = _run_ranks(2, work)
        for rank, result in enumerate(results):
            with self.subTest(rank=rank):
                self.assertGreater(result["images"], 0)
                self.assertGreater(result["held"], 0)
                # nothing of the channel is left under a key, and no sector or image still points at an array
                self.assertEqual(result["left"], [])
                self.assertEqual(result["vectors_left"], 0)

    def test_the_switch_off_refuses_a_weighted_run_of_the_service(self) -> None:
        import cupy as cp

        weighted, decomposition = self._channel(cp, self.reduction, weighted=True)
        for settings in ({"PARSEC_ORBITAL_GROUP_HYBRID_MPI": "off"},
                         {"PARSEC_ORBITAL_GROUP_HYBRID": "off", "PARSEC_ORBITAL_GROUP_HYBRID_MPI": "auto"}):
            with self.subTest(**settings), patch.dict(os.environ, settings):
                world = _World(1)
                with self.assertRaisesRegex(NotImplementedError, "PARSEC_ORBITAL_GROUP_HYBRID_MPI=auto"):
                    self._service(0, _Comm(world, 0), decomposition, weighted)

    def test_the_sectors_of_an_abelian_group_are_built_as_before(self) -> None:
        import cupy as cp

        plain, decomposition = self._channel(cp, self.abelian, weighted=False)
        world = _World(1)
        with patch.dict(os.environ, _ON):
            service = self._service(0, _Comm(world, 0), decomposition, plain)
        self.assertIsNone(service.weighting)
        representations, columns = _selection(plain)
        with patch.dict(os.environ, _ON):
            service.handle("exx_channel", dict(channels=[dict(
                id=1, channel=None, representations=representations, columns=columns,
                occupations=plain.occupations, spin_weight=2.0,
                volume_element=float(self.grid.volume_element))]))
        orbitals = service.objects[1].orbitals
        self.assertEqual(orbitals.images, ())
        self.assertIsNone(orbitals.partner_counts)
        self.assertIs(orbitals.partner_occupations(), orbitals.occupations)


if __name__ == "__main__":
    unittest.main()
