# Meta-GGAs of bulk Si against Quantum ESPRESSO

SCAN (this code's native SCAN), r2SCAN and TPSS (libxc) of bulk Si, fcc with two atoms, on Gamma-centred 2x2x2 and
4x4x4 meshes, compared with Quantum ESPRESSO 7.5 + libxc 7.0.0 using the same FHI98PP potential and cell. The
quantities compared are E_mGGA - E_PBE of each code at its own discretization (per cell) and the band gap on the
mesh. The molecules, the meta-GGA hybrids, the keywords and the defaults are in
[`../0d_meta_gga/README.md`](../0d_meta_gga/README.md).

## Contents

- `Si_k222/<functional>/parsec.in`, `Si_k444/<functional>/parsec.in` for `pbe`, `scan`, `r2scan`, `tpss`, and
  `parsec_python.out`, the reference log of that input (one NVIDIA A100; paths shortened to repository paths, the libxc
  library as `$PARSEC_LIBXC_LIBRARY`).
- `Si_FHIPP.DAT`: a copy of `src/pp_generation/NCPPs/PBE/Si/FHI/Si_FHIPP.DAT` (Troullier-Martins, PBE, no core
  correction), found with `--pp-dir`.
- `qe/`: the Quantum ESPRESSO inputs, their settings and the cutoff error (`qe/README.md`).
- `run_examples.py` (one process per input, `main.py --gpus 1`; `--install` copies the logs of a run folder into the
  example) and `collect_results.py` (the tables below from the logs).

## Run

From the repository root, with libxc for r2SCAN and TPSS (see "Functionals of libxc" in
`src/parsec_python/README.md`):

```bash
export PARSEC_LIBXC_LIBRARY=.../libxc-7.1.2-cuda-sm80/lib/libxc.so
python src/parsec_python/main.py examples/3d_meta_gga/Si_k444/r2scan/parsec.in --pp-dir examples/3d_meta_gga --no-archive
python examples/3d_meta_gga/run_examples.py --out RUNS          # every input, logs in RUNS/<mesh>/<functional>/
python examples/3d_meta_gga/collect_results.py [--runs RUNS]
```

Settings of every input: a = 10.26 bohr (lattice vectors (0, a/2, a/2), ...), atoms at 0 and a/4 (1, 1, 1),
`Grid_Spacing` 0.20 bohr, `Expansion_Order` 12, `Cubic_Spline`, `States_Num` 8, `Fermi_Temp` 10 K (occupations 1
and 0), `Convergence_Criterion` 1e-6 Ry. The mesh is `Monkhorst_Pack_Grid n n n` with a zero
`Monkhorst_Pack_Shift`: QE's Gamma-centred mesh, reduced to its irreducible wedge with the density symmetrized;
these cells run on the Fortran-derived routines (the default for these grids, as the log says). The wedge has 4 and
14 k-points (`PARSEC_FORTRAN_MESH_WEDGE=auto`, the default since 28 November 2026; a WARNING of the log says so): it
keeps the 12 of the 48 operations of the space group that keep the finite-difference operators of this oblique grid
(the other 36 turn a grid axis onto another direction) and takes each point at its shortest images modulo the
reciprocal lattice, the images of a point of the zone boundary sharing its weight. The discrete Bloch Hamiltonian of
the grid is invariant neither under those 36 operations nor under `k -> k + G`, so that this wedge, not PARSEC 1.5's,
gives the energy of the whole mesh at its shortest images on the same grid (Si with PBE at 0.45 bohr, the Gamma-centred
4x4x4 mesh: bit for bit, against 1.5e-5 Ry with PARSEC 1.5's wedge; the row of `PARSEC_FORTRAN_MESH_WEDGE` in
`src/parsec_python/acceleration/README.md`). `PARSEC_FORTRAN_MESH_WEDGE=off` keeps PARSEC 1.5's wedge of all 48
operations at the folded representatives (3 and 8 k-points), with which the logs before 29 November 2026 were made:
on the tree of the logs here it gives every printed number of those logs again (the TPSS logs add the line of the
floor of `tau`, see below). Against it the logs move by 1e-8 Ry (PBE), 4e-8 to 2.1e-7 Ry (r2SCAN, TPSS, SCAN 4x4x4)
and 1.1e-6 Ry (SCAN 2x2x2) in the totals, E - E_PBE by at most 0.001 mRy, the SCAN gaps by -0.8 meV (2x2x2) and -0.4
meV (4x4x4), toward QE's, the other gaps within 0.02 meV; SCAN takes 20 and 19 iterations instead of 18 and 17.
The functional lines are those of the molecules: `Correlation_Type: scan`, `LibXC_Functional: mgga_x_r2scan
mgga_c_r2scan`, and TPSS in PARSEC 1.5's form (`Use_LibXC`, `Func_Id_X: 202`, `Func_Id_C: 231`). The default
density gradient (`auto`) is the orbital form for SCAN and r2SCAN and the density form for TPSS (its log says so).

## Against Quantum ESPRESSO

QE at 200 Ry, dual 8. PBE:

| mesh | E this code (Ry/cell) | E QE (Ry/cell) | difference (Ry) | gap this code (eV) | gap QE (eV) | dgap (meV) |
|---|---|---|---|---|---|---|
| 2x2x2 | -15.57491211 | -15.57491928 | +7.17e-06 | 0.6102 | 0.6102 | -0.0 |
| 4x4x4 | -15.74871177 | -15.74871754 | +5.77e-06 | 0.7002 | 0.7002 | -0.0 |

The logs are of 29 November 2026. Their k-point loop takes the Rayleigh-Ritz step of the filtered block itself
(`PARSEC_KPOINT_GENERALIZED_RITZ_ROUTES=all`, the default since 28 November 2026; the route line of the logs reads
"filter and Rayleigh-Ritz on the device"): every total, level (Ry) and iteration count is that of
`PARSEC_KPOINT_GENERALIZED_RITZ_ROUTES=block` (a QR in every pass, as before) to the printed digits.
Their defaults integrate the Kleinman-Bylander energies exactly on the logarithmic
mesh (Simpson's value to 1e-12 relative, as QE) and Fourier-filter the local potential and the projectors to the grid
(`PARSEC_LOCAL_FILTER=all`, the default since 23 November 2026): the PBE totals lie 7.2e-6 and 5.8e-6 Ry per cell
above QE's. With the tables of the file (`PARSEC_LOCAL_FILTER=off`, as the logs of 23 November 2026 were made) they
lie 1.6e-6 and 1.5e-6 Ry below: the filter raises the totals by 8.8e-6 and 7.2e-6 Ry per cell at this spacing and
placement, changes E - E_PBE of the meta-GGAs by at most 0.003 mRy, and leaves the gaps (within 0.1 meV) and the SCF
iterations as they were. PARSEC's trapezoid on the logarithmic mesh, with which the logs
before 23 November 2026 were made, puts the totals 3.34e-4 and 3.40e-4 Ry lower (`PARSEC_KB_QUADRATURE=trapezoid`
on the defaults), as QE with those coefficients moves by -3.3e-4 to -3.6e-4 Ry per cell (`qe/README.md`).
`PARSEC_FORTRAN_NUMERICS=on`, which takes the trapezoid and the file's tables together with PARSEC 1.5's other
numerics, keeps the wedge of 4 and 14 k-points (`PARSEC_FORTRAN_MESH_WEDGE` is not in it: it acts only on
Fortran-derived routines that the run chose itself, and `Use_Fortran_Routines: .true.` keeps PARSEC 1.5's wedge) and
gives the PBE totals -15.57525518 and -15.74905938 Ry; with `PARSEC_FORTRAN_MESH_WEDGE=off` as well it gives the
totals of the logs before 23 November 2026 to the printed digits (-15.57525517 and -15.74905936 Ry). In E - E_PBE
the trapezoid cancels to 3 microRy: the meta-GGA rows below move by at most 0.003 mRy, the gaps by at most 0.1 meV.
Meta-GGAs, E - E_PBE in mRy per cell:

| functional | mesh | E - E_PBE this code (mRy) | E - E_PBE QE (mRy) | this code - QE (mRy) | gap this code (eV) | gap QE (eV) | dgap (meV) | SCF iterations | gradient form |
|---|---|---|---|---|---|---|---|---|---|
| SCAN | 2x2x2 | -7.778 | -7.687 | -0.090 | 0.7946 | 0.7932 | +1.4 | 20 | orbital |
| SCAN | 4x4x4 | -9.588 | -9.443 | -0.145 | 0.9649 | 0.9605 | +4.4 | 19 | orbital |
| r2SCAN | 2x2x2 | +0.407 | +0.516 | -0.109 | 0.7651 | 0.7648 | +0.3 | 15 | orbital |
| r2SCAN | 4x4x4 | -5.981 | -5.888 | -0.092 | 0.8563 | 0.8560 | +0.3 | 16 | orbital |
| TPSS | 2x2x2 | +14.548 | +14.650 | -0.102 | 0.9631 | 0.9628 | +0.3 | 18 | density |
| TPSS | 4x4x4 | +20.197 | +20.288 | -0.091 | 0.8711 | 0.8709 | +0.2 | 17 | density |

E - E_PBE agrees within 0.09 to 0.15 mRy per cell, which is QE's own scatter of the meta-GGA totals between 120 and
250 Ry (+-0.15 mRy per cell, `qe/README.md`); the gaps of r2SCAN and TPSS within 0.3 meV, SCAN's within 1 to 5 meV
(SCAN's grid sensitivity, see `../0d_meta_gga/README.md`; QE's SCAN gap moves by 1-2 meV with its cutoff). At
h = 0.16 bohr the differences are the same to 0.08 mRy (r2SCAN -0.10 and -0.09, SCAN -0.16 and -0.10 mRy; the gaps
of SCAN +1.7 and +0.8 meV, of r2SCAN +0.2 meV).

## TPSS at the Gamma point alone

In a cell sampled at the Gamma point alone, every occupied orbital can have a zero gradient at the same points (in Si
the bond centres, at the density maximum), where `tau` and `sigma` vanish together. TPSS-type functionals
(`z = tau_W/tau`; the density form of the gradient under `auto`) have `vtau` and `vsigma` growing like `1/tau` there:
on the grid, spikes of `vtau` at the points next to the centres (+4 at 0.18 bohr from them at h = 0.25 bohr), and a
ratio of round-off where a grid point lies on a centre (h = 0.40). Two defaults handle them: the smooth floor of
`tau` of the functionals of `z` (`PARSEC_META_GGA_TAU_REGULARIZATION=auto`, `tau + tau_r exp(-tau/tau_r)` with
`tau_r = 3e-3 tau_unif`; the log says so) and the floor of the mixed `vtau` (`PARSEC_META_GGA_VTAU_FLOOR=auto`), which
keeps Anderson's extrapolation from turning the kinetic coefficient `1 + vtau` negative beside the centres (there the
energy jumped to +200 Ry, with levels of -100 Ry). The `tpss` input of `Si_k222` with `Monkhorst_Pack_Grid 1 1 1`
(`main.py`, `Max_Iter 200`, `Convergence_Criterion 1e-6 Ry`; A100, 28 November 2026; SRE the charge-weighted one of
the log):

| h (bohr) | defaults | both switches `off` | E - E_PBE (mRy) | gap (eV) |
|---|---|---|---|---|
| 0.40 | 21 iterations | 22 iterations (1.9e-6 Ry lower) | -41.512 | 3.631 |
| 0.25 | 181 iterations (45 to 2e-4 Ry) | 200, stalled (SRE 2.8e-2 to 0.17 in the last 100) | -43.422 | 3.736 |
| 0.16 | 200, stalled (SRE 0.07 to 0.30) | 200, stalled | - | - |

QE gives -43.673 mRy and 3.801 eV (QE 7.5 at Gamma): at h = 0.25 the difference is +0.25 mRy and -65 meV. The floor
of `tau` moves the h = 0.25 energy by 6.5e-5 Ry from that of the stalled loop (the factor `1e-2`: 64 iterations, 5.7e-4
Ry). At h = 0.16 the spikes beside the centres widen the spectrum the Chebyshev filter covers and its subspaces do not
converge from step to step (largest eigensolver residual 0.2 to 0.8 Ry); `Chebyshev_Degree 30` (an SRE of 1.4e-2 to
0.38) and the factor 1e-2 (5e-4 to 0.63) do not change that. The k-point loop of the check script below
(`--kmesh 1 --functional tpss`) writes no `Kpoint_Method` and does not symmetrize the density: with both switches
`off` its loop at h = 0.40 reached +413 Ry (levels down to -1700 Ry); under the defaults no loop jumps, but in the
last 100 of 200 iterations the SRE stays between 1.6e-5 and 1.1e-3 at h = 0.40 (the energy within 5e-8 Ry) and between
2.3e-4 and 2.6e-2 at h = 0.25 (within 9e-5 Ry); the orbital form (`--gradient orbital`) converges at h = 0.25 in 165
iterations. Use a k-mesh: the 2x2x2 and 4x4x4 rows above converge in 18 and 17 iterations, bit for bit with and without
the two switches. SCAN and r2SCAN, written with `alpha`, are not affected.

## Costs

`main.py` on one A100 (the logs: first run of each input with an empty kernel cache on the node's local disk, after
one discarded run on each GPU, four inputs side by side, one per GPU; program wall time, setup included, one process
per input; peak device memory of the process):

| mesh | irreducible k-points | functional | SCF iterations | wall (s) | peak device memory (GiB) |
|---|---|---|---|---|---|
| 2x2x2 | 4 | PBE | 12 | 5.5 | 0.7 |
| 2x2x2 | 4 | SCAN | 20 | 13.3 | 0.9 |
| 2x2x2 | 4 | r2SCAN | 15 | 11.3 | 0.9 |
| 2x2x2 | 4 | TPSS | 18 | 12.2 | 0.9 |
| 4x4x4 | 14 | PBE | 11 | 9.6 | 1.1 |
| 4x4x4 | 14 | SCAN | 19 | 24.2 | 1.2 |
| 4x4x4 | 14 | r2SCAN | 16 | 21.3 | 1.2 |
| 4x4x4 | 14 | TPSS | 17 | 21.8 | 1.2 |

The orbital terms of a meta-GGA (`tau` of the orbitals of every k-point and `-div(vtau grad)` in every Bloch
Hamiltonian) and the evaluation of libxc on the GPU make a meta-GGA run 2.1 to 2.5 times as long as PBE here. The
logs (29 November 2026) solve 4 and 14 k-points: the same inputs with `PARSEC_FORTRAN_MESH_WEDGE=off` (3 and 8, the
k-points of the logs before), run beside them on the same node with the same protocol, took 5.2, 12.7, 11.1 and
11.3 s at 2x2x2 and 6.9, 17.4, 16.2 and 16.0 s at 4x4x4 (in the order of the table; the eigensolver at 4x4x4 5.4,
7.9, 7.6 and 7.8 s against the logs' 7.6, 12.0, 10.9 and 11.3 s): the logs are 2 to 8 % longer at 2x2x2 and 31 to
39 % at 4x4x4, with 0.03 to 0.21 GiB more device memory. The Rayleigh-Ritz step of the filtered block, whose
kernels are compiled ahead on background threads with the others of a run (`PARSEC_CUPY_COMPILE_AHEAD=auto`), takes
0.0 to 0.3 s less eigensolver time than `PARSEC_KPOINT_GENERALIZED_RITZ_ROUTES=block` on every input: on another
node, with this protocol and two runs of each input, the program walls are 0.04 to 0.44 s shorter on average (PBE
2x2x2 5.39 to 5.41 against 5.52 to 5.60 s, SCAN 4x4x4 23.54 to 23.57 against 23.99 to 24.00 s; A100, 29 November
2026; the logs' node was 0.05 to 0.7 s slower for the same input); with a warm kernel cache the eigensolver took 0.0
to 0.4 s less on PARSEC 1.5's wedge (program wall PBE 2x2x2 2.4 against 2.5 to 2.6 s, SCAN 4x4x4 14.1 to 14.2 s on
both routes; A100, 28 November 2026). With `PARSEC_CUPY_COMPILE_AHEAD=off` these inputs took 0.3 to 1.2 s longer
(A100, 24 November 2026), and the projectors filtered to the grid (`PARSEC_LOCAL_FILTER=all`) make each application
of a Bloch Hamiltonian a little dearer. The k-point loop of these meta-GGAs takes no symmetry sectors: since 23
November 2026 a meta-GGA may solve them (`PARSEC_KPOINT_SECTOR_META_GGA=auto`), but they need a bulk orthorhombic box
of points, and the grid of this fcc cell is not one (the logs say so).

## The check script

`python -m parsec_python.acceleration.benchmarks.meta_gga_periodic_check` writes the same cell with a functional,
grid spacing and mesh (also Gamma alone and the full mesh as an explicit k-point list), runs the k-point loop in its
own process (on the GPUs where CuPy finds them) and prints energy, band edges, gap, iterations and timings as JSON:

```bash
python -m parsec_python.acceleration.benchmarks.meta_gga_periodic_check --functional pbe,scan,r2scan,tpss \
    --kmesh 1,2,4 --spacing 0.20 [--gradient density|orbital] [--term-timing] [--program] --out results
```

`r2scan` and `tpss` are libxc's there (`LibXC_Functional`); `scan` is the native SCAN.
