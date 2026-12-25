# Gas Network Simulator

This workflow computes the steady pressures and flows in a natural gas distribution network and compares network designs. It is a port of [PandaNGas](https://github.com/IntegrCiTy/PandaNGas) by Pablo Puerto (IntegrCiTy, Mines Albi), a network design and simulation tool in the style of pandapower, released under the Apache License 2.0. The original README is kept in `docs/UPSTREAM_README.md` and the original package in `pandangas/`.

## Method

A network has buses on nominal pressure levels (HP 5 bar, MP 1 bar, BP+ 0.1 bar and BP 25 mbar, all gauge), pipes between buses of one level, loads in kW, feeders and pressure-reducing stations between levels. The levels are solved one by one from the lowest pressure upwards, so the flow through a station becomes a load on the level above it. On one level the unknowns are the bus pressures $p$ and the pipe mass flows $\dot m$, with the equations

$$A \dot m = w, \qquad p_i - p_j = \Delta p(\dot m_{ij}), \qquad p_s = p_{\text{set},s}$$

where:

- $A$ is the oriented incidence matrix of the level,
- $w$ holds the withdrawals of the buses, the load power divided by the lower heating value of 38.1 MJ/kg at load buses and zero at plain buses,
- $\Delta p$ is the Darcy-Weisbach pressure drop of a pipe with the Clamond solution of the Colebrook equation,
- $s$ runs over the buses fed by a feeder or a station, held at their set pressure.

The gas is methane, with its density and viscosity from the thermo package at the nominal pressure of the level and the ground temperature. A design is feasible when the loads keep their minimum pressure (2200 Pa gauge by default), the pipe velocities stay at or below 2 m/s and the feeders and stations stay within their power limits. These limits come from PandaNGas.

## Operations

| Operation | Kind | Purpose |
| --- | --- | --- |
| `example_network` | unary | A bundled synthetic network as JSON text |
| `simulate_network` | output stream | Pressures, flows, velocities and source loadings, beside the spanning-tree benchmark |
| `compare_designs` | output stream | One row per pipe diameter, with the pressure margin, the top velocity, the load capacity and the pipe volume |

The network is JSON text with the keys `buses`, `pipes`, `loads`, `feeders` and `stations`, in the format that `example_network` returns. Pressures are gauge pressures in Pa. An empty network stands for the bundled district. The capacity of a design is the largest common factor on all loads that keeps the design feasible, found by bisection.

## Evidence

**Reproduction.** PandaNGas publishes its reference values in its tests. The original code no longer runs with current pandas, and current thermo releases choose other property methods by default, which move the results by about 1 %. After small fixes for pandas and with the viscosity method `DIPPR_PERRY_8E` and the Peng-Robinson density pinned, all 22 original tests pass. The original procedure, available as the option "Reproduce PandaNGas exactly", gives these values.

| Quantity | Published | Reproduced |
| --- | --- | --- |
| BP pressure at BUS2 | 1962.7 Pa | 1962.7 Pa |
| BP pressure at BUS3 | 1827.8 Pa | 1827.8 Pa |
| MP pressures at BUS1, BUS2, BUS3 | 89968.3, 89949.1, 89945.3 Pa | 89968.3, 89949.1, 89945.3 Pa |
| Pressure drop of one pipe, 0.005 kg/s over 100 m | 61.8 Pa | 61.8 Pa |
| BP gas density | 0.017 kg/m³ | 0.017 kg/m³ |

**A correction of the physics.** PandaNGas evaluates the gas density at the gauge pressure of a level as if it were absolute. At 25 mbar gauge this gives 0.017 kg/m³ instead of 0.709 kg/m³, so the gas is about 42 times too light and the pressure drops and velocities come out far too high. In the reference network the original predicts 9.8 m/s and a pressure of 1827.8 Pa at BUS3, below the minimum of 2200 Pa. With absolute pressure the velocity is 0.24 m/s and the pressure 2483.9 Pa. Absolute pressure is the default of this workflow, and the original behaviour stays available as an option.

**Held-out data.** The method has no fitted parameters and uses no measured data, so there is nothing to hold out. The evidence comes from the reproduction above and from the checks below.

**A simple benchmark.** The simplest sensible method cuts the loops of a level with a breadth-first spanning tree from the sources, so the mass balance alone fixes the flows, and then marches pipe by pipe from the set pressures. On a radial network it equals the full solution to within $10^{-6}$ Pa, which the tests check. On the bundled district, with two loops and 370 kW of load, the full solution leaves the weakest load N9 at 2374.0 Pa, a margin of 174 Pa, while the tree benchmark predicts 2155.7 Pa and would call the design infeasible. The largest gap between the two is 218 Pa. The loops therefore matter, and the page shows both values side by side.

**Several starts.** The method is deterministic and has no random weights. In their place, the solver repeats itself from random starting flows, including reversed ones. On the bundled networks the pressures of three to five starts agree to within $10^{-11}$ Pa, and the scaled residual stays below $10^{-12}$.

**Design comparison.** For the district with all BP pipes of one diameter, 50 mm and 63 mm pipes leave N9 below its minimum pressure (margins of $-1204$ Pa and $-142$ Pa, capacities of 0.46 and 0.80). 80 mm is the smallest feasible diameter, with a margin of 174 Pa and a capacity of 1.29. Larger BP pipes raise the capacity only to 1.43, because the 80 mm MP pipe to the station then reaches 2 m/s first.

## Limitations

- The model covers surface distribution networks only, with steady isothermal flow and a constant density per level, taken at the nominal level pressure rather than the local pressure. This suits low-pressure networks with small pressure drops and is crude for long high-pressure lines.
- The gas is pure methane, without composition, and the heating value is fixed at 38.1 MJ/kg.
- A bus can carry one load, one feeder or one side of one station.
- Without `roughness_m`, the roughness of a pipe comes from the nearest entry for its material in the tables of the fluids package, as in PandaNGas. For "steel" this gives 1 mm, the roughness of an old and corroded pipe. New steel is closer to 0.05 mm and polyethylene to 0.007 mm.
- The friction factor blends linearly between the laminar value below a Reynolds number of 2000 and the turbulent value above 4000. PandaNGas switches abruptly at 2040, which stalls the solver for some networks.

## Data

The networks are synthetic. The reference network comes from the code of the PandaNGas tests, and the district was invented for this workflow. No measured data are included. The property data come from the thermo, chemicals and fluids packages under their own MIT licences.

## Licence and credit

PandaNGas was written by Pablo Puerto for the IntegrCiTy project and is released under the Apache License 2.0, kept unchanged in `LICENSE`. The files `gasnet.py`, `workflow.py`, `page.py` and the new tests are additions of this port under the same licence. The changes to the files of the original are listed in `CHANGELOG.md`.

## Running the tests

```
pip install -r requirements.txt perd-worker[page] pytest
pytest tests
```
