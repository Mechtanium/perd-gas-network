# Changelog

## 0.1.0

- First version as a PERD workflow, ported from PandaNGas by Pablo Puerto (IntegrCiTy) at commit dd16c9f.
- Small fixes let the original package run on pandas 3, and two pinned property methods of thermo reproduce the reference values of its tests.
- The gas properties use absolute pressure by default. An option restores the gauge pressure of the original.
- The pressure drop is odd in the flow and the friction factor is continuous between laminar and turbulent flow.
- The solver works on scaled unknowns, starts from a spanning-tree solution, checks its residual and can repeat itself from random starts.
- A spanning-tree benchmark stands beside the pressures, and a design comparison reports the load capacity of several pipe diameters.
