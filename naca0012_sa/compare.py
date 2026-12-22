"""Report differences against the same Family II level of the TMR CFL3D PV study."""

import argparse
import csv
import json
from pathlib import Path

# https://tmbwg.github.io/turbmodels/NACA0012numerics_val/cfl3d_results_sa_withN.dat
# Family II only, ordered from 7169x2049 to 225x65. No level 7 in that zone.
REFERENCE = {
    1: (1.0909206802, 0.012212650036, 0.00601185795, 0.0062007920863, 0.0068494516592),
    2: (1.0905879167, 0.012210134833, 0.006012581254, 0.0061975535789, 0.006914651126),
    3: (1.089737006, 0.012221260434, 0.0060277949597, 0.0061934654739, 0.0070773634678),
    4: (1.0887717845, 0.012313922876, 0.0061245352671, 0.0061893876084, 0.0071951513391),
    5: (1.0876127045, 0.012781552463, 0.0065992188351, 0.0061823336283, 0.0070521871224),
    6: (1.0831563192, 0.014948520014, 0.0088332409137, 0.0061152791007, 0.0061969234249),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    level = json.loads((args.run / "config.json").read_text())["level"]
    if level not in REFERENCE:
        parser.error("NASA does not tabulate a CFL3D Family II value for this level")
    with (args.run / "history.csv").open() as f:
        for record in csv.DictReader(f):
            last = record
    print(f"Family II.{level}, iteration {last['step']}, PV enabled")
    print("Quantity       PINN           CFL3D         PINN - CFL3D")
    for key, ref in zip(("CL", "CD", "CDp", "CDv", "Cm"), REFERENCE[level]):
        pred = float(last[key])
        print(f"{key:6}  {pred:14.8g}  {ref:14.8g}  {pred - ref:+14.8g}")


if __name__ == "__main__":
    main()
