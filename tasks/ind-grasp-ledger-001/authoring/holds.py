"""Report the stability of the measured jaw holds with perturbed boundaries."""

import json
from pathlib import Path
import sys
import h5py
import numpy as np
from crosscheck import operations

HERE = Path(__file__).resolve().parent


def inspect(folder):
    plan = json.loads((HERE / "protocol.json").read_text())
    truth = json.loads((HERE.parent / "tests/gt.json").read_text())
    for packet, record in sorted(plan["tests"].items()):
        with h5py.File(folder / (record + ".h5"), "r") as h:
            t = h["timestamps/gripper_positions"][:] - h["timestamps/measured_force"][0]
            w = 1000 * h["robot_state/gripper_positions"][:].sum(axis=1)
            offset = (
                np.ceil(
                    15
                    * max(
                        h["timestamps/" + s][0] - h["timestamps/measured_force"][0]
                        for s in ["hama1", "hama2"]
                    )
                )
                / 15
            )
        events = list(operations(t, w))
        for j, (close, reopen) in enumerate(
            zip(events[::2], events[1::2], strict=True), 1
        ):
            a, b = close[1] + 0.26, reopen[0] - 0.15
            vals = w[(a < t) & (t < b)]
            median = float(np.median(vals))
            assert abs(median - truth[packet][j - 1]["gap_mm"]) <= 5.1e-7
            grid = [-0.1, -0.05, 0, 0.05, 0.1]
            shift = max(
                abs(float(np.median(w[(a + i < t) & (t < b + k)])) - median)
                for i in grid
                for k in grid
            )
            yield dict(
                hold=packet + str(j),
                window_s=[a - offset, b - offset],
                count=len(vals),
                gap_mm=median,
                min_mm=float(vals.min()),
                max_mm=float(vals.max()),
                max_median_shift_mm=shift,
            )


if __name__ == "__main__":
    print(json.dumps(list(inspect(Path(sys.argv[1]))), indent=2))
