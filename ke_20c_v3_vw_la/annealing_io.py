# SPDX-License-Identifier: Apache-2.0
"""Record the actual live LA state at existing inference events."""
import csv
import json
from pathlib import Path


def record_annealing(aggregator, network_dir, step):
    state=aggregator.snapshot(step)
    root=Path(network_dir)
    with (root/"annealing_history.jsonl").open("a",encoding="utf-8") as f:
        f.write(json.dumps(state,allow_nan=False)+"\n")
    with (root/"inferencers"/"annealing_weights_latest.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["step","last_update_step","reference","applied","term","weight",
                    "mean_abs_gradient","target","effective_weight"])
        for key,m in state["terms"].items():
            w.writerow([step,state["last_update_step"],state["resolved_reference"],state["last_update_applied"],
                        key,m["weight"],m["mean_abs_gradient"],m["target"],m["effective_weight"]])
    return state
