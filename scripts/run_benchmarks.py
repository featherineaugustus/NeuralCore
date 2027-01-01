#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run neuralcore_benchmarks, save raw JSON without machine identifiers, and print a summary.

Usage: python scripts/run_benchmarks.py <path to neuralcore_benchmarks> <output.json>
"""

import json
import subprocess
import sys
from pathlib import Path


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    executable, output = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    command = [
        str(executable),
        "--benchmark_format=json",
        "--benchmark_repetitions=5",
        "--benchmark_min_time=0.2s",
        "--benchmark_min_warmup_time=0.05",
        "--benchmark_enable_random_interleaving=true",
    ]
    result = json.loads(subprocess.run(command, check=True, stdout=subprocess.PIPE).stdout)

    # The host name and install path identify the machine's owner, not its performance.
    result["context"].pop("host_name", None)
    result["context"]["executable"] = executable.name
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")

    rows = {}
    for entry in result["benchmarks"]:
        if entry["run_type"] == "aggregate":
            rows.setdefault(entry["run_name"], {})[entry["aggregate_name"]] = entry
    print("| Benchmark | Median time | Median throughput | Time CV |")
    print("|---|---:|---:|---:|")
    for name, stats in rows.items():
        median = stats["median"]
        if "FLOP/s" in median:
            rate = f"{median['FLOP/s'] / 1e9:.2f} GFLOP/s"
        else:
            rate = f"{median['items_per_second'] / 1e6:.0f} M elements/s"
        time_us = median["real_time"] / 1e3  # Google Benchmark defaults to nanoseconds
        print(f"| `{name}` | {time_us:,.2f} us | {rate} | {stats['cv']['real_time']:.1%} |")


if __name__ == "__main__":
    main()
