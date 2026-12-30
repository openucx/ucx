#!/usr/bin/env python3
# Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
# See file LICENSE for terms.

import argparse
from collections import deque
from functools import partial
import logging
import math
from pathlib import Path
import re
import signal
from statistics import median
import sys
import time

from conf import configure_logging
from drop_tool_runner import DropToolRunner
from ucx_perf_runner import UcxPerfRunner


logger = logging.getLogger(__name__)


MESSAGE_SIZE = 1024**2
ANY_BANDWIDTH = (0, math.inf)
BANDWIDTH_SAMPLE_COUNT = 3
FAILOVER_CHANGE_CAP = 0.30
REQUIRED_FAILOVER_FRACTION = 0.90
RECOVERY_TOLERANCE = 0.05
PHASE_TIMEOUT = 30
RECOVERY_TIMEOUT = 90

ENDPOINT_CONFIG_TITLE_RE = re.compile(r"\bcfg#\d+\b")
LOOPBACK_CONFIG_TITLE_RE = re.compile(r"^perftest self cfg#\d+\b")
PUT_OPERATION_PREFIX = "remote memory write by ucp_put* "
TABLE_BORDER_RE = re.compile(r"\+[-+]+$")
RAIL_CONFIG_ENTRY_RE = re.compile(r"(?:(?P<share>\d+)% on )?\w+/(?P<device>[\w.-]+):\d+")


def validate_args(args, devices):
    if len(devices) < 2 or len(set(devices)) != len(devices):
        raise ValueError("Specify at least two distinct device names")
    if any(not dev or ":" in dev for dev in devices):
        raise ValueError("Specify IB device names without port suffixes")
    if not 0 <= args.sl <= 15 or not 0 <= args.traffic_class <= 255:
        raise ValueError("SL must be 0..15 and traffic class must be 0..255")


def run_test(args):
    devices = args.devices.split(",")
    validate_args(args, devices)
    args.output.mkdir(parents=True, exist_ok=True)
    perftest = partial(UcxPerfRunner, executable=args.perftest, devices=devices,
                       cpu=args.cpu, sl=args.sl, traffic_class=args.traffic_class,
                       mode=args.mode, message_size=MESSAGE_SIZE)
    drop_rail = partial(DropToolRunner, executable=args.drop_tool, device=devices[0],
                        sl=args.sl, traffic_class=args.traffic_class)
    all_rails = set(devices)
    surviving_rails = set(devices[1:])

    logger.info("Run 1: calibrate the bandwidth change")
    calibration = perftest(log=args.output / f"{args.mode}-calibration.csv")
    change = calibrate_bandwidth(calibration, drop_rail(), all_rails, surviving_rails)
    logger.info("Calibrated change: %+.1f%%", change * 100)

    logger.info("Run 2: measure before, during, and after the drop")
    recovery = perftest(log=args.output / f"{args.mode}-recovery.csv")
    before, during, after = check_recovery(
        recovery, drop_rail(), all_rails, surviving_rails, change
    )
    logger.info("PASS (%s): %.2f before, %.2f during, %.2f after (MiB/s)",
                args.mode, before, during, after)


def calibrate_bandwidth(perf, drop, all_rails, surviving_rails):
    with perf:
        baseline = measure_on_rails(perf, "Calibration baseline", all_rails)

        log_offset = perf.ucx_log_path.stat().st_size
        with drop:
            failed_over = measure_on_rails(
                perf, "Calibration with rail dropped", surviving_rails,
                offset=log_offset, drop=drop
            )
    return failed_over / baseline - 1


def check_recovery(perf, drop, all_rails, surviving_rails, calibrated_change):
    with perf:
        before = measure_on_rails(perf, "Before drop", all_rails)
        failover_bounds, recovery_bounds = bandwidth_bounds(before, calibrated_change)

        drop_offset = perf.ucx_log_path.stat().st_size
        with drop:
            during = measure_on_rails(
                perf, "During drop", surviving_rails,
                offset=drop_offset, bounds=failover_bounds, drop=drop
            )
            recovery_offset = perf.ucx_log_path.stat().st_size

        recovery_deadline = time.monotonic() + RECOVERY_TIMEOUT
        if recovery_bounds == ANY_BANDWIDTH:
            wait_for_rails(perf, all_rails, deadline=recovery_deadline,
                           offset=recovery_offset)

        after = measure_bandwidth(
            perf, "After drop", deadline=recovery_deadline, bounds=recovery_bounds
        )
        # The bandwidth check can confirm recovery if UCX reuses a configuration.
        restored_rails = latest_put_rails(perf.ucx_log_path, recovery_offset)
        if restored_rails is not None and restored_rails != all_rails:
            raise RuntimeError(f"Unexpected recovery rails: {sorted(restored_rails)}")
    return before, during, after


def bandwidth_bounds(baseline, calibrated_change):
    capped_change = min(FAILOVER_CHANGE_CAP, max(-FAILOVER_CHANGE_CAP, calibrated_change))
    required_change = REQUIRED_FAILOVER_FRACTION * capped_change
    if abs(required_change) <= RECOVERY_TOLERANCE:
        logger.info("Calibrated change overlaps the recovery band. "
                    "Requiring a new all-rail configuration after the drop.")
        return ANY_BANDWIDTH, ANY_BANDWIDTH

    failover_limit = baseline * (1 + required_change)
    failover_bounds = (0, failover_limit) if required_change < 0 else (failover_limit, math.inf)
    recovery_bounds = (baseline * (1 - RECOVERY_TOLERANCE),
                       baseline * (1 + RECOVERY_TOLERANCE))
    return failover_bounds, recovery_bounds


def measure_on_rails(perf, label, rails, *, offset=0, bounds=ANY_BANDWIDTH, drop=None):
    deadline = time.monotonic() + PHASE_TIMEOUT
    wait_for_rails(perf, rails, deadline=deadline, offset=offset, drop=drop)
    return measure_bandwidth(perf, label, deadline=deadline, bounds=bounds, drop=drop)


def measure_bandwidth(perf, label, *, deadline, bounds=ANY_BANDWIDTH, drop=None):
    perf.discard_pending_samples()
    samples = deque(maxlen=BANDWIDTH_SAMPLE_COUNT)
    skip_first_report = True
    last_median = None
    minimum, maximum = bounds

    while time.monotonic() < deadline:
        if drop is not None:
            drop.check_running()
        sample = perf.sample()
        if sample is None:
            time.sleep(0.05)
            continue
        if skip_first_report:
            # This interval can include traffic from the prior phase.
            skip_first_report = False
            continue
        if sample == 0:
            samples.clear()
            continue

        samples.append(sample)
        if len(samples) < BANDWIDTH_SAMPLE_COUNT:
            continue
        last_median = median(samples)
        if minimum <= last_median <= maximum:
            perf.check_running()
            if drop is not None:
                drop.check_running()
            logger.info("%s: %.2f MiB/s", label, last_median)
            return last_median

    raise TimeoutError(f"{label} timed out. "
                       f"Last median: {last_median}. Expected bounds: {bounds}")


def wait_for_rails(perf, expected, *, deadline, offset=0, drop=None):
    rails = None
    while time.monotonic() < deadline:
        perf.check_running()
        if drop is not None:
            drop.check_running()
        rails = latest_put_rails(perf.ucx_log_path, offset)
        if rails == expected:
            return
        time.sleep(0.05)
    raise TimeoutError(f"Timed out waiting for PUT rails {sorted(expected)}. Observed: {rails}")


def latest_put_rails(path, offset):
    last_rails = None
    pending_rails = None
    is_loopback = False
    in_put_table = False

    with path.open("rb") as log:
        log.seek(offset)
        for raw in log:
            if not raw.endswith(b"\n"):
                break
            line = raw.decode(errors="replace").rstrip()
            # UCX prefixes the rows with log metadata. Take only the cells.
            cells = [cell.strip() for cell in line.split("|")[1:-1]]
            if len(cells) == 1:
                title = cells[0]
                if ENDPOINT_CONFIG_TITLE_RE.search(title):
                    is_loopback = LOOPBACK_CONFIG_TITLE_RE.match(title) is not None
                    in_put_table = False
                    pending_rails = None
                else:
                    in_put_table = is_loopback and title.startswith(PUT_OPERATION_PREFIX)
                continue

            if not in_put_table:
                continue
            if len(cells) == 3 and cells[0][:1].isdigit():
                size_range, _, config = cells
                low, _, high = size_range.partition("..")
                if message_bytes(low) <= MESSAGE_SIZE <= message_bytes(high or low):
                    pending_rails = configured_rails(config)
            elif pending_rails is not None and TABLE_BORDER_RE.search(line):
                last_rails = pending_rails
                in_put_table = False
    return last_rails


def configured_rails(config):
    entries = list(RAIL_CONFIG_ENTRY_RE.finditer(config))
    # A single rail can omit the percentage and carry all traffic.
    implicit_share = 100 if len(entries) == 1 else 0
    return {entry["device"] for entry in entries
            if int(entry["share"] or implicit_share) > 0}


def message_bytes(value):
    if value == "inf":
        return math.inf
    units = "KMGTPE"
    if value[-1] in units:
        return int(value[:-1]) * 1024 ** (units.index(value[-1]) + 1)
    return int(value)


def interrupted(signum, frame):
    raise KeyboardInterrupt("Interrupted")


def main():
    parser = argparse.ArgumentParser(
        description="Calibrate a rail drop, then measure failover and recovery on a fresh run."
    )
    parser.add_argument("--perftest", default="ucx_perftest")
    parser.add_argument("--drop-tool", default="/hpc/local/oss/ucx/fault_tolerance/ucx_drop_tool")
    parser.add_argument("--devices", required=True, help="Comma-separated active IB device names")
    parser.add_argument("--cpu", required=True, help="CPU affinity list for ucx_perftest")
    parser.add_argument("--sl", type=int, required=True)
    parser.add_argument("--traffic-class", type=int, required=True)
    parser.add_argument("--mode", choices=("auto", "token"), default="auto")
    parser.add_argument("--output", type=Path, default=Path("fault-tolerance-logs"))
    args = parser.parse_args()

    configure_logging()
    signal.signal(signal.SIGTERM, interrupted)
    try:
        run_test(args)
    except (OSError, RuntimeError, ValueError, KeyboardInterrupt) as error:
        logger.error("FAIL: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
