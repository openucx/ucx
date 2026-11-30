#!/usr/bin/env python3
#
# Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
# See file LICENSE for terms.
#

import ipaddress
import json
import os
import re
import socket
import subprocess
import time
from contextlib import suppress
from pathlib import Path

import bf3_dc_read_probe as probe


GID = 3
CONTROL_PORT = 18602
PEERS = ("bf3-01", "bf3-02")
CASES = (("RC-8M", "RC", 8 * probe.MIB, 90),
         ("DC-8M", "DC", 8 * probe.MIB, 90),
         ("RC-1G", "RC", probe.GIB, 660),
         ("DC-1G", "DC", probe.GIB, 660))


class SetupError(RuntimeError):
    pass


def endpoints():
    gids = probe.roce_v2_ipv4(probe.gid_table())
    local = next((str(entry["ipv4"]) for entry in gids
                  if entry["index"] == GID and entry["ndev"] == "ovsbr1"),
                 None)
    if not local:
        raise SetupError("GID 3 must be RoCE v2 IPv4 on ovsbr1")

    addresses = []
    for peer in PEERS:
        host = "yok-t-ipp-blossom-prod-%s.nvc.nvidia.com" % peer
        results = socket.getaddrinfo(host, None, socket.AF_INET,
                                     socket.SOCK_STREAM)
        resolved = {result[4][0] for result in results}
        if len(resolved) != 1:
            raise SetupError("expected one DNS address per BF3 node")
        addresses.append(resolved.pop())
    if len(set(addresses)) != len(PEERS) or local not in addresses:
        raise SetupError("local GID does not match the pinned BF3 DNS pair")

    index = addresses.index(local)
    remote = addresses[1 - index]
    route = subprocess.run(
        ["ip", "-j", "-4", "route", "get", remote], capture_output=True,
        text=True, check=True, timeout=10)
    records = json.loads(route.stdout)
    if (len(records) != 1 or records[0].get("dev") != "ovsbr1" or
            records[0].get("prefsrc") != local or records[0].get("gateway")):
        raise SetupError("peer must be directly reachable on the GID 3 link")
    if ipaddress.ip_address(remote).is_loopback:
        raise SetupError("peer resolved to a loopback address")
    return index, local, remote


def rendezvous(index, local, remote):
    deadline = time.monotonic() + 180
    if index == 0:
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((local, CONTROL_PORT))
            listener.listen()
            while time.monotonic() < deadline:
                listener.settimeout(max(0.1, deadline - time.monotonic()))
                conn, source = listener.accept()
                if source[0] == remote:
                    return conn
                conn.close()
    else:
        while time.monotonic() < deadline:
            try:
                return socket.create_connection((remote, CONTROL_PORT),
                                                timeout=3,
                                                source_address=(local, 0))
            except (ConnectionRefusedError, TimeoutError):
                time.sleep(1)
    raise SetupError("peer control channel did not connect")


def send(conn, message):
    conn.sendall(json.dumps(message).encode() + b"\n")


def receive(stream, action, case=None):
    data = stream.readline(4096)
    if not data.endswith(b"\n"):
        raise SetupError("incomplete peer control message")
    message = json.loads(data)
    if message.get("action") != action or message.get("case") != case:
        raise SetupError("unexpected peer control message")
    return message


def owns_listener(proc):
    fd_dir = Path("/proc/%d/fd" % proc.pid)
    sockets = set()
    with suppress(FileNotFoundError):
        for fd in fd_dir.iterdir():
            with suppress(FileNotFoundError):
                target = os.readlink(fd)
                if target.startswith("socket:["):
                    sockets.add(target[8:-1])
    for line in Path("/proc/net/tcp").read_text().splitlines()[1:]:
        fields = line.split()
        if (fields[1].endswith(":%04X" % probe.TCP_PORT) and
                fields[3] == "0A" and fields[9] in sockets):
            return True
    return False


def wait_listener(proc):
    deadline = time.monotonic() + 30
    while proc.poll() is None and time.monotonic() < deadline:
        if owns_listener(proc):
            return
        time.sleep(0.1)
    raise SetupError("owned perftest server did not listen")


def finish(process, deadline, conn_type, size, is_client, oom_before):
    proc = process["proc"]
    try:
        rc = proc.wait(timeout=max(0.1, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        rc = None
        probe.kill(process)
    output = probe.read_text(process["path"]) or ""
    rate = re.search(r"^\s*%d\s+5\s+[\d.]+\s+([\d.]+)\s" % size,
                     output, re.MULTILINE)
    data_phase = (re.search(r"Connection type\s*:\s*" + conn_type, output) and
                  re.search(r"Link type\s*:\s*Ethernet", output) and
                  re.search(r"GID index\s*:\s*3\b", output) and
                  re.search(r"Mtu\s*:\s*1024\[B\]", output) and
                  re.search(r"TX depth\s*:\s*2\b", output) and
                  re.search(r"Outstand reads\s*:\s*2\b", output) and
                  re.search(r"Number of qps\s*:\s*1\b", output) and
                  "local address:" in output and "remote address:" in output)
    errors = re.findall(r"Failed status\s*(\d+):[^\n]*?syndrom\w*\s*(0x[0-9a-f]+)",
                        output, re.IGNORECASE)
    counts = re.findall(r"scnt=(\d+), ccnt=(\d+)", output)
    oom = probe.oom_kills() - oom_before
    # The passive peer prints the bandwidth report it receives from the
    # client. Check the negotiated settings on the initiator.
    if oom or (is_client and not data_phase):
        status = "SETUP"
    elif rc is None:
        status = "HANG"
    elif rc != 0:
        status = "ERROR"
    elif rate is None:
        status = "SETUP"
    else:
        status = "PASS"
    return {"status": status, "rc": rc, "oom": oom,
            "rate_mib_s": float(rate.group(1)) if rate else None,
            "completion_errors": errors, "send_completion_counts": counts}


def run_case(conn, stream, index, local, remote, label, conn_type, size,
             duration, bind_source):
    extra = ["-m", "1024", "-t", "2", "-o", "2"]
    if bind_source:
        extra.extend(("--bind_source_ip", local))
    command = probe.read_bw_command(GID, conn_type, size, 5, extra)
    before = probe.port_counters()
    oom_before = probe.oom_kills()
    role = "client" if index else "server"
    process = None
    try:
        if index == 0:
            if probe.listening(probe.TCP_PORT):
                raise SetupError("perftest port already in use")
            process = probe.start(role, command, os.environ, label)
            wait_listener(process["proc"])
            deadline = time.monotonic() + duration
            send(conn, {"action": "ready", "case": label})
            client = receive(stream, "client", label)["result"]
            if client["status"] != "PASS":
                deadline = min(deadline, time.monotonic() + 10)
            server = finish(process, deadline, conn_type, size, False,
                            oom_before)
            send(conn, {"action": "server", "case": label, "result": server})
        else:
            receive(stream, "ready", label)
            process = probe.start(role, command + [remote], os.environ, label)
            client = finish(process, time.monotonic() + duration, conn_type,
                            size, True, oom_before)
            send(conn, {"action": "client", "case": label, "result": client})
            server = receive(stream, "server", label)["result"]
    finally:
        if process is not None:
            try:
                if process["proc"].poll() is None:
                    probe.kill(process)
            finally:
                process["path"].unlink(missing_ok=True)
    probe.log("RESULT", label, "server", server, "client", client)
    probe.log("COUNTERS", label, PEERS[index],
              probe.counter_delta(before, probe.port_counters()))
    if "SETUP" in (server["status"], client["status"]):
        return False
    return size != 8 * probe.MIB or server["status"] == client["status"] == "PASS"


def main():
    run_id = os.environ.get("BUILD_TAG")
    if not run_id:
        raise SetupError("Jenkins BUILD_TAG is required")
    index, local, remote = endpoints()
    probe.WORKDIR.mkdir(parents=True, exist_ok=True)
    help_text = subprocess.run(["ib_read_bw", "--help"], text=True, timeout=15,
                               stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT).stdout
    bind_source = "--bind_source_ip" in help_text
    if "--tclass" not in help_text:
        raise SetupError("perftest must support traffic class selection")
    probe.log("PATH", PEERS[index], "peer", PEERS[1 - index], "GID 3", "ovsbr1",
              "PMTU=1024", "TC=106", "bind_source_ip", bind_source)
    with rendezvous(index, local, remote) as conn, conn.makefile("rb") as stream:
        conn.settimeout(750)
        send(conn, {"action": "hello", "run": run_id, "role": PEERS[index],
                    "gid": local})
        peer = receive(stream, "hello")
        if (peer.get("run") != run_id or peer.get("role") != PEERS[1 - index] or
                peer.get("gid") != remote):
            raise SetupError("peer run, role or live GID mismatch")
        for label, conn_type, size, duration in CASES:
            if not run_case(conn, stream, index, local, remote, label,
                            conn_type, size, duration, bind_source):
                raise SetupError("case did not provide a valid path control")


if __name__ == "__main__":
    try:
        main()
    except SetupError as error:
        raise SystemExit("SETUP: %s" % error) from None
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        raise SystemExit("SETUP: %s" % type(error).__name__) from None
