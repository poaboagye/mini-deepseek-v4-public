"""Unit tests for scripts/gpu_health_check.py (metrics reference, "Pre-Training Infrastructure Checks": GPU health).

nvidia-smi, dmesg and the burn workers are mocked: no test touches a GPU, and the burn's torch code is never run.
Run:  ../.venv/bin/python -m unittest tests.test_gpu_health_check -v
"""
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "scripts")]

import gpu_health_check as ghc  # noqa: E402

BUSES = ["18", "2A", "3A", "5D", "9A", "AB", "BA", "DB"]  # the GPUs' PCI buses on an HGX H100 board
OLD_NAME = {"clocks_event_reasons.active": "clocks_throttle_reasons.active"}


def uuid(i: int) -> str:
    return f"GPU-{i:08x}-5b1c-4e2f-9a3d-6c7e8f90a1b2"


def h100(i: int) -> dict:
    """nvidia-smi's values for an idle, healthy H100 SXM, as printed with --format=csv,noheader,nounits."""
    return {"index": str(i), "name": "NVIDIA H100 80GB HBM3", "pci.bus_id": f"00000000:{BUSES[i]}:00.0",
            "serial": f"16549220{i:05d}", "uuid": uuid(i), "temperature.gpu": "31", "power.draw": "71.86",
            "power.limit": "700.00", "clocks.sm": "345", "clocks.max.sm": "1980",
            "clocks_throttle_reasons.active": "0x0000000000000001", "memory.total": "81559", "memory.used": "0",
            "ecc.mode.current": "Enabled", "ecc.errors.uncorrected.volatile.total": "0",
            "ecc.errors.uncorrected.aggregate.total": "0", "ecc.errors.corrected.volatile.total": "0",
            "retired_pages.pending": "[N/A]", "remapped_rows.pending": "No", "remapped_rows.failure": "No",
            "gpu_recovery_action": "None", "inforom.checksum_validation": "valid", "driver_version": "595.112.07"}


def topo_text(n: int, cell=lambda i, j: "NV18") -> str:
    """`nvidia-smi topo -m` of an HGX H100 node as printed into a pipe: tab-separated, the header underlined."""
    head = [f"GPU{j}" for j in range(n)] + ["NIC0", "NIC1", "CPU Affinity", "NUMA Affinity", "GPU NUMA ID"]
    rows = ["\t\x1b[4m" + "\t".join(head) + "\x1b[0m"]
    for i in range(n):
        cells = [" X " if i == j else cell(i, j) for j in range(n)]
        cpus = "0-55,112-167" if i < n // 2 else "56-111,168-223"
        rows.append("\t".join([f"GPU{i}", *cells, "PXB", "SYS", cpus, str(int(i >= n // 2)), "", "N/A"]))
    rows.append("NIC0\t" + "\t".join(["PXB"] * n) + "\t X \tSYS")
    rows.append("NIC1\t" + "\t".join(["SYS"] * n) + "\tSYS\t X ")
    rows += ["", "Legend:", "", "  X    = Self", "  NV#  = Connection traversing a bonded set of # NVLinks", "",
             "NIC Legend:", "", "  NIC0: mlx5_0", "  NIC1: mlx5_1", ""]
    return "\n".join(rows)


def nvlink_text(n: int, links: int = 18, down=()) -> str:
    """`nvidia-smi nvlink -s` of an H100 SXM node; the (GPU, link) pairs in `down` print as <inactive>."""
    out = []
    for i in range(n):
        out.append(f"GPU {i}: NVIDIA H100 80GB HBM3 (UUID: {uuid(i)})")
        out += [f"\t Link {k}: {'<inactive>' if (i, k) in down else '26.562 GB/s'}" for k in range(links)]
    return "\n".join(out) + "\n"


class FakeNode:
    """nvidia-smi and dmesg of an 8 x H100 SXM node seen from a container; healthy unless a test changes it."""

    def __init__(self, n: int = 8):
        self.gpus = [h100(i) for i in range(n)]
        self.topo = (0, topo_text(n), "")
        self.nvlink = (0, nvlink_text(n), "")
        self.dmesg = (1, "", "dmesg: read kernel buffer failed: Operation not permitted\n")
        self.event_log = (4, "", "Insufficient Permissions\n")
        self.unknown_fields = set()
        self.calls = []

    def run(self, cmd, **kwargs):
        self.calls.append(cmd)
        if cmd == ["dmesg"]:
            code, out, err = self.dmesg
        elif cmd[1:] == ["topo", "-m"]:
            code, out, err = self.topo
        elif cmd[1:] == ["nvlink", "-s"]:
            code, out, err = self.nvlink
        elif cmd[1:] == ["event-log"]:
            code, out, err = self.event_log
        elif cmd[1].startswith("--query-gpu="):
            fields = cmd[1].split("=", 1)[1].split(",")
            unknown = [f for f in fields if f in self.unknown_fields]
            if unknown:
                code, out, err = 2, f'Field "{unknown[0]}" is not a valid field to query.\n\n', ""
            else:
                code, err = 0, ""
                out = "".join(", ".join(g[OLD_NAME.get(f, f)] for f in fields) + "\n" for g in self.gpus)
        else:
            raise AssertionError(f"unexpected command {cmd}")
        return subprocess.CompletedProcess(cmd, code, out, err)


def burn_result(tflops: float = 712.0, **changes) -> dict:
    """A worker's result on a healthy H100, as burn() returns it; times in seconds from the start of the burn."""
    return {"device": "NVIDIA H100 80GB HBM3", "torch": "2.14.0a0", "cuda": "13.4", "size": 8192,
            "iterations": 13000, "elapsed_s": 20.0, "tflops": tflops, "finite": True, "identical": True, "drift": 0.0,
            "check_error": 0.0019, "t_start": 4.0, "t_end": 24.0, **changes}


def burn_samples(n: int = 8, temperature=68, power=698.5, clock=1755, events=0x4) -> list[dict]:
    """nvidia-smi samples once a second: idle before t = 4 s and after t = 24 s, under the burn's load between."""
    out = []
    for t in range(1, 28):
        load = 4 <= t <= 24
        out.append({"t": float(t), "gpus": {i: {"temperature.gpu": temperature if load else 40,
                                                "power.draw": power if load else 120.0,
                                                "clocks.sm": clock if load else 1980,
                                                "clocks_throttle_reasons.active": events if load else 0x1}
                                            for i in range(n)}})
    return out


def run_main(node: FakeNode, *argv, results=None, samples=None):
    """main() on the fake node with the burn mocked: (exit status, the JSON report, stdout, the burn mock)."""
    n = len(node.gpus)
    results = {i: burn_result() for i in range(n)} if results is None else results
    fake_burn = mock.Mock(return_value=(results, burn_samples(n) if samples is None else samples))
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "runs" / "gpu_health.json"  # its folder does not exist yet: main makes it
        stdout = io.StringIO()
        with mock.patch.object(ghc.subprocess, "run", node.run), mock.patch.object(ghc, "burn_all", fake_burn), \
                contextlib.redirect_stdout(stdout):
            code = ghc.main(["--out", str(out), *argv])
        report = json.loads(out.read_text())
    return code, report, stdout.getvalue(), fake_burn


def found(report: dict, check: str) -> list[tuple[str, str]]:
    return [(c["status"], c["detail"]) for c in report["checks"] if c["check"] == check]


def statuses(report: dict, check: str) -> set[str]:
    return {s for s, _ in found(report, check)}


class TestParsing(unittest.TestCase):
    def test_csv_values_and_missing_fields(self):
        line = ", ".join(h100(0)[f] for f in ghc.FIELDS)
        (row,), unparsed = ghc.parse_csv(line, ghc.FIELDS)
        self.assertEqual(unparsed, [])
        self.assertEqual((row["index"], row["temperature.gpu"], row["power.draw"]), (0, 31, 71.86))
        self.assertEqual(row["clocks_throttle_reasons.active"], 0x1)  # the bitmask, from hex
        self.assertIsNone(row["retired_pages.pending"])  # "[N/A]": no page retirement on an H100 (row remapping)
        self.assertIs(row["remapped_rows.pending"], False)
        self.assertEqual(row["raw"]["retired_pages.pending"], "[N/A]")
        # A GeForce card without ECC, as driver 580 prints it, and other unreadable states.
        fields = ("index", "power.limit", "ecc.mode.current", "ecc.errors.uncorrected.volatile.total",
                  "clocks.max.sm", "remapped_rows.failure", "clocks_throttle_reasons.active")
        (row,), _ = ghc.parse_csv("0, [N/A], [N/A], [N/A], [Not Supported], N/A, [Unknown Error]\n", fields)
        self.assertTrue(all(row[f] is None for f in fields[1:]))
        self.assertIs(ghc.parse_value("remapped_rows.failure", "Yes"), True)
        self.assertEqual(ghc.parse_value("clocks_event_reasons.active", "0x0000000000000044"), 0x44)

    def test_lines_that_are_not_gpu_rows_are_reported(self):
        text = "0, NVIDIA H100 80GB HBM3\nUnable to determine the device handle for GPU0000:2A:00.0: Unknown Error\n"
        rows, unparsed = ghc.parse_csv(text, ("index", "name"))
        self.assertEqual([r["index"] for r in rows], [0])
        self.assertEqual(len(unparsed), 1)
        node = FakeNode(2)
        node.gpus[1] = {f: "Unknown Error" if f == "index" else v for f, v in node.gpus[1].items()}
        with mock.patch.object(ghc.subprocess, "run", node.run):
            q = ghc.query_gpus()
        self.assertEqual(len(q["rows"]), 1)
        self.assertIn("not GPU rows", q["error"])

    def test_unknown_fields_are_renamed_or_left_out(self):
        node = FakeNode(2)
        node.unknown_fields = {"clocks_throttle_reasons.active"}  # a driver that dropped the old name
        with mock.patch.object(ghc.subprocess, "run", node.run):
            q = ghc.query_gpus()
        self.assertIsNone(q["error"])
        self.assertEqual(q["rows"][0]["clocks_throttle_reasons.active"], 0x1)  # stored under the name asked for
        self.assertIn("clocks_event_reasons.active", node.calls[-1][1])
        self.assertIn("asked as clocks_event_reasons.active", q["notes"][0])
        node.unknown_fields |= {"clocks_event_reasons.active", "gpu_recovery_action"}  # an older driver
        with mock.patch.object(ghc.subprocess, "run", node.run):
            q = ghc.query_gpus()
        self.assertIsNone(q["error"])
        self.assertIsNone(q["rows"][1]["gpu_recovery_action"])
        self.assertIsNone(q["rows"][1]["clocks_throttle_reasons.active"])
        self.assertEqual(sum("left out" in n for n in q["notes"]), 2)
        self.assertEqual(q["rows"][1]["name"], "NVIDIA H100 80GB HBM3")

    def test_query_failures(self):
        def broken(cmd, **kwargs):
            return subprocess.CompletedProcess(cmd, 9, "NVIDIA-SMI has failed because it couldn't communicate with "
                                                       "the NVIDIA driver.\n", "")
        with mock.patch.object(ghc.subprocess, "run", broken):
            q = ghc.query_gpus()
        self.assertEqual(q["rows"], [])
        self.assertIn("exit 9", q["error"])
        with mock.patch.object(ghc.subprocess, "run", side_effect=FileNotFoundError):
            self.assertEqual(ghc._run(["nvidia-smi"])[0], 127)
        with mock.patch.object(ghc.subprocess, "run", side_effect=subprocess.TimeoutExpired(["dmesg"], 60)):
            self.assertEqual(ghc._run(["dmesg"])[0], 124)

    def test_topology(self):
        m = ghc.parse_topology(topo_text(8))
        self.assertEqual(sorted(m), list(range(8)))
        self.assertEqual(m[0][0], "X")
        self.assertTrue(all(m[i][j] == "NV18" for i in range(8) for j in range(8) if i != j))
        self.assertNotIn(8, m[0])  # the NIC columns are not GPUs
        # One GPU without NVLink, exactly as driver 580 prints it (the header's underline escape codes included).
        one = ("\t\x1b[4mGPU0\tCPU Affinity\tNUMA Affinity\tGPU NUMA ID\x1b[0m\nGPU0\t X \t0-15\t0\t\tN/A\n\n"
               "Legend:\n\n  X    = Self\n  NV#  = Connection traversing a bonded set of # NVLinks\n")
        self.assertEqual(ghc.parse_topology(one), {0: {0: "X"}})

    def test_nvlink_status(self):
        text = ("GPU 0: NVIDIA H100 80GB HBM3 (UUID: GPU-x)\n\t Link 0: 26.562 GB/s\n\t Link 1: <inactive>\n"
                "\t Link 2: Inactive\n\t Link 3:\n\t Link 4: Sleep\n\t Link 5: 26562 MB/s\n"
                "GPU 1: NVIDIA H100 80GB HBM3 (UUID: GPU-y)\n\t Link 0: 26.562 GB/s\n")
        s = ghc.parse_nvlink_status(text)
        self.assertEqual((s[0]["links"], s[0]["active"], s[0]["sleep"], s[0]["inactive"]), (6, 2, 1, [1, 2, 3]))
        self.assertEqual(s[0]["speeds_gbs"], [26.562])
        self.assertEqual(s[1]["active"], 1)
        self.assertEqual(ghc.parse_nvlink_status(""), {})  # a GPU without NVLink prints nothing

    def test_xids_from_the_kernel_log(self):
        self.assertEqual(ghc.bus_key("00000000:9A:00.0"), "0000:9a:00")
        self.assertEqual(ghc.bus_key("0000:9a:00"), "0000:9a:00")
        self.assertIsNone(ghc.bus_key(""))
        log = ("[ 8731.20] NVRM: Xid (PCI:0000:18:00): 79, pid='<unknown>', name=<unknown>, GPU has fallen off "
               "the bus.\n[ 9120.00] NVRM: Xid (0000:9a:00): 63, Row Remapper: New row marked for remapping, reset "
               "gpu to activate.\n[ 9300.55] NVRM: Xid (PCI:0000:0f:00): 13, pid=4242, Graphics Exception\n"
               "[ 9301.00] usb 1-1: new high-speed USB device\n")
        events = ghc.parse_xids(log, {"0000:18:00": 0, "0000:9a:00": 4})
        self.assertEqual([(e["xid"], e["gpu"]) for e in events], [(79, 0), (63, 4), (13, None)])

    def test_worker_output(self):
        text = "UserWarning: something\n" + json.dumps(burn_result()) + "\n"
        self.assertEqual(ghc.parse_worker_output(text)["tflops"], 712.0)
        self.assertIsNone(ghc.parse_worker_output("Segmentation fault\n"))

    def test_clock_event_names(self):
        self.assertEqual(ghc.event_names(0x44), ["sw_power_cap", "hw_thermal_slowdown"])
        self.assertEqual(ghc.event_names(None), [])


class TestChecks(unittest.TestCase):
    def test_a_healthy_node_passes(self):
        code, report, stdout, burn = run_main(FakeNode())
        self.assertEqual(code, 0)
        self.assertEqual(report["verdict"], "PASS")
        bad = [c for c in report["checks"] if c["status"] not in ("PASS", "SKIP")]
        self.assertEqual(bad, [])
        self.assertEqual(statuses(report, "xid"), {"SKIP"})  # a container may not read the kernel log
        self.assertIn("Operation not permitted", found(report, "xid")[0][1])
        self.assertEqual(len(burn.call_args[0][0]), 8)
        self.assertIn("NV18 or more on all 28 pairs", found(report, "nvlink")[0][1])
        self.assertIn("sw_power_cap", found(report, "clocks")[0][1])
        t = report["telemetry"]["3"]  # JSON keys are strings
        self.assertEqual((t["before"]["temperature.gpu"], t["during"]["temperature_peak"]), (31, 68))
        self.assertEqual((t["during"]["sm_clock_median"], t["during"]["clock_event_names"]), (1755, ["sw_power_cap"]))
        self.assertEqual(t["during"]["samples"], 21)  # only the samples inside the worker's timed loop
        self.assertEqual(report["stands_in_for"], "dcgmi diag -r 1 --fail-early")
        self.assertIn("verdict: PASS", stdout)
        self.assertIn("31/68/31", stdout)  # temperature before / peak during / after
        self.assertEqual(sum(line.startswith("  7  NVIDIA H100") for line in stdout.splitlines()), 1)

    def test_skip_burn_needs_no_torch(self):
        self.assertNotIn("torch", vars(ghc))  # imported only inside burn()
        with mock.patch.dict(sys.modules, {"torch": None}):  # any `import torch` would now fail
            code, report, _, burn = run_main(FakeNode(), "--skip-burn")
        self.assertEqual(code, 0)
        burn.assert_not_called()
        self.assertEqual(statuses(report, "burn"), {"SKIP"})
        self.assertEqual(statuses(report, "clocks"), {"SKIP"})
        self.assertIsNone(report["gpus_after"])
        self.assertEqual(statuses(report, "temperature"), {"PASS"})

    def test_count_and_name(self):
        code, report, _, _ = run_main(FakeNode(7))
        self.assertEqual(code, 1)
        self.assertEqual(found(report, "count"), [("FAIL", "nvidia-smi sees 7 GPUs, expected 8")])
        node = FakeNode()
        node.gpus[2]["name"] = "NVIDIA A100-SXM4-80GB"
        code, report, _, _ = run_main(node)
        self.assertEqual(code, 1)
        self.assertIn("GPU 2", found(report, "name")[0][1])
        self.assertEqual(run_main(FakeNode(7), "--expect", "7")[0], 0)

    def test_a_gpu_lost_during_the_burn(self):
        node = FakeNode()
        results = {i: burn_result() for i in range(8)}
        results[5] = {"error": "RuntimeError: CUDA error: unspecified launch failure"}
        fake_burn = mock.Mock(side_effect=lambda gpus, args: (node.gpus.pop(5), (results, burn_samples()))[1])
        with tempfile.TemporaryDirectory() as d, mock.patch.object(ghc.subprocess, "run", node.run), \
                mock.patch.object(ghc, "burn_all", fake_burn), contextlib.redirect_stdout(io.StringIO()):
            out = Path(d) / "h.json"
            self.assertEqual(ghc.main(["--out", str(out)]), 1)
            report = json.loads(out.read_text())
        self.assertIn(("FAIL", "after the burn nvidia-smi sees 7 GPUs, before it 8"), found(report, "count"))
        self.assertTrue(any("GPU 5: the burn failed" in d for _, d in found(report, "burn")))

    def test_nvlink(self):
        node = FakeNode()
        node.topo = (0, topo_text(8, lambda i, j: "SYS" if {i, j} == {2, 6} else "NV18"), "")
        node.nvlink = (0, nvlink_text(8, down={(3, 7), (3, 11)}), "")
        code, report, _, _ = run_main(node, "--skip-burn")
        self.assertEqual(code, 1)
        details = [d for s, d in found(report, "nvlink") if s == "FAIL"]
        self.assertIn("1 of 28 GPU pairs below NV18: GPU2-GPU6 SYS", details[0])
        self.assertIn("GPU 3 has 16 of 18 links up", details[1])
        node = FakeNode()
        node.topo = (0, topo_text(8, lambda i, j: "NV17" if {i, j} == {0, 1} else "NV18"), "")  # one link down
        self.assertEqual(statuses(run_main(node, "--skip-burn")[1], "nvlink"), {"FAIL"})
        node = FakeNode()
        node.topo = (1, "", "Failed to run topology command\n")
        code, report, _, _ = run_main(node, "--skip-burn")
        self.assertEqual((code, statuses(report, "nvlink")), (0, {"WARN"}))  # nvlink -s still shows 18 links up
        node.nvlink = (3, "", "NVLink is not supported\n")
        self.assertEqual(statuses(run_main(node, "--skip-burn")[1], "nvlink"), {"WARN", "FAIL"})
        node = FakeNode()
        node.nvlink = (0, "", "")  # PCIe GPUs: no NVLink at all
        self.assertEqual(statuses(run_main(node, "--skip-burn")[1], "nvlink"), {"FAIL"})
        code, report, _, _ = run_main(FakeNode(1), "--expect", "1")  # the 1-GPU rehearsal
        self.assertEqual((code, statuses(report, "nvlink")), (0, {"SKIP"}))

    def test_ecc_and_memory_faults(self):
        for field, value in (("ecc.errors.uncorrected.aggregate.total", "2"),
                             ("ecc.errors.uncorrected.volatile.total", "1"),
                             ("remapped_rows.pending", "Yes"), ("remapped_rows.failure", "Yes"),
                             ("retired_pages.pending", "Yes")):
            node = FakeNode()
            node.gpus[6][field] = value
            code, report, _, _ = run_main(node, "--skip-burn")
            failed = [c for c in report["checks"] if c["status"] == "FAIL"]
            self.assertEqual((code, len(failed)), (1, 1), field)
            self.assertIn("GPU 6", failed[0]["detail"], field)
        node = FakeNode()
        node.gpus[1]["ecc.errors.corrected.volatile.total"] = "12"
        code, report, _, _ = run_main(node, "--skip-burn")
        self.assertEqual((code, statuses(report, "ecc")), (0, {"WARN"}))  # corrected errors: reported, not fatal
        # ECC off is a host setting (the rehearsal's H100): a warning, unless --require-ecc
        node = FakeNode()
        node.gpus[6]["ecc.mode.current"] = "Disabled"
        code, report, _, _ = run_main(node, "--skip-burn")
        self.assertEqual((code, statuses(report, "ecc")), (0, {"WARN"}))
        self.assertIn("GPU 6: ECC mode Disabled", found(report, "ecc")[0][1])
        code, report, _, _ = run_main(node, "--skip-burn", "--require-ecc")
        self.assertEqual((code, statuses(report, "ecc")), (1, {"FAIL"}))

    def test_counters_after_the_burn_are_judged(self):
        node = FakeNode()

        def burn_then_error(gpus, args):
            node.gpus[4]["ecc.errors.uncorrected.volatile.total"] = "1"  # an error during the burn
            return {i: burn_result() for i in range(8)}, burn_samples()
        with tempfile.TemporaryDirectory() as d, mock.patch.object(ghc.subprocess, "run", node.run), \
                mock.patch.object(ghc, "burn_all", burn_then_error), contextlib.redirect_stdout(io.StringIO()):
            out = Path(d) / "h.json"
            self.assertEqual(ghc.main(["--out", str(out)]), 1)
            report = json.loads(out.read_text())
        self.assertIn("GPU 4: 1 uncorrected ECC errors since the driver loaded", found(report, "ecc")[0][1])

    def test_recovery_action_and_inforom(self):
        node = FakeNode()
        node.gpus[0]["gpu_recovery_action"] = "Reset"
        node.gpus[7]["inforom.checksum_validation"] = "invalid"
        code, report, _, _ = run_main(node, "--skip-burn")
        self.assertEqual(code, 1)
        self.assertEqual([d[:5] for _, d in found(report, "recovery")], ["GPU 0", "GPU 7"])
        node = FakeNode()
        node.unknown_fields = {"gpu_recovery_action", "inforom.checksum_validation"}  # an older driver
        code, report, _, _ = run_main(node, "--skip-burn")
        self.assertEqual((code, statuses(report, "recovery")), (0, {"SKIP"}))

    def test_temperature_and_power(self):
        samples = burn_samples()
        samples[10]["gpus"][3]["temperature.gpu"] = 85
        samples[12]["gpus"][5]["power.draw"] = 712.3
        code, report, _, _ = run_main(FakeNode(), samples=samples)
        self.assertEqual(code, 1)
        self.assertEqual(found(report, "temperature"), [("FAIL", "GPU 3: 85 C > 83 C")])
        self.assertEqual(found(report, "power"), [("FAIL", "GPU 5: 712.3 W > 700 W + 5 W (the reading's accuracy)")])
        capped = burn_samples()
        capped[12]["gpus"][5]["power.draw"] = 701.27  # at the 700 W cap, as the rehearsal's H100 read under the burn
        self.assertEqual(statuses(run_main(FakeNode(), samples=capped)[1], "power"), {"PASS"})
        node = FakeNode()
        node.gpus[2]["temperature.gpu"] = "84"  # hot while idle: the cooling, before any load
        self.assertEqual(statuses(run_main(node, "--skip-burn")[1], "temperature"), {"FAIL"})
        self.assertEqual(statuses(run_main(node, "--skip-burn", "--max-temp", "85")[1], "temperature"), {"PASS"})

    def test_thermal_slowdown_and_busy_memory_warn(self):
        samples = burn_samples()
        for s in samples[5:9]:
            s["gpus"][5]["clocks_throttle_reasons.active"] = 0x44  # sw_power_cap + hw_thermal_slowdown
        node = FakeNode()
        node.gpus[1]["memory.used"] = "30211"
        code, report, _, _ = run_main(node, samples=samples)
        self.assertEqual(code, 0)
        self.assertEqual(found(report, "clocks"), [("WARN", "GPU 5: hw_thermal_slowdown during the burn")])
        self.assertEqual(statuses(report, "idle"), {"WARN"})

    def test_burn_results(self):
        cases = [  # (GPU 3's result, the burn check's statuses, exit status)
            (burn_result(600.0), {"FAIL"}, 1),  # 15.7% below the median of 712
            (burn_result(650.0), {"PASS"}, 0),  # 8.7% below: inside the 10% limit
            (burn_result(finite=False, drift=float("nan")), {"FAIL"}, 1),
            (burn_result(drift=0.5, identical=False), {"FAIL"}, 1),
            (burn_result(drift=None), {"FAIL"}, 1),  # a result without its repeat check is not a pass
            (burn_result(drift=1e-3, identical=False), {"WARN"}, 0),
            (burn_result(check_error=0.2), {"FAIL"}, 1),
            (burn_result(check_error=None), {"FAIL"}, 1),
            ({"error": "no result in time: the worker was killed (a hung GPU?)"}, {"FAIL"}, 1),
        ]
        for result, expected, exit_status in cases:
            results = {i: burn_result() for i in range(8)}
            results[3] = result
            code, report, _, _ = run_main(FakeNode(), results=results)
            self.assertEqual((statuses(report, "burn"), code), (expected, exit_status), result)
            if expected != {"PASS"}:
                self.assertTrue(all(d.startswith("GPU 3") for _, d in found(report, "burn")), result)
        slow = run_main(FakeNode(), results={**{i: burn_result() for i in range(8)}, 3: burn_result(600.0)})[1]
        self.assertIn("15.7% below the median 712.0", found(slow, "burn")[0][1])
        code, report, _, _ = run_main(FakeNode(), "--min-tflops", "800")  # every GPU below an absolute floor
        self.assertEqual((code, len(found(report, "burn"))), (1, 8))
        code, report, stdout, burn = run_main(FakeNode(), "--sequential", "--slow-pct", "20",
                                              results={**{i: burn_result() for i in range(8)}, 3: burn_result(600.0)})
        self.assertEqual((code, burn.call_args[0][1].sequential), (0, True))
        self.assertIn("median 712.0 TFLOP/s = 72% of the H100 SXM's dense BF16 peak", stdout)

    def test_xid_events(self):
        node = FakeNode()
        node.dmesg = (0, "[ 8731.20] NVRM: Xid (PCI:0000:18:00): 79, pid='<unknown>', GPU has fallen off the bus.\n"
                         "[ 9300.55] NVRM: Xid (PCI:0000:0f:00): 13, pid=4242, Graphics Exception\n", "")
        code, report, _, _ = run_main(node, "--skip-burn")
        self.assertEqual((code, statuses(report, "xid")), (0, {"WARN"}))  # the log may predate the run
        self.assertTrue(found(report, "xid")[0][1].startswith("GPU 0: Xid 79 in dmesg"))
        node.dmesg = (0, "[ 9300.55] NVRM: Xid (PCI:0000:0f:00): 13, pid=4242, Graphics Exception\n", "")
        self.assertIn("(1 on other GPUs)", found(run_main(node, "--skip-burn")[1], "xid")[0][1])
        node.dmesg = (1, "", "dmesg: read kernel buffer failed: Operation not permitted\n")
        node.event_log = (0, "Event group 2: GPU-00000000 Legacy Xid 48, double bit ECC error\n", "")
        report = run_main(node, "--skip-burn")[1]
        self.assertEqual(report["xid"]["source"], "nvidia-smi event-log")
        self.assertEqual([e["xid"] for e in report["xid"]["events"]], [48])
        self.assertEqual(statuses(report, "xid"), {"WARN"})

    def test_no_nvidia_smi(self):
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(ghc.subprocess, "run", side_effect=FileNotFoundError), \
                contextlib.redirect_stdout(io.StringIO()):
            out = Path(d) / "h.json"
            self.assertEqual(ghc.main(["--out", str(out)]), 1)
            report = json.loads(out.read_text())
        self.assertIn("command not found", found(report, "count")[0][1])
        self.assertIsNone(report["burn"])  # nothing to burn


class FakePopen:
    """A burn worker: writes a result line, hangs, or dies without a result, by the UUID it was given."""
    log: list = []
    kind: dict = {}

    def __init__(self, cmd, env=None, stdout=None, stderr=None):
        self.cmd, self.uuid, self.returncode = cmd, env["CUDA_VISIBLE_DEVICES"], None
        self.what = FakePopen.kind.get(self.uuid, "ok")
        FakePopen.log.append(("start", self.uuid))
        if self.what == "ok":
            stdout.write("a warning from torch\n" + json.dumps(burn_result(t_start=time.time(),
                                                                           t_end=time.time() + 0.05)) + "\n")
        elif self.what == "crash":
            stderr.write("Traceback (most recent call last):\nRuntimeError: CUDA error: an illegal memory access\n")
        stdout.flush()
        stderr.flush()

    def wait(self, timeout=None):
        FakePopen.log.append(("wait", self.uuid))
        if self.what == "hang" and self.returncode is None:
            raise subprocess.TimeoutExpired(self.cmd, timeout)
        time.sleep(0.02)
        if self.returncode is None:
            self.returncode = -11 if self.what == "crash" else 0
        return self.returncode

    def kill(self):
        self.returncode = -9


class TestBurnWorkers(unittest.TestCase):
    def burn_all(self, *argv, kind=None):
        FakePopen.log, FakePopen.kind = [], kind or {}
        node = FakeNode()
        with mock.patch.object(ghc.subprocess, "Popen", FakePopen), \
                mock.patch.object(ghc.subprocess, "run", node.run), mock.patch.object(ghc, "SAMPLE_PERIOD", 0.005):
            rows = ghc.query_gpus()["rows"]
            return ghc.burn_all(rows, ghc.parse_args(["--seconds", "1", *argv]))

    def test_one_worker_per_gpu_all_at_once_or_in_turn(self):
        results, samples = self.burn_all()
        self.assertEqual(sorted(results), list(range(8)))
        self.assertTrue(all(r["tflops"] == 712.0 for r in results.values()))
        self.assertTrue(all(0 <= r["t_start"] < 5 for r in results.values()))  # seconds from the burn's start
        self.assertEqual([e for e, _ in FakePopen.log], ["start"] * 8 + ["wait"] * 8)
        self.assertEqual([u for e, u in FakePopen.log if e == "start"], [uuid(i) for i in range(8)])
        self.assertGreater(len(samples), 0)
        self.assertEqual(samples[0]["gpus"][7]["temperature.gpu"], 31)
        self.burn_all("--sequential")
        self.assertEqual([e for e, _ in FakePopen.log], ["start", "wait"] * 8)

    def test_hung_and_crashed_workers_are_failures(self):
        results, _ = self.burn_all("--timeout", "0.5", kind={uuid(2): "hang", uuid(5): "crash"})
        self.assertIn("killed", results[2]["error"])
        self.assertIn("exited -11 with no result", results[5]["error"])
        self.assertIn("RuntimeError: CUDA error: an illegal memory access", results[5]["stderr"])
        self.assertEqual(results[0]["tflops"], 712.0)

    def test_worker_mode_prints_one_json_line(self):
        out = io.StringIO()
        with mock.patch.object(ghc, "burn", return_value=burn_result()) as b, contextlib.redirect_stdout(out):
            self.assertEqual(ghc.main(["--worker", "--seconds", "2", "--size", "64"]), 0)
        b.assert_called_once_with(2.0, 64)
        self.assertEqual(ghc.parse_worker_output(out.getvalue())["iterations"], 13000)
        out = io.StringIO()
        with mock.patch.object(ghc, "burn", side_effect=RuntimeError("CUDA error: uncorrectable ECC error")), \
                contextlib.redirect_stdout(out):
            ghc.main(["--worker"])
        self.assertEqual(ghc.parse_worker_output(out.getvalue()), {"error": "RuntimeError: CUDA error: "
                                                                            "uncorrectable ECC error"})


if __name__ == "__main__":
    unittest.main()
