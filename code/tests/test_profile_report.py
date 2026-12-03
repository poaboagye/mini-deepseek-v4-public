"""Unit tests for scripts/profile_report.py (metrics reference: "Throughput and Efficiency Metrics", "Profiling: What
to Capture from Profiler", "NVLink-Off Comparison").

The traces are synthetic chrome traces in Kineto's layout: GPU events on pid = device, tid = stream, times in
microseconds. They have a compute stream (GEMM and RMSNorm kernels, a memcpy) and a communication stream: an
AllToAll whose collective metadata is in its args, an AllGather known only by its kernel name, and a single-rank
NCCL kernel tied to a record_param_comms op by its External id. ProfilerStep ranges are on the CPU.

Run:  ../.venv/bin/python -m unittest tests.test_profile_report -v
"""
import contextlib
import gzip
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "scripts")]

import profile_report as pr  # noqa: E402

SENDRECV = "ncclDevKernel_SendRecv(ncclDevKernelArgsStorage<4096ul>)"
ALLGATHER = "ncclDevKernel_AllGather_RING_LL(ncclDevKernelArgsStorage<4096ul>)"
ONERANK = ("__nv_static_32__f824cfd9_10_onerank_cu_fdf47990__ZN43_GLOBAL__N__f824cfd9_10_onerank_cu_fdf4799013"
           "oneRankReduceI13FuncPreMulSumIfEEEvPvS3_mmb")
GEMM1 = "nvjet_sm90_tst_256x128_64x4_1x2_h_bz_coopA_NNT"
GEMM2 = "sm90_xmma_gemm_bf16bf16_bf16f32_f32_tn_n_tilesize128x128x64_warpgroupsize1x1x1_execute_segment_k_off_kernel"
GEMM3 = ("void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_tn_align8>"
         "(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_tn_align8::Params)")
NORM = ("void transformer_engine::normalization::rmsnorm_fwd_general_kernel<float>"
        "(transformer_engine::normalization::LaunchParams<transformer_engine::normalization::FwdParams>)")
MEMCPY = "Memcpy DtoH (Device -> Pinned)"
COMPUTE, COMM = 7, 20
CFG = pr.Assumptions(moe_layers=2, micro_batches=1, full_recompute=False)  # 2 passes: 2 x 1 x 2 x 3 = 12 calls


def gpu(name, ts, dur, stream, cat="kernel", device=0, **args):
    return {"ph": "X", "cat": cat, "name": name, "pid": device, "tid": stream, "ts": ts, "dur": dur,
            "args": {"device": device, "stream": stream, **args}}


def cpu(name, ts, dur, cat="user_annotation", **args):
    return {"ph": "X", "cat": cat, "name": name, "pid": 4242, "tid": 4242, "ts": ts, "dur": dur, "args": args}


def make_trace(steps=True, comm=True):
    """Two steps of 1000 us (layout in TestTrace's docstring)."""
    a2a = {"Collective name": "all_to_allv", "Process Group Description": "EXPERT_MODEL_PARALLEL_GROUP",
           "dtype": "BFloat16", "In msg nelems": 1_000_000, "Out msg nelems": 1_000_000, "Group size": 8}
    ev = [{"ph": "M", "name": "process_name", "pid": 0, "tid": 0, "args": {"name": "python"}},
          gpu(GEMM1, 0, 300, COMPUTE), gpu(NORM, 300, 100, COMPUTE), gpu(GEMM2, 500, 300, COMPUTE),
          gpu(GEMM3, 1000, 400, COMPUTE), gpu(MEMCPY, 1400, 50, COMPUTE, cat="gpu_memcpy"),
          # Kineto's GPU-side copy of a step range: neither an activity nor a step
          {"ph": "X", "cat": "gpu_user_annotation", "name": "ProfilerStep#1", "pid": 0, "tid": COMPUTE, "ts": 0,
           "dur": 1000, "args": {}}]
    if comm:
        ev += [gpu(SENDRECV, 250, 200, COMM, **a2a), gpu(ALLGATHER, 850, 100, COMM),
               gpu(ONERANK, 1450, 10, COMM, **{"External id": 77}),
               cpu("record_param_comms", 1440, 5, cat="cpu_op", **{
                   "External id": 77, "Collective name": "allreduce", "dtype": "Float", "In msg nelems": 2,
                   "Out msg nelems": 2, "Process Group Description": "DATA_PARALLEL_GROUP"})]
    if steps:
        ev += [cpu("ProfilerStep#1", 0, 1000), cpu("ProfilerStep#2", 1000, 1000)]
    return {"traceEvents": ev, "distributedInfo": {"rank": 0, "world_size": 8},
            "deviceProperties": [{"id": 0, "name": "Test GPU"}]}


NEW_CSV = """Processing [nsys.sqlite] with [cuda_gpu_kern_sum.py]...
"Time (%)","Total Time (ns)","Instances","Avg (ns)","Med (ns)","Min (ns)","Max (ns)","StdDev (ns)","Name"
50.0,"6,000,000",100,60000.0,60000.0,50000,70000,1000.0,"nvjet_sm90_tst_256x128_64x4_1x2_h_bz_coopA_NNT"
25.0,3000000,40,75000.0,75000.0,70000,80000,1000.0,"ncclDevKernel_SendRecv(ncclDevKernelArgsStorage<4096ul>)"
10.0,1200000,20,60000.0,60000.0,50000,70000,1000.0,"ncclDevKernel_AllGather_RING_LL(ncclDevKernelArgsStorage<4096ul>)"
10.0,1200000,200,6000.0,6000.0,5000,7000,100.0,"void transformer_engine::normalization::rmsnorm_fwd<float>(int, float)"
5.0,600000,10,60000.0,60000.0,50000,70000,100.0,"my_unknown_kernel"
"""
OLD_CSV = """"Time(%)","Total Time (ns)","Instances","Average","Minimum","Maximum","Name"
60.0,600000,10,60000.0,50000,70000,"ampere_bf16_s16816gemm_bf16_128x128_ldg8_f2f_stages_32x5_tn"
40.0,400000,5,80000.0,70000,90000,"ncclKernel_AllGather_RING_LL_Sum_int8_t(ncclDevComm*, unsigned long, ncclWork*)"
"""


def run_main(argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        code = pr.main(argv)
    return code, out.getvalue()


class TestIntervals(unittest.TestCase):
    def test_merge_drops_empty_and_joins_touching(self):
        self.assertEqual(pr.merge([(5, 7), (1, 3), (2, 4), (4, 4.5), (8, 8)]), [(1, 4.5), (5, 7)])
        self.assertEqual(pr.length(pr.merge([(0, 2), (1, 3)])), 3)

    def test_intersect_subtract_gaps(self):
        a, b = [(0, 10), (20, 30)], [(5, 25)]
        self.assertEqual(pr.intersect(a, b), [(5, 10), (20, 25)])
        self.assertEqual(pr.subtract(a, b), [(0, 5), (25, 30)])
        self.assertEqual(pr.subtract([(0, 10)], [(2, 3), (4, 6), (8, 12)]), [(0, 2), (3, 4), (6, 8)])
        self.assertEqual(pr.subtract([(0, 2), (3, 5)], [(1, 4)]), [(0, 1), (4, 5)])  # one b over two a's
        self.assertEqual(pr.gaps([(1, 2), (3, 4)], 0, 5), [(0, 1), (2, 3), (4, 5)])
        self.assertEqual(pr.gaps([], 0, 5), [(0, 5)])
        for x, y in ((a, b), (b, a), ([(0, 1)], [(2, 3)])):  # exposed + overlapped = all
            self.assertEqual(pr.length(pr.subtract(x, y)) + pr.length(pr.intersect(x, y)), pr.length(x))

    def test_window_clips_at_step_boundaries(self):
        acts = [pr.Activity(-50, 50, "a", "gemm"), pr.Activity(500, 500, "z", "gemm"),
                pr.Activity(950, 1100, "b", "gemm"), pr.Activity(1000, 1200, "c", "gemm")]
        self.assertEqual([(s, e, a.name) for s, e, a in pr.window(acts, 0, 1000)],
                         [(0, 50, "a"), (500, 500, "z"), (950, 1000, "b")])


class TestClassify(unittest.TestCase):
    def test_kernel_names(self):
        cases = {
            "ncclDevKernel_AllToAll_RING_LL(ncclDevKernelArgsStorage<4096ul>)": "comm:AllToAll",
            "ncclKernel_AllGather_RING_LL_Sum_bf16(ncclDevComm*, unsigned long, ncclWork*)": "comm:AllGather",
            "ncclDevKernel_ReduceScatter_Sum_f32_RING_LL(ncclDevKernelArgsStorage<4096ul>)": "comm:ReduceScatter",
            "ncclDevKernel_AllReduce_Sum_bf16_RING_LL(ncclDevKernelArgsStorage<4096ul>)": "comm:AllReduce",
            SENDRECV: "comm:AllToAll",  # --sendrecv-as AllToAll, the default
            "ncclDevKernel_Broadcast_RING_LL(ncclDevKernelArgsStorage<4096ul>)": "comm:other",
            "void deep_ep::intranode::dispatch<8, 768>(int4*, float*)": "comm:AllToAll",
            GEMM1: "gemm", GEMM2: "gemm", GEMM3: "gemm",  # GEMM3's "relu" is the epilogue, not an activation
            "triton_tem_fused_mm_0": "gemm",
            "cudnn_generated_fort_native_sdpa_sm90_flash_fprop_wgmma_f16_knob_1_64x128x64_4x1x1_cga1x1x1_kernel0_0":
                "attention",
            "void cudnn::fusion::compute_dot_do_o_specialized<true, 64>(void const*)": "attention",
            "void cutlass::device_kernel<flash::enable_sm90_or_later<flash::FlashAttnFwdSm90<int>>>(int)": "attention",
            "fmha_cutlassF_bf16_aligned_64x64_rf_sm80(PyTorchMemEffAttention::AttentionKernel<int>::Params)":
                "attention",
            NORM: "memory:norm",
            "triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_0": "memory:norm",
            "triton_poi_fused__to_copy_clamp_mul_silu_split_0": "memory:activation",
            "triton_red_fused_copy__exp_sub_sum_unsqueeze_2": "memory:triton_fused",
            "triton_poi_fused__to_copy_arange_index_index_put_rsub_sub_view_0": "memory:triton_fused",
            "void at::native::sbtopk::gatherTopK<float, unsigned int, 2, false>(int)": "memory:permute_sort_topk",
            "void at_cuda_detail::cub::detail::radix_sort::DeviceRadixSortOnesweepKernel<long>(long*)":
                "memory:permute_sort_topk",
            "_permute_kernel": "memory:permute_sort_topk",
            "void at::native::(anonymous namespace)::compute_grad_weight<c10::BFloat16, long>(long const*)":
                "memory:permute_sort_topk",
            "void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::"
            "direct_copy_kernel_cuda(at::TensorIteratorBase&)::{lambda()#3}>>(int)": "memory:copy_cast",
            "void at::native::vectorized_elementwise_kernel<4, at::native::FillFunctor<float>>(int)":
                "memory:elementwise",
            "void transformer_engine::fused_rope_forward_kernel<__nv_bfloat16>(__nv_bfloat16 const*)":
                "memory:elementwise",
            "void multi_tensor_apply_kernel<TensorListMetadata<4, false>, transformer_engine::multi_tensor_adam::"
            "AdamFunctor<float, float, float, float, int>>(long)": "optimizer",
            "void multi_tensor_apply_kernel<TensorListMetadata<1, false>, transformer_engine::multi_tensor_l2norm::"
            "L2NormFunctor<float>>(long)": "optimizer",  # not a norm
            "my_custom_kernel": "other",
        }
        for name, expected in cases.items():
            with self.subTest(name=name[:60]):
                self.assertEqual(pr.classify(name), expected)

    def test_metadata_and_dma(self):
        self.assertEqual(pr.classify(SENDRECV, sendrecv_as="SendRecv"), "comm:SendRecv")
        self.assertEqual(pr.classify(SENDRECV, op="all_to_allv", sendrecv_as="SendRecv"), "comm:AllToAll")
        self.assertEqual(pr.classify(SENDRECV, op="send"), "comm:SendRecv")  # pipeline P2P stays P2P
        self.assertEqual(pr.classify(ONERANK), "comm:other")  # NCCL's single-rank kernel, by its name...
        self.assertEqual(pr.classify(ONERANK, op="allreduce"), "comm:AllReduce")  # ...its collective from metadata
        self.assertEqual(pr.classify(MEMCPY, kind="memcpy"), "memcpy")
        self.assertEqual(pr.classify("Memset (Device)", kind="memset"), "memcpy")
        for op, collective in (("_allgather_base", "AllGather"), ("allgather_into_tensor_coalesced", "AllGather"),
                               ("reduce_scatter_tensor_coalesced", "ReduceScatter"), ("allreduce", "AllReduce"),
                               ("alltoall", "AllToAll"), ("barrier", "other"), ("broadcast", "other")):
            self.assertEqual(pr.collective_of(op), collective)

    def test_short_names(self):
        self.assertEqual(pr._short("void at::native::kernel<4, at::native::FillFunctor<float>>(int, float)"),
                         "at::native::kernel<4, at::native::FillFunctor<float>>")
        self.assertEqual(pr._short(SENDRECV), "ncclDevKernel_SendRecv")
        self.assertEqual(pr._short(MEMCPY), MEMCPY)
        self.assertEqual(len(pr._short("k" * 200, 50)), 50)


class TestTrace(unittest.TestCase):
    """Step 1, 0-1000 us. Compute stream: GEMM 0-300, RMSNorm 300-400, GEMM 500-800. Comm stream: AllToAll
    250-450 (overlaps compute 250-400, exposed 400-450) and AllGather 850-950 (all exposed). Idle: 450-500,
    800-850, 950-1000.
    Step 2, 1000-2000 us. Compute stream: GEMM 1000-1400, memcpy 1400-1450. Comm stream: a single-rank AllReduce
    1450-1460 (exposed: a memcpy is not compute). Then idle to 2000."""

    def setUp(self):
        self.rep = pr.analyze_trace(make_trace(), CFG)
        self.s1, self.s2 = self.rep["steps"]

    def test_steps_and_categories(self):
        s1 = self.s1
        self.assertEqual([s["step"] for s in self.rep["steps"]], ["ProfilerStep#1", "ProfilerStep#2"])
        self.assertAlmostEqual(s1["wall_ms"], 1.0)
        self.assertEqual({c: v["count"] for c, v in s1["categories"].items()},
                         {"comm:AllGather": 1, "comm:AllToAll": 1, "gemm": 2, "memory:norm": 1})
        self.assertAlmostEqual(s1["gemm_share"], 0.6)
        self.assertAlmostEqual(s1["memory_share"], 0.1)
        self.assertAlmostEqual(s1["groups"]["gemm"]["pct_time"], 0.6)  # of 1000 us of kernel time
        self.assertAlmostEqual(s1["groups"]["comm"]["time_ms"], 0.3)
        self.assertEqual(s1["largest_group"], "gemm")
        self.assertAlmostEqual(self.s2["groups"]["memcpy"]["busy_ms"], 0.05)

    def test_exposed_and_overlapped_communication(self):
        s1 = self.s1
        self.assertAlmostEqual(s1["comm_fraction"], 0.3)
        self.assertAlmostEqual(s1["exposed_comm_ms"], 0.15)  # 50 us of AllToAll + 100 us of AllGather
        self.assertAlmostEqual(s1["overlapped_comm_ms"], 0.15)
        self.assertAlmostEqual(s1["comm_overlap_share"], 0.5)  # HTA's comm-comp overlap
        a2a, ag = s1["collectives"]["AllToAll"], s1["collectives"]["AllGather"]
        self.assertAlmostEqual(a2a["exposed_ms"], 0.05)
        self.assertAlmostEqual(a2a["overlapped_ms"], 0.15)
        self.assertAlmostEqual(ag["exposed_ms"], 0.1)
        self.assertAlmostEqual(ag["overlapped_ms"], 0.0)
        self.assertAlmostEqual(self.s2["collectives"]["AllReduce"]["exposed_ms"], 0.01)

    def test_collective_metadata_bytes_and_record_param_comms_join(self):
        a2a = self.s1["comm_ops"][0]
        self.assertEqual((a2a["collective"], a2a["op"], a2a["group"]),
                         ("AllToAll", "all_to_allv", "EXPERT_MODEL_PARALLEL_GROUP"))
        self.assertAlmostEqual(a2a["mbytes"], 2.0)  # 1e6 bf16 elements
        self.assertAlmostEqual(a2a["algbw_gbps"], 10.0)  # 2 MB in 200 us
        ag = self.s1["comm_ops"][1]
        self.assertEqual((ag["op"], ag["group"], ag["mbytes"]), ("-", "-", None))  # known by its name only
        ar = self.s2["comm_ops"][0]  # oneRankReduce: no "nccl" in the name, tied through External id 77
        self.assertEqual((ar["collective"], ar["op"], ar["group"]), ("AllReduce", "allreduce", "DATA_PARALLEL_GROUP"))

    def test_idle_gaps(self):
        g1, g2 = self.s1["gaps"], self.s2["gaps"]
        self.assertAlmostEqual(self.s1["idle_ms"], 0.15)
        self.assertEqual(g1["count"], 3)
        self.assertEqual([b["count"] for b in g1["buckets"]], [0, 3, 0, 0])  # three 50-us gaps
        first = g1["largest"][0]
        self.assertAlmostEqual(first["at_ms"], 0.45)
        self.assertEqual((first["before"], first["after"]), (SENDRECV, GEMM2))
        self.assertAlmostEqual(self.s2["idle_ms"], 0.54)
        self.assertEqual([b["count"] for b in g2["buckets"]], [0, 0, 1, 0])
        last = g2["largest"][0]
        self.assertAlmostEqual(last["ms"], 0.54)
        self.assertEqual((last["before"], last["after"]), (ONERANK, None))

    def test_alltoall_estimate(self):
        a = self.s1["alltoall"]
        self.assertEqual((a["kernels"], a["expected_kernels"]), (1, 12))
        self.assertAlmostEqual(a["time_ms"], 0.2)
        self.assertAlmostEqual(a["ms_per_layer_per_direction"], 0.2 / (2 * 2))
        self.assertAlmostEqual(a["ms_per_op"], 0.2 / (2 * 1 * 2 * 2))  # layers x micro-batches x passes x 2
        self.assertAlmostEqual(a["calls_per_layer_per_micro_batch"], 0.5)
        self.assertIsNone(self.s2["alltoall"]["ms_per_op"])
        self.assertEqual(pr.Assumptions().passes, 3)  # full recompute: forward, recomputed forward, backward
        self.assertTrue(any("differ from the expected 12" in n for n in self.rep["notes"]))

    def test_summary_tables_and_top_kernels(self):
        s = self.rep["summary"]
        self.assertAlmostEqual(s["wall_ms"], 1.0)
        self.assertAlmostEqual(s["comm_fraction"], (0.3 + 0.01) / 2)  # median of two steps
        self.assertAlmostEqual(s["alltoall_time_ms"], 0.1)
        all_steps = self.rep["all_steps"]
        self.assertEqual(all_steps["steps"], 2)
        self.assertAlmostEqual(all_steps["groups"]["gemm"]["pct_step"], 1.0 / 2.0)  # 1000 us of 2000
        top = self.rep["top_kernels"]
        self.assertEqual([k["name"] for k in top[:1]], [GEMM3])
        self.assertAlmostEqual(top[0]["pct_time"], 400 / 1460)
        self.assertEqual(sum(k["count"] for k in top), 8)
        self.assertFalse(any("GEMM does not dominate" in n for n in self.rep["notes"]))

    def test_whole_trace_without_steps_and_no_comm(self):
        rep = pr.analyze_trace(make_trace(steps=False), CFG)
        self.assertEqual(len(rep["steps"]), 1)  # the GPU-side ProfilerStep copy is not a step
        self.assertEqual(rep["steps"][0]["step"], "whole trace")
        self.assertAlmostEqual(rep["steps"][0]["wall_ms"], 1.46)
        text = pr.render_trace({"input": "t.json", **pr.analyze_trace(make_trace(comm=False), CFG)})
        self.assertIn("No communication kernels.", text)
        self.assertIn("no AllToAll kernels", text)

    def test_device_choice(self):
        trace = {"traceEvents": [gpu(GEMM1, 0, 10, 7, device=0), gpu(GEMM1, 0, 50, 7, device=1)]}
        self.assertEqual(pr.analyze_trace(trace, CFG)["device"], 1)  # the most GPU time
        self.assertAlmostEqual(pr.analyze_trace(trace, CFG, device=0)["steps"][0]["wall_ms"], 0.01)
        with self.assertRaises(ValueError):
            pr.analyze_trace(trace, CFG, device=5)

    def test_main_on_run_dir_writes_json(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d) / "run"
            (run / "torch_profile").mkdir(parents=True)
            with gzip.open(run / "torch_profile" / "rank-0.json.gz", "wt", encoding="utf-8") as f:
                json.dump(make_trace(), f)
            out = Path(d) / "report.json"
            code, text = run_main([str(run), "--json", str(out), "--moe-layers", "2", "--micro-batches", "1",
                                   "--no-full-recompute"])
            self.assertEqual(code, 0)
            self.assertIn("# Profile report: rank-0.json.gz", text)
            self.assertIn("| ProfilerStep#2 |", text)
            rep = json.loads(out.read_text())
            self.assertEqual(rep["assumptions"]["passes"], 2)
            self.assertAlmostEqual(rep["steps"][0]["exposed_comm_fraction"], 0.15)
            self.assertEqual(run_main([str(Path(d) / "missing.json")])[0], 1)
            self.assertEqual(run_main([d])[0], 1)  # a directory without a trace


class TestKernelSummaryCsv(unittest.TestCase):
    def test_new_and_old_columns(self):
        with tempfile.TemporaryDirectory() as d:
            new, old = Path(d) / "new.csv", Path(d) / "old.csv"
            new.write_text(NEW_CSV)
            old.write_text("﻿" + OLD_CSV)  # a byte-order mark before the header
            rows = pr.read_kern_sum_csv(new)
            self.assertEqual(len(rows), 5)
            self.assertEqual(rows[0], {"name": GEMM1, "instances": 100, "total_us": 6000.0})  # "6,000,000" ns
            self.assertTrue(rows[3]["name"].endswith("(int, float)"))  # a quoted name with a comma
            self.assertEqual([r["total_us"] for r in pr.read_kern_sum_csv(old)], [600.0, 400.0])
            us = Path(d) / "us.csv"  # nsys stats --timeunit usec
            us.write_text('"Time (%)","Total Time (us)","Instances","Avg (us)","Name"\n100.0,6000,10,600,"k"\n')
            self.assertEqual(pr.read_kern_sum_csv(us)[0]["total_us"], 6000.0)
            bad = Path(d) / "bad.csv"
            bad.write_text("a,b\n1,2\n")
            with self.assertRaises(ValueError):
                pr.read_kern_sum_csv(bad)

    def test_categories_shares_and_alltoall(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "k.csv"
            path.write_text(NEW_CSV)
            rows = pr.read_kern_sum_csv(path)
        cfg = pr.Assumptions(moe_layers=1, micro_batches=1, full_recompute=False)
        rep = pr.analyze_kern_sum(rows, cfg, steps=2, gpus=1)
        self.assertAlmostEqual(rep["kernel_time_ms"], 12.0)
        self.assertAlmostEqual(rep["groups"]["gemm"]["pct_time"], 0.5)
        self.assertAlmostEqual(rep["groups"]["comm"]["pct_time"], 0.35)
        self.assertAlmostEqual(rep["categories"]["memory:norm"]["pct_time"], 0.1)
        self.assertAlmostEqual(rep["categories"]["other"]["time_ms"], 0.6)
        self.assertEqual(rep["collectives"]["AllToAll"]["count"], 40)  # the SendRecv kernel
        a = rep["alltoall"]
        self.assertAlmostEqual(a["time_ms"], 1.5)  # 3 ms over 2 steps x 1 GPU
        self.assertAlmostEqual(a["kernels"], 20)
        self.assertAlmostEqual(a["ms_per_op"], 1.5 / (1 * 1 * 2 * 2))
        self.assertIsNone(rep["summary"]["comm_fraction"])  # no timeline, no step time
        self.assertTrue(any("no timeline" in n for n in rep["notes"]))
        self.assertEqual(rep["top_kernels"][0]["name"], GEMM1)
        per_gpu = pr.analyze_kern_sum(rows, cfg, steps=2, gpus=4)  # a capture that holds 4 ranks
        self.assertAlmostEqual(per_gpu["alltoall"]["time_ms"], 3.0 / 8)
        totals = pr.analyze_kern_sum(rows, cfg)  # without --steps: totals only
        self.assertIsNone(totals["alltoall"]["time_ms"])
        self.assertIsNone(totals["groups"]["gemm"]["ms_per_step_per_gpu"])
        self.assertTrue(any("--steps" in n for n in totals["notes"]))

    def test_nsys_rep_prints_the_command_then_reads_the_csv(self):
        with tempfile.TemporaryDirectory() as d:
            rep = Path(d) / "nsys.nsys-rep"
            rep.write_bytes(b"")
            code, text = run_main([str(rep)])
            self.assertEqual(code, 2)
            self.assertIn(f"nsys stats --report cuda_gpu_kern_sum --format csv --output {Path(d) / 'nsys'} {rep}",
                          text)
            (Path(d) / "nsys_cuda_gpu_kern_sum.csv").write_text(NEW_CSV)
            code, text = run_main([str(rep), "--steps", "2"])
            self.assertEqual(code, 0)
            self.assertIn("Nsight Systems kernel summary", text)
            self.assertIn("ms per step per GPU", text)


class TestCompare(unittest.TestCase):
    def test_side_by_side(self):
        with tempfile.TemporaryDirectory() as d:
            trace, slow, kern = Path(d) / "a.json", Path(d) / "b.json", Path(d) / "k.csv"
            trace.write_text(json.dumps(make_trace()))
            t = make_trace()
            for e in t["traceEvents"]:  # the same run with 1.5x longer steps
                if e["name"].startswith("ProfilerStep") and e["cat"] == "user_annotation":
                    e["ts"], e["dur"] = e["ts"] * 1.5, e["dur"] * 1.5
            slow.write_text(json.dumps(t))
            kern.write_text(NEW_CSV)
            out = Path(d) / "cmp.json"
            code, text = run_main(["--compare", f"v4router={trace}", "--compare", f"nvlink_off={slow}",
                                   "--compare", f"nsys={kern}", "--json", str(out)])
            self.assertEqual(code, 0)
            self.assertIn("| v4router | trace | 1.00 | 1.00x |", text)
            self.assertIn("| nvlink_off | trace | 1.50 | 1.50x |", text)
            self.assertIn("| nsys | nsys csv | - | - |", text)
            runs = json.loads(out.read_text())["compare"]
            self.assertEqual([r["name"] for r in runs], ["v4router", "nvlink_off", "nsys"])
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            pr.main([])  # neither INPUT nor --compare


if __name__ == "__main__":
    unittest.main()
