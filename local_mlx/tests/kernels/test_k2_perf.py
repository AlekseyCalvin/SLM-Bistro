"""Regression checks for the K2 accounting and shared chooser."""
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import patch

from bistro_local import attention
from bistro_local.engine.execution import KVSettings
from bistro_local.engine.kv_geometry import layout, model_from_config
from bistro_local.kernel_chooser import Candidate, Case, ModelKey, Replay, choose, phase_accounts
from bistro_local.perf import account, attribute_intervals, bound, trace
from bistro_local.perf.measurement import Measurement
from bistro_local.perf.workload import checkpoint


class Accounting(unittest.TestCase):
    def test_same_lane_is_unioned_conflicts_are_unattributed(self):
        terms = attribute_intervals(1., [(0., .5, "compute"), (.2, .7, "compute"), (.4, .9, "host")],
                                    observed=("io",))
        self.assertAlmostEqual(terms["compute"], .4)
        self.assertAlmostEqual(terms["host"], .2)
        self.assertEqual(terms["io"], 0)
        self.assertIsNone(terms["syncs"])
        sample = trace(dict(phase="decode", tokens=2, wall_s=1., terms_s=terms,
                            observed_s={"host_completion_wait": .95}))
        self.assertAlmostEqual(sample["unattributed_s"], .4)
        with self.assertRaisesRegex(ValueError, "overlap"):
            trace(dict(phase="decode", tokens=2, wall_s=1., terms_s={"host": .55, "io": .55}))

    def test_bound_overlaps_and_charges_draft_once_per_window(self):
        rates = {"rates": {"memory_Bps": {"value": 100.}, "launch_s": {"value": .05},
                           "matmul_Fps": {"fp16:prefill": {"value": 100.}}}}
        common = dict(matmul_key="fp16:prefill", flops=15., pass_bytes=5., launches=1,
                      bytes=dict(weights=10, experts=0, kv=0, state=0))
        work = dict(common, phase="verify", tokens=3, launched_tokens=5, draft=common)
        floor = bound(work, rates)
        self.assertAlmostEqual(floor["wall_floor_s"], .3)
        self.assertAlmostEqual(floor["terms_s"]["bytes"], .2)
        sample = dict(phase="verify", tokens=3, wall_s=.4, terms_s={"compute": .24})
        comparison = account(sample, floor)
        self.assertAlmostEqual(comparison["wall_gap_s_per_token"], .1 / 3)
        self.assertAlmostEqual(comparison["terms"]["compute"]["gap_s_per_token"], -.02)
        self.assertIsNone(comparison["terms"]["bytes"]["measured_s_per_token"])
        with self.assertRaisesRegex(ValueError, "same phase"):
            account(dict(sample, tokens=5), floor)

    def test_distinct_fence_and_round_trip_bounds_with_composite_window(self):
        machine = {"rates": {"round_trip_s": {"value": .030}, "fence_s": {"value": .002},
                             "matmul_Fps": {"fp16:prefill": {"value": 100}, "fp16:decode": {"value": 50}}}}
        prefill = dict(syncs=0, flops=1., matmul_key="fp16:prefill")
        decode = dict(syncs=1, sync_kind="queue_fence", flops=1., matmul_key="fp16:decode")
        floor = bound(dict(phase="decode", tokens=8, stages=[prefill, decode]), machine)
        self.assertAlmostEqual(floor["terms_s"]["compute"], .03)
        self.assertAlmostEqual(floor["terms_s"]["syncs"], .002)
        self.assertAlmostEqual(floor["wall_floor_s"], .03)
        self.assertAlmostEqual(bound(dict(phase="decode", tokens=1, syncs=1), machine)["terms_s"]["syncs"], .03)
        del machine["rates"]["fence_s"]
        self.assertIsNone(bound(dict(phase="decode", tokens=1, syncs=1, sync_kind="queue_fence"),
                                machine)["terms_s"]["syncs"])

    def test_measured_counts_fill_unplanned_path_bounds(self):
        machine = {"rates": {"launch_s": {"value": .002}, "round_trip_s": {"value": .02},
                             "fence_s": {"value": .001}, "disk_Bps": {"value": 100.}}}
        sample = dict(phase="decode", tokens=2, wall_s=.3, terms_s={"launches": .030},
                      counts={"launches": 5, "syncs": 1, "disk_bytes": 10, "page_cache_bytes": 0})
        work = dict(phase="decode", tokens=2, sync_kind="queue_fence")
        path = phase_accounts(sample, work, machine)["decode"]
        self.assertAlmostEqual(path["terms"]["launches"]["bound_s_per_token"], .005)
        self.assertAlmostEqual(path["terms"]["launches"]["gap_s_per_token"], .01)
        self.assertAlmostEqual(path["terms"]["io"]["bound_s_per_token"], .05)
        self.assertAlmostEqual(path["terms"]["syncs"]["bound_s_per_token"], .0005)
        self.assertIn("observed counts for launches", path["bound_source"])
        explicit = phase_accounts(sample, dict(work, launches=2), machine)["decode"]
        self.assertAlmostEqual(explicit["terms"]["launches"]["bound_s_per_token"], .002)
        no_fence_kind = phase_accounts(sample, machine=machine)["decode"]
        self.assertIsNone(no_fence_kind["terms"]["syncs"]["bound_s_per_token"])

    def test_checkpoint_charges_reads_per_forward_and_kv_for_candidate_rows(self):
        model = model_from_config(dict(model_type="llama", hidden_size=16, num_attention_heads=4,
                                       num_key_value_heads=2, num_hidden_layers=2, vocab_size=32))
        model["components"] = {"modules": [{"name": "layers.0.mlp.up_proj.weight", "in": 16, "out": 32}]}
        geometry = layout(model, "torch-mps", 2, KVSettings(format="full"))
        weights = dict(bytes=1030, parts={"attention": 900, "embeddings": 128, "other": 2})
        plain = checkpoint(model, weights, geometry, phase="decode", tokens=2, context=8, precision="fp16")
        verify = checkpoint(model, weights, geometry, phase="verify", tokens=2, context=8, launched_tokens=4,
                            precision="fp16")
        self.assertEqual(plain["bytes"]["weights"], 2 * 902 + 2 * 4)
        self.assertEqual(verify["bytes"]["weights"], 902 + 4 * 4)
        self.assertEqual(verify["bytes"]["kv"], geometry.sizes(12)["bytes"])
        self.assertEqual(plain["target_passes"], 2)
        self.assertEqual(verify["target_passes"], 1)
        self.assertGreater(verify["flops"], plain["flops"])

    def test_hybrid_estimates_projections_and_dense_layers_without_inventing_recurrence(self):
        model = model_from_config(dict(model_type="qwen3_5", hidden_size=16, num_attention_heads=4,
                                       num_key_value_heads=2, num_hidden_layers=2, vocab_size=32,
                                       layer_types=["linear_attention", "full_attention"],
                                       linear_num_key_heads=1, linear_num_value_heads=2,
                                       linear_key_head_dim=4, linear_value_head_dim=4))
        model["components"] = {"modules": [{"name": "layers.0.linear_attn.in_proj_qkv.weight", "in": 16, "out": 8}]}
        geometry = layout(model, "torch-mps", 2, KVSettings(format="full"))
        weights = {"bytes": 256, "parts": {"attention": 256}}
        row = checkpoint(model, weights, geometry, phase="prefill", tokens=2, context=0,
                         precision="fp16", write_cache=False)
        self.assertEqual(geometry.counts["fixed"], 1)
        self.assertEqual(row["bytes"]["kv"], 0)
        self.assertEqual(row["ops"], {"linear_flops": 2 * 2 * 16 * 8, "attention_flops": 4 * 4 * 4 * 3})
        self.assertEqual(row["flops"], 704)

    def test_machine_reports_mfa_without_opening_the_extension(self):
        from bistro_local.perf import machine
        from bistro_local.kernels import mfa

        with tempfile.TemporaryDirectory() as root, patch.object(mfa, "is_built", return_value=True), patch.object(
            mfa, "_load_extension", side_effect=AssertionError("Read-only candidate state attempted UMFA load")
        ), patch.dict("os.environ", {mfa.OPT_IN: ""}):
            state = machine.load("mps", root, cache_dir=root)["candidates"]["umfa"]
        self.assertTrue(state["built"])
        self.assertFalse(state["loaded"])
        self.assertEqual(state["state"], "disabled")

    def test_reported_metal_placement_controls_the_memory_graph(self):
        from bistro_local.perf import topology

        metal = dict(name="same misleading name", registry_id=7, unified=True)
        shared = topology.describe("mps", 21, metal=metal)
        dedicated = topology.describe("mps", 22, metal=dict(metal, unified=False))
        missing = topology.describe("mps", 21)
        self.assertEqual(shared["paths"]["executor-memory"]["store"], "host-ram")
        self.assertEqual(dedicated["paths"]["executor-memory"]["store"], "metal:7:ram")
        self.assertEqual(dedicated["paths"]["host-upload"]["from"], "host-ram")
        self.assertIsNone(dedicated["paths"]["host-upload"]["rate_key"])
        self.assertEqual(shared["paths"]["volume-read"]["store"], "volume:21")
        self.assertEqual(dedicated["paths"]["volume-read"]["store"], "volume:22")
        self.assertIsNone(missing["paths"]["executor-memory"]["store"])

    def test_mfa_status_only_mentions_a_trap_for_the_current_fingerprint(self):
        from pathlib import Path
        from bistro_local.kernels import mfa
        from bistro_local.tuner import KernelCache

        with tempfile.TemporaryDirectory() as root, patch.object(mfa, "is_built", return_value=True), patch.dict(
            "os.environ", {mfa.OPT_IN: ""}
        ):
            cache = KernelCache(Path(root))
            with patch("bistro_local.tuner.KernelCache", return_value=cache), patch.object(
                mfa, "_probe_fingerprint", return_value="old"
            ) as fingerprint:
                cache.save_probe("umfa_mps_sdpa", "old", {"ok": False, "crashed": True, "signal": "SIGTRAP"})
                self.assertIn("stream trap", mfa.status()["reason"])
                fingerprint.return_value = "new"
                self.assertIn("hasn’t been checked", mfa.status()["reason"])
                self.assertIsNone(mfa.status()["probe_detail"])

    def test_bound_prices_known_paths_and_leaves_unresolved_rates_open(self):
        from bistro_local.perf import topology

        graph = topology.describe("mps", 2, metal=dict(registry_id=7, unified=False))
        machine = {"topology": graph, "rates": {"memory_Bps": {"value": 100},
                   "matmul_Fps": {"packed:decode": {"value": 100},
                                  "float16:decode": {"value": 50, "status": "unresolved"}}}}
        work = dict(phase="decode", tokens=2, bytes=dict(weights=10, experts=0, kv=4, state=0),
                    pass_bytes=6, upload_bytes=100, arithmetic=[
                        {"operation": "linear", "flops": 11, "rate_key": "packed:decode"},
                        {"operation": "dense_attention", "flops": 1000, "rate_key": "float16:decode"},
                    ])
        result = bound(work, machine)
        self.assertAlmostEqual(result["wall_floor_s"], .2)
        self.assertAlmostEqual(result["terms_s"]["compute"], .11)
        cost, = result["resources"]
        self.assertEqual(cost["traffic"]["executor-memory"]["store"], "metal:7:ram")
        self.assertEqual(cost["traffic"]["host-upload"]["bytes"], 100)
        self.assertIsNone(cost["traffic"]["host-upload"]["floor_s"])
        self.assertIsNone(cost["arithmetic"][1]["floor_s"])

    def test_machine_can_read_old_rates_without_probing_metal(self):
        import json
        from bistro_local.perf import machine, topology

        with tempfile.TemporaryDirectory() as root, patch.object(topology, "_metal_device",
                                                                 side_effect=AssertionError("Accessed Metal")):
            old, path = machine._location("mps", root, root, "3")
            rates = machine._empty_rates()
            rates["memory_Bps"] = {"value": 100, "source": "fixture"}
            path.write_text(json.dumps(dict(old, rates=rates)))
            facts = machine.load("mps", root, root)
        self.assertTrue(facts["cached"])
        self.assertEqual(facts["versions"]["probe"], "3")
        self.assertEqual(facts["rates"], rates)
        self.assertIsNone(facts["topology"]["paths"]["executor-memory"]["store"])


class Chooser(unittest.TestCase):
    def test_trial_order_prices_the_whole_candidate_step(self):
        from torch import tensor

        model = {"arm": "builtin"}

        def plan(traffic, launches):
            return dict(phase="decode", tokens=2, launches=launches,
                        bytes=dict(weights=traffic, experts=0, kv=0, state=0))

        def candidate(name, work):
            def install(model):
                model["arm"] = name
                return lambda: model.update(arm="builtin")
            return Candidate(name, name, "v1", install, hook_safe=True, targets=("launches",),
                             expected_reduction=1., workloads={"decode": work})

        def run(model):
            seconds = 1. if model["arm"] == "builtin" else .8
            return Replay(tensor([.2]), tensor([1]), seconds, 2, trace=dict(
                phase="decode", tokens=2, wall_s=seconds, terms_s={"launches": .2}))

        arms = [candidate("more_traffic", plan(400, 2)), candidate("less_traffic", plan(50, 8))]
        machine = {"rates": {"launch_s": {"value": .006}, "memory_Bps": {"value": 1000.}}}
        result = choose(model, ModelKey("fixture", "", "cpu", {}, {}), arms,
                        [Case("decode", run, workload=plan(100, 10))], machine=machine,
                        measurement=Measurement(looks=(9,), budget_s=5))
        self.assertEqual(result["trial_order"], ["less_traffic", "more_traffic"])
        rows = {row["id"]: row for row in result["rows"]}
        self.assertAlmostEqual(rows["less_traffic"]["whole_step_saving_s"], .05)
        self.assertAlmostEqual(rows["more_traffic"]["whole_step_saving_s"], -.3)

    def test_confident_gain_and_unresolved_are_distinct_with_no_exclusion_cache(self):
        from torch import tensor

        model = {"arm": "builtin"}
        runs = {}
        durations = {"builtin": 1., "gain": .8, "regression": 1.3, "equal": 1., "wrong": .5, "failed": .4}

        def arm(name):
            def install(model):
                model["arm"] = name
                return lambda: model.update(arm="builtin")
            return Candidate(name, name, "v", install, hook_safe=True, targets=("launches",))

        def run(model):
            name = model["arm"]
            runs[name] = runs.get(name, 0) + 1
            if name == "failed":
                raise RuntimeError("test device failed")
            logits = [0., 3.] if name != "wrong" else [3., 0.]
            return Replay(tensor(logits), tensor([1]), durations[name], 16)

        key = ModelKey("fixture", "r", "cpu", {}, {})
        arms = [arm(name) for name in durations if name != "builtin"]
        case = Case("plain", run)
        with tempfile.TemporaryDirectory() as root:
            policy = Measurement(looks=(9, 12), budget_s=10)
            result = choose(model, key, arms, [case], cache_dir=root, measurement=policy)
            rows = {row["id"]: row for row in result["rows"]}
            self.assertEqual(result["winner"], "gain")
            self.assertEqual([rows[name]["outcome"] for name in durations if name != "builtin"],
                             ["kept", "excluded", "pending", "contract_violated", "failed"])
            self.assertEqual(runs["gain"], 19)
            self.assertEqual(rows["gain"]["cases"]["plain"]["gain_interval"]["low"], 1.25)
            self.assertEqual(rows["gain"]["cases"]["plain"]["target_saving_s_per_replay"], None)
            self.assertFalse(choose(model, key, arms, [case], cache_dir=root, measurement=policy)["cached"])
            stopped = choose(model, key, arms, [case], cache_dir=root,
                             measurement=replace(policy, budget_s=1e-12))
            self.assertTrue(all(row["outcome"] == "budget_expired" for row in stopped["rows"][1:]))

    def test_finite_looks_use_the_last_prespecified_interval(self):
        policy = Measurement(looks=(9, 12), budget_s=10)
        self.assertFalse(policy.interval([1.2] * 8)["resolved"])
        row = policy.interval([1.2] * 9 + [.1, 9.])
        self.assertEqual((row["samples"], row["checked_samples"], row["median"]), (11, 9, 1.2))
        self.assertTrue(row["resolved"])
        self.assertFalse(policy.interval([.7, 1.2, 1.6] * 4)["resolved"])

    def test_decision_separates_width_from_direction(self):
        policy = Measurement(looks=(9, 12))
        above = policy.interval([1.2, 1.6, 2.4] * 3)
        below = policy.interval([.4, .65, .95] * 3)
        equal = policy.interval([.97, 1., 1.04] * 3)
        open_ = policy.interval([.85, 1., 1.18] * 3)
        self.assertFalse(above["resolved"])
        self.assertFalse(below["resolved"])
        self.assertEqual([row["decision"] for row in (above, below, equal, open_)],
                         ["above", "below", "equal", "open"])
        self.assertEqual(policy.outcome(["above", "equal"]), "pending")
        self.assertEqual(policy.outcome(["above", "open"]), "unresolved")
        self.assertEqual(policy.outcome(["above", "open"], deadline=True), "budget_expired")

    def test_native_abort_isolated_and_cached_before_candidate_install(self):
        from pathlib import Path
        from torch import tensor
        from bistro_local.kernels.probe import isolated
        from bistro_local.tuner import KernelCache

        with tempfile.TemporaryDirectory() as root:
            cache = KernelCache(Path(root))
            def preflight():
                return isolated("abort-fixture", "os", "abort", {}, revision="v1", cache=cache)

            def install(_):
                raise AssertionError("Crashing candidate reached the model worker")

            arm = Candidate("abort", "Aborting arm", "v1", install, preflight=preflight)
            sample = Case("plain", lambda _: Replay(tensor([.2]), tensor([1]), 1., 1))
            choice = choose({}, ModelKey("fixture", "", "cpu", {}, {}), [arm], [sample], measurement=Measurement())
            row = choice["rows"][1]
            self.assertEqual(choice["winner"], "builtin")
            self.assertEqual(row["outcome"], "failed")
            self.assertIn("SIGABRT", row["reason"])
            self.assertTrue(preflight()["cached"])

    def test_targeted_ranking_oracle_and_cache(self):
        from torch import tensor

        model = {"setting": "builtin"}
        setup = []
        replayed = []
        durations = {"builtin": (1., .4), "promote": (.7, .2), "unknown": (.5, None),
                     "wrong": (.6, .1), "slow": (.99, .18)}

        def arm(name, reduction, cost):
            def install(model):
                setup.append(name)
                model["setting"] = name

                def restore():
                    model["setting"] = "builtin"

                return restore
            return Candidate(name, name, "v1", install, (("compile", cost),), hook_safe=True,
                             targets=("launches",), expected_reduction=reduction)

        def run(model):
            key = model["setting"]
            replayed.append(key)
            sec, launches = durations[key]
            logits = [0., 3.] if key != "wrong" else [3., 0.]
            return Replay(tensor(logits), tensor([1]), sec, 10,
                          trace={"phase": "decode", "tokens": 10, "wall_s": sec,
                                 "terms_s": {"launches": launches}})

        arms = [arm("slow", .25, .5), arm("unknown", .9, .9), arm("wrong", .1, 1), arm("promote", .8, .01)]
        case = Case("held-out", run, workload=dict(phase="decode", tokens=10, launches=1))
        machine = {"rates": {"launch_s": {"value": .05}}, "memory": {"available_bytes": 5}}
        key = ModelKey("fixture", "same", "cpu", {}, {})
        with tempfile.TemporaryDirectory() as root:
            result = choose(model, key, arms, [case], cache_dir=root, repeats=3, machine=machine)
            self.assertEqual(setup[0], "promote")
            rounds = [replayed[:5], replayed[5:9], replayed[9:13], replayed[13:17]]
            self.assertEqual([row.index("builtin") for row in rounds], [0, 3, 0, 3])
            self.assertEqual(result["winner"], "promote")
            self.assertEqual(model["setting"], "builtin")
            reasons = {row["id"]: row.get("reason", "") for row in result["rows"]}
            self.assertIn("targeted gap", reasons["unknown"])
            self.assertIn("kl_mean", reasons["wrong"])
            self.assertIn("end-to-end gain", reasons["slow"])
            machine["memory"] = {"available_bytes": 3}
            arms[0] = replace(arms[0], setup_seconds=(("compile", 7.),))
            saved = choose(model, key, arms, [case], cache_dir=root, repeats=3, machine=machine)
            self.assertTrue(saved["cached"])
            self.assertEqual(saved["machine"]["memory"]["available_bytes"], 3)

    def test_attention_legacy_cache_skips_remeasurement(self):
        from pathlib import Path
        from types import SimpleNamespace
        from torch import nn
        from bistro_local import statefiles

        model = nn.Linear(1, 1)
        model.config = SimpleNamespace(_attn_implementation="eager")
        model.set_attn_implementation = lambda setting: setattr(model.config, "_attn_implementation", setting)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "attention.json"
            statefiles.update(path, lambda _: {"test||Linear|cpu|float32|long-alignment-v1": "sdpa"})
            with patch.object(attention, "_cache_file", return_value=path), patch.object(
                attention, "_timed", side_effect=AssertionError("Legacy cache hit must not measure")
            ), patch.dict("os.environ", {"BISTRO_TUNER": ""}):
                receipt = attention.tune(model, key="test")
        self.assertEqual(receipt["chose"], "sdpa")
        self.assertEqual(receipt["why"], "cached measurement")
        self.assertIsNone(model._bistro_attention_perf)


if __name__ == "__main__":
    unittest.main()
