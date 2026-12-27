"""Small offline checks for the algorithm boundaries and the released evidence."""

import io
import json
import unittest
from contextlib import redirect_stdout

import numpy as np

from mindtheargs.cad.decision import calibrate, decide, intervene, selected
from mindtheargs.cad.train import batches
from mindtheargs.config import THRESHOLD
from mindtheargs.data.toolrl import ToolExample
from mindtheargs.evaluation.metrics import default_aware, em
from mindtheargs.evaluation.report import observations, paired, print_tables, report, rows
from mindtheargs.grpo.advantages import decision_reward, decision_signals
from mindtheargs.grpo.reward import RewardConfig, score_response
from mindtheargs.grpo.train import (
    Sample,
    build_datum,
    compute_group_advantages,
    weight_micro_batch_for_global_mean,
)


def call(**args):
    obj = json.dumps(dict(name="search", parameters=args))
    return f"<think></think>\n<tool_call>\n{obj}\n</tool_call>"


class Execution(unittest.TestCase):
    def test_abstention_and_format(self):
        def reward(body):
            return decision_reward(
                "<think></think>\n" + body, stop_reason="stop", num_tokens=20, max_tokens=1024
            )

        for bad in [
            "OK",
            "N/A.",
            "<tool_call>{broken}</tool_call>",
            '{"name":"search"}',
            call(city="X"),
        ]:
            self.assertEqual(reward(bad), 0)
        self.assertEqual(reward("Which city?"), 1)
        signals = decision_signals([1, 1, 0, 0], [1, 0, 1, 0])
        self.assertEqual([x.gated_format_reward for x in signals], [1, 0, 0, 0])
        self.assertAlmostEqual(signals[0].format_advantage, np.sqrt(3), places=5)
        self.assertGreater(signals[1].decision_advantage + 0.25 * signals[1].format_advantage, 0)
        self.assertEqual(decision_signals([0] * 4, [1] * 4)[0].format_advantage, 0)

    def test_recorded_pre_call_credit(self):
        for row in rows("training/credit"):
            d = list(map(float, row["decision_rewards"].split()))
            f = list(map(float, row["format_rewards"].split()))
            signals = decision_signals(d, f)
            self.assertEqual(
                sum(x.decision_advantage != 0 for x in signals), int(row["decision_nonzero"])
            )
            self.assertEqual(sum(x.format_advantage != 0 for x in signals), int(row["format_nonzero"]))
        credit = observations()["credit"]
        self.assertEqual(
            (credit["groups"], credit["trajectories"], credit["decision_pass"]), (14, 56, 9)
        )
        self.assertEqual((credit["decision_nonzero"], credit["format_nonzero"]), (24, 0))

    def test_non_target_groups(self):
        for has_call in (True, False):
            ref = call(city="York") if has_call else "<think></think>\n<response>Done.</response>"
            e = ToolExample("x", "", "" if has_call else "<obs>result</obs>", ref, has_call)
            group = [
                Sample(
                    0, [1, 2, 3], [4, 5], [-1.0, -2.0], s, "stop", score_response(s, ref, RewardConfig())
                )
                for s in (ref, "bad")
            ]
            compute_group_advantages(group, True)
            vanilla = [s.advantage for s in group]
            compute_group_advantages(group, True, batch=[e], advantage_mode="decoupled")
            self.assertEqual(vanilla, [s.advantage for s in group])
            self.assertGreater(vanilla[0], 0)
            datum = weight_micro_batch_for_global_mean([build_datum(group[0])], 4)[0].loss_fn_inputs
            np.testing.assert_array_equal(datum["target_tokens"].to_numpy(), [0, 0, 4, 5])
            np.testing.assert_allclose(
                datum["advantages"].to_numpy(), [0, 0, vanilla[0] / 4, vanilla[0] / 4]
            )

    def test_typed_defaults(self):
        schema = {"required": ["city"], "properties": {"expand": {"type": "boolean", "default": False}}}
        x = {
            "tools": [{"name": "search", "parameters": schema}],
            "gold": {"name": "search", "parameters": {"city": "York"}},
        }
        for v in [False, 0, True]:
            row = {"text": call(city="York", expand=v), "stop_reason": "stop", "num_tokens": 20}
            self.assertFalse(em(x, row))
            self.assertEqual(default_aware(x, row, False), v is False)


class Discrimination(unittest.TestCase):
    def test_mask_and_permutation(self):
        class Digits:
            ids = list(range(15, 25))

            def prompt(self, query, tool, fields, check):
                return [100, 101, fields.index("city") + 1]

        row = dict(
            positive="p", negative="n", field="city", tool={"parameters": {"required": ["city", "day"]}}
        )
        for fixed in [False, True]:
            for _, _, pair in batches(Digits(), [row], fixed=fixed):
                targets = []
                for d in pair:
                    np.testing.assert_array_equal(d.loss_fn_inputs["weights"].to_numpy(), [0, 0, 0.5])
                    targets.append(d.loss_fn_inputs["target_tokens"].to_numpy())
                a, b = targets
                np.testing.assert_array_equal(a[:-1], b[:-1])
                self.assertEqual(a[-1], 15)
                self.assertEqual(b[-1], 15 + b[-2])
                if fixed:
                    self.assertEqual(b[-1], 16)

    def test_threshold_and_routing(self):
        t = dict(name="search", parameters={"properties": {"city": {}}, "required": ["city"]})
        self.assertIsNone(selected({"tools": [t]}, {"text": call() + call()}))
        self.assertIsNone(selected({"tools": [t, t]}, {"text": call()}))
        d = decide(["city"], [-4.0, -1.0])
        self.assertIsNone(intervene(t, d, 3.0))
        self.assertIn("city", intervene(t, d, THRESHOLD))

    def test_replay_calibration(self):
        pred = {
            (x["id"], x["side"]): dict(
                field=x["best"], s=float(x["margin"]), margins={x["field"]: float(x["target_margin"])}
            )
            for x in rows("ablations/development")
            if x["model"] == "cad"
        }
        result = calibrate(pred)["calibrated"]
        self.assertEqual((result["tau"], result["pair"], result["blocked"]), (THRESHOLD, 98, 1))

    def test_paired_replay(self):
        data = paired("holdout")
        self.assertEqual([r["counts"]["aware_pda"] for r in data["methods"].values()], [4, 93, 181, 204])
        self.assertEqual(
            (data["identical_calls"], data["selective_ask"], data["selective_success"]), (22, 17, 16)
        )
        margins = data["sensitivity"]
        self.assertEqual((margins["n"], margins["increased"], margins["crossed"]), (22, 21, 17))
        # Median of paired differences, not the difference between marginal medians.
        self.assertAlmostEqual(margins["delta_median"], 10.37949, places=5)
        self.assertEqual(data["only_combination"], 16)
        self.assertEqual(data["exclusive_overlap"], 4)
        self.assertEqual(data["newly_routable_among_exclusive"], 10)

    def test_report_separates_cohorts(self):
        result = report()
        # The two counts happen to be 16 on the holdout. Use distinct values to catch a swap.
        result["holdout"].update(selective_success=15, only_combination=12)
        output = io.StringIO()
        with redirect_stdout(output):
            print_tables(result)
        before, after = output.getvalue().split("Complementarity · 309 held-out pairs")
        self.assertIn("Counterfactual sensitivity · 22 identical-call pairs", before)
        self.assertIn("15 achieved paired success", before)
        self.assertIn("12 pairs were solved exclusively", after)
