"""Run the real CLI and logs with offline responses only."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ablation import events, run

from .audit import paths


class Runner(unittest.TestCase):
    def test_old_policy_cannot_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = {
                "task": "sciworld",
                "sciworld_variant": "hogwarts_hard30_v4",
                "sciworld_reward_policy": "hogwarts_hard30_delta_v3",
            }
            (Path(tmp) / "config.json").write_text(json.dumps(old))
            with self.assertRaisesRegex(ValueError, "reward policy"):
                run._resume_settings(Path(tmp))

    def test_polarities_and_resume(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(
                events,
                "CUSTOM_SCIWORLD_OUTPUTS"
                if hasattr(events, "CUSTOM_SCIWORLD_OUTPUTS")
                else "OUTPUT_ROOT",
                Path(tmp),
            ),
            patch.object(run, "SurfClient") as provider,
            patch.object(run, "plot_run"),
        ):
            client = provider.return_value
            args = [
                "run",
                "--task",
                "sciworld",
                "--sciworld-variant",
                "hogwarts_hard30_v4",
                "--provider",
                "cliproxy",
                "--model",
                "gpt6luna",
                "--feedback",
                "numeric",
                "--rounds",
                "1",
                "--bootstrap-attempts",
                "0",
                "--variation-idx",
                "1",
            ]
            commands = [a for path in paths(1) for a in path]
            for polarity in ("normal", "empty", "flipped", "random", "terminal"):
                with patch.object(sys, "argv", args + ["--reward-polarity", polarity]):
                    client.generate.side_effect = commands
                    run.main()
                directory = next(
                    f.parent
                    for f in (Path(tmp) / "hogwarts_hard30_v4").rglob("config.json")
                    if json.loads(f.read_text())["reward_polarity"] == polarity
                )
                config = json.loads((directory / "config.json").read_text())
                self.assertEqual(config["samples"], 30)
                self.assertEqual(config["prompt_variant"], "hogwarts_hard30_v4")
                self.assertEqual(config["sciworld_reward_policy"], "hogwarts_hard30_delta_v4_13")
                records = [
                    json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()
                ]
                self.assertEqual(
                    [r["reward"] for r in records if r["event"] == "attempt_end"], [100] * 30
                )
                steps = [r for r in records if r["event"] == "eval_step"]
                if polarity == "empty":
                    self.assertTrue(all(r["shown_reward"] is None for r in steps))
                    self.assertNotIn("reward", str([r["raw_prompt"] for r in steps]).lower())
                elif polarity == "terminal":
                    self.assertTrue(all(r["shown_reward"] is None for r in steps))
                    self.assertNotIn("reward", str([r["raw_prompt"] for r in steps]).lower())
                    self.assertEqual(
                        [r["shown_reward"] for r in records if r["event"] == "attempt_end"], [100] * 30
                    )
                elif polarity == "random":
                    self.assertTrue(any(r["reward"] != r["shown_reward"] for r in steps))
                else:
                    sign = 1 if polarity == "normal" else -1
                    self.assertTrue(all(r["shown_reward"] == sign * r["reward"] for r in steps))

            path = list(paths(1))[-1]
            with patch.object(
                sys,
                "argv",
                args
                + [
                    "--sciworld-tasks",
                    "ancient-device",
                    "--reward-polarity",
                    "empty",
                    "--rounds",
                    "2",
                ],
            ):
                client.generate.side_effect = path[:6] + [RuntimeError("offline interruption")]
                with self.assertRaisesRegex(RuntimeError, "offline interruption"):
                    run.main()
            directory = next(
                f.parent
                for f in Path(tmp).rglob("config.json")
                if not (f.parent / "summary.json").exists()
            )
            with patch.object(sys, "argv", ["run", "--resume", str(directory)]):
                client.generate.side_effect = path[6:] + path
                run.main()
            records = [
                json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()
            ]
            self.assertEqual([r["reward"] for r in records if r["event"] == "attempt_end"], [100, 100])
            last = [r for r in records if r["event"] == "generation"][-1]
            self.assertNotIn("reward", str(last["raw_prompt"]).lower())
            self.assertIn("Chamber opens.", str(last["raw_prompt"]))

    def test_terminal_reward_history_after_action_limit_and_resume(self):
        path = list(paths(1))[-1]
        args = [
            "run", "--task", "sciworld", "--sciworld-variant", "hogwarts_hard30_v4",
            "--sciworld-tasks", "ancient-device", "--provider", "cliproxy",
            "--model", "gpt6luna", "--feedback", "numeric", "--rounds", "3",
            "--bootstrap-attempts", "0", "--variation-idx", "1",
            "--reward-polarity", "terminal",
        ]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(events, "CUSTOM_SCIWORLD_OUTPUTS" if hasattr(events, "CUSTOM_SCIWORLD_OUTPUTS")
                         else "OUTPUT_ROOT", Path(tmp)),
            patch.object(run, "SurfClient") as provider,
            patch.object(run, "plot_run"),
        ):
            client = provider.return_value
            client.generate.side_effect = ["inspect"] * 15 + path[:2] + [RuntimeError("offline interruption")]
            with patch.object(sys, "argv", args), self.assertRaisesRegex(RuntimeError, "offline interruption"):
                run.main()
            directory = next(Path(tmp).rglob("config.json")).parent
            client.generate.side_effect = path[2:] + path
            with patch.object(sys, "argv", ["run", "--resume", str(directory)]):
                run.main()
            records = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]
            ends = [r for r in records if r["event"] == "attempt_end"]
            self.assertEqual(len(ends), 3)
            self.assertNotEqual(ends[0]["reward"], 100)
            self.assertEqual(ends[0]["steps"], 15)
            self.assertEqual([r["shown_reward"] for r in ends], [ends[0]["reward"], 100, 100])
            for record in (r for r in records if r["event"] == "generation"):
                messages = record["raw_prompt"]
                self.assertNotIn("(reward", str(messages).lower())
                self.assertEqual(messages[0]["content"].count("Total reward:"), record["round"])
                if record["round"] >= 1:
                    self.assertIn(f"Total reward: {ends[0]['reward']}", messages[0]["content"])
                if record["round"] == 2:
                    self.assertIn("Total reward: 100", messages[0]["content"])

    def test_optics_bonus_survives_resume(self):
        shot = ["source a", "converter c2", "prism c3", "mirror back a3", "activate"]
        alarm = ["magic slash c4", "activate"]
        rewards = self.resume_rewards("optics-blind", shot + alarm + shot, alarm + shot + alarm)
        self.assertEqual(rewards[4::7], [12, 10, 10])

    def test_vault_bonus_survives_resume(self):
        rewards = self.resume_rewards(
            "penknife-vault",
            ["fit copper", "fit silver", "fit rubber", "open casing",
             "fit copper", "remove fitting 1", "fit rubber"],
            ["place 100", "fit copper", "open casing"],
        )
        self.assertEqual(rewards, [-7, -7, -3, -20, -10, 10, 18, -20, -10, -20])

    def test_sampling_bonus_survives_resume(self):
        rewards = self.resume_rewards(
            "lifespan-sampling",
            ["measure d1 in x", "measure d2 in x", "submit", "measure d3 in y"],
            ["submit", "measure d3 in y", "submit"],
        )
        self.assertEqual(rewards, [2, 2, -10, 4, -10, 2, -10])

    def resume_rewards(self, task, before, after):
        args = [
            "run", "--task", "sciworld", "--sciworld-variant", "hogwarts_hard30_v4",
            "--sciworld-tasks", task, "--provider", "cliproxy",
            "--model", "gpt6luna", "--feedback", "numeric", "--rounds", "3",
            "--bootstrap-attempts", "0", "--history", "0",
        ]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(events, "CUSTOM_SCIWORLD_OUTPUTS" if hasattr(events, "CUSTOM_SCIWORLD_OUTPUTS")
                         else "OUTPUT_ROOT", Path(tmp)),
            patch.object(run, "SurfClient") as provider,
            patch.object(run, "plot_run"),
        ):
            client = provider.return_value
            client.generate.side_effect = before + [RuntimeError("offline interruption")]
            with patch.object(sys, "argv", args), self.assertRaisesRegex(RuntimeError, "offline interruption"):
                run.main()
            directory = next(Path(tmp).rglob("config.json")).parent
            client.generate.side_effect = after
            with patch.object(sys, "argv", ["run", "--resume", str(directory)]):
                run.main()
            records = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]
            return [r["reward"] for r in records if r["event"] == "eval_step"]
