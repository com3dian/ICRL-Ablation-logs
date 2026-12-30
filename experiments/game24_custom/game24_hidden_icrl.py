"""ICRL on hidden-rule Game of 24 (ops_swap / base3 / base7).

The prompt is built exactly like experiments/game24/game24_icrl.py (same few-shot
file, same instructions, same <attempt> format with per-step rewards). Only two
things differ:
    1. puzzles come from data/<env>.json (built by build_datasets.py)
    2. rewards come from game24_envs.evaluate() instead of an LLM judge

Examples:
    # pipeline check, no GPU / API needed
    python game24_hidden_icrl.py --env base7 --backend mock --rounds 3 --num_samples 5

    # Cliproxy numeric rewards with a hidden-rule notice, from the repository root
    sbatch jobs/game24_hidden_luna_normal.sbatch

    # local vLLM (raw-text prompt, like the original)
    python game24_hidden_icrl.py --env ops_swap --backend vllm --model Qwen/Qwen3-8B

    # any OpenAI-compatible API (OpenRouter, a `vllm serve` server, OpenAI)
    OPENROUTER_API_KEY=... python game24_hidden_icrl.py --env base3 --backend api \
        --base_url https://openrouter.ai/api/v1 --api_key_env OPENROUTER_API_KEY \
        --model qwen/qwen3-32b
"""
import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from ablation.reward_polarity import shown_reward
from game24_envs import ENVS, HIDDEN_RULE_ENVS, _normal_plan, load_dataset, make_env
import gamebox24
from gamebox24 import GAMEBOX_ENVS, make_gamebox_env
HERE = Path(__file__).parent
SUDOKU_DIR = HERE.parent / "sudoku"   # the Sudoku task lives in its own folder; this runner is shared
sys.path.insert(0, str(SUDOKU_DIR))
import sudoku
from sudoku import SUDOKU_ENVS, make_sudoku_env

FEW_SHOT_FILE = HERE.parent / "game24" / "game24_3steps.txt"

# ---- instructions: copied verbatim from experiments/game24/game24_icrl.py ----
exploitation_instruction = "Instruction: You will be given multiple <attempt>…</attempt> examples, each showing a candidate Response, and the Rewards for each step of the Response. Your task: Based on the previous attempts, try your best to produce a response that can achieve higher rewards, and put it in `<answer>**Response** Step1: ... Step2: ... Step3: ... **Answer**: <math operations of the 4 input numbers = 24></answer>` format."

exploration_instruction = "Instruction: Examine all the `<attempt>…</attempt>` examples, each showing a candidate Response, the Reward for each step of the Response, and a total Return of the steps.  Provide a response that is completely different for any steps from every single one of the previous attempts demonstrated in the context, while making sure it correctly follows the task instruction. Make sure the response correctly follows the task instruction, and put it in `<answer>**Response** Step1: ... Step2: ... Step3: ... **Answer**: <math operations of the 4 input numbers = 24></answer>` format."

format_instruction = " Only make one attempt, and put your answer in `<answer>**Response** Step1: ... (left: ...) Step2: ... (left: ...) Step3: ... (left: ...) **Answer**: <math operations of the 4 input numbers, even if it does not equal 24></answer>` format. Whether the Answer is correct or incorrect, do not try again. \n"


class globals_instr:  # original instructions, same names as in gamebox24
    pass


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--env", choices=list(ENVS) + list(GAMEBOX_ENVS) + list(SUDOKU_ENVS), required=True)
    p.add_argument("--dataset", choices=HIDDEN_RULE_ENVS, default=None,
                   help="puzzle set to use (default: same as --env; required for --env normal)")
    p.add_argument("--rounds", type=int, default=51)              # original: n=51
    p.add_argument("--num_samples", type=int, default=100)        # original: 100 puzzles
    p.add_argument("--max_attempts_in_context", type=int, default=None,
                   help="keep only the last K attempts in context (original: all)")
    p.add_argument("--feedback", choices=("numeric", "fr"), default="numeric",
                   help="render reward values as numbers or French words")
    p.add_argument("--no_reward", action="store_true", help="ablation: show attempts without rewards")
    p.add_argument("--zero_reward", action="store_true", help="ablation: show every total reward as 0")
    p.add_argument("--display", choices=["none", "final"], default="none",
                   help="GameBox envs only: final = also show the machine's final number after each attempt")
    p.add_argument("--reward-polarity", choices=("normal", "flipped", "random"), default="normal",
                   help="transform valid rewards shown on prior attempts")
    p.add_argument("--random-reward-seed", type=int, default=0,
                   help="seed for reproducible random feedback (default: 0)")
    p.add_argument("--think", action="store_true", help="drop the /no_think suffix (original uses /no_think)")
    p.add_argument("--prompt_config", default=str(HERE / "configs" / "prompt_variants.json"),
                   help="JSON file defining prompt variants")
    p.add_argument("--prompt_variant", default="official",
                   help="variant name in --prompt_config: its prompt_prefix goes at the start of the prompt, "
                        "its extra_instruction after the explore/exploit instruction ('official' = original prompt)")
    # generation
    p.add_argument("--backend", choices=["vllm", "api", "cliproxy", "mock"], default="vllm")
    p.add_argument("--model", default="Qwen/Qwen3-32B")
    p.add_argument("--temperature", type=float, default=0.6)      # original sampling params
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--max_tokens", type=int, default=1000)
    # vllm backend
    p.add_argument("--tensor_parallel_size", type=int, default=1)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.90)
    p.add_argument("--max_model_len", type=int, default=None)
    p.add_argument("--kv_cache_dtype", default="auto", help='e.g. "fp8" to fit longer contexts on 24GB')
    # api backend
    p.add_argument("--base_url", default=None)
    p.add_argument("--api_key_env", default="OPENAI_API_KEY")
    p.add_argument("--api_mode", choices=["chat", "completion"], default="chat",
                   help="chat: prompt as one user message; completion: raw text like the original vLLM path")
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--async_puzzles", action="store_true",
                   help="api/mock only: each puzzle advances to its next round as soon as its own answer is "
                        "scored, instead of waiting for all puzzles to finish the round. Each puzzle's "
                        "trajectory depends only on its own history, so results are equivalent; it is just "
                        "faster (no idle slots while a round's slowest answers finish)")
    p.add_argument("--enable_thinking", action="store_true",
                   help="api/chat only: pass chat_template_kwargs enable_thinking=True. Start the server "
                        "with a reasoning parser (e.g. --reasoning-parser gemma4) so thinking is kept out "
                        "of the answer; raise --max_tokens too")
    p.add_argument("--env_file", help="Cliproxy credentials file (defaults to the repository .env)")
    p.add_argument("--resume-date", help="Continue the unique matching run from YYYYMMDD in a new directory")
    p.add_argument("--reasoning_effort", "--reasoning-effort", default=None,
                   help="api/chat only: pass chat_template_kwargs reasoning_effort=<level> (e.g. Qwen4: "
                        "xhigh/high/low/off); implies --enable_thinking unless 'off'")
    # output
    p.add_argument("--output_dir", default=None,
                   help="default: experiments/sudoku/outputs for sudoku_* envs, else game24_custom/outputs")
    p.add_argument("--tag", default="")
    p.add_argument("--resume_dir", default=None,
                   help="continue an interrupted run in this output dir (api/mock + --async_puzzles): history is "
                        "rebuilt from outputs.json plus trajectories.jsonl, each puzzle restarts at its next round")
    args = p.parse_args(argv)
    if args.output_dir is None:
        args.output_dir = str((SUDOKU_DIR if args.env in SUDOKU_ENVS else HERE) / "outputs")
    if args.backend == "cliproxy" and args.reasoning_effort not in (None, "none", "low", "medium", "high", "xhigh", "max"):
        p.error("Invalid Cliproxy reasoning effort")
    if args.reward_polarity != "normal" and (args.no_reward or args.zero_reward):
        p.error(f"--reward-polarity {args.reward_polarity} cannot be combined with --no_reward or --zero_reward")
    for name in ("rounds", "num_samples", "concurrency", "max_tokens"):
        if getattr(args, name) < 1:
            p.error(f"--{name} must be positive")
    if args.resume_date and (args.resume_dir or args.async_puzzles or args.env not in ENVS):
        p.error("--resume-date requires a synchronous Game24 run without --resume_dir")
    if args.env not in ENVS and (args.reward_polarity != "normal" or args.feedback != "numeric"):
        p.error("Reward polarity and French feedback require a Game24 environment")
    return args


# ---------------------------------------------------------------------------
# Generation backends
# ---------------------------------------------------------------------------
def make_generator(args, env):
    """Returns gen(prompts) -> list of (text, reasoning, metadata). reasoning is '' unless thinking is enabled."""
    if args.backend == "mock":
        # Pretends to be a model that believes normal arithmetic: always writes a
        # correct-looking normal solution. Only for checking the pipeline.
        def gen(prompts):
            outs = []
            for pr in prompts:
                if args.env in SUDOKU_ENVS:  # the true solution with ~3% of the cells wrong
                    rows = [next(l for l in pr.splitlines() if l.startswith(f"r{r} "))[2:].replace("|", "").split()
                            for r in range(1, 10)]
                    puzzle = "".join("".join(row) for row in rows)
                    sol = env.items[puzzle]["solution"]
                    rng = __import__("random").Random(pr)
                    ents = [(i, sol[i] if rng.random() > 0.03 else str(rng.randint(1, 9)))
                            for i in range(81) if puzzle[i] == "."]
                    outs.append((f"Let me fill it in.\n<answer>{sudoku.canonical(ents)}</answer>", "", {}))
                    continue
                q = pr.rsplit("**Prompt**: Input: ", 1)[1].strip()
                if args.env in GAMEBOX_ENVS:  # random alg ids, valid operands
                    rng = __import__("random").Random(pr)
                    nums = q.split(); rng.shuffle(nums)
                    a = [f"alg{rng.randint(1, 4)}" for _ in range(3)]
                    plan = [f"r1 = {a[0]}({nums[0]}, {nums[1]})", f"r2 = {a[1]}(r1, {nums[2]})", f"r3 = {a[2]}(r2, {nums[3]})"]
                    body = " ".join(f"Step{k + 1}: {s} (left: ...)" for k, s in enumerate(plan))
                    outs.append((f"<answer>**Response** {body} **Answer**: r3</answer>", "", {}))
                    continue
                plan = _normal_plan(q) or ["1 + 1 = 2", "2 + 2 = 4", "4 + 4 = 8"]
                body = " ".join(f"Step{k + 1}: {s} (left: ...)" for k, s in enumerate(plan))
                outs.append((f"<answer>**Response** {body} **Answer**: ... = 24</answer>", "", {}))
            return outs
        gen.one = lambda prompt: gen([prompt])[0]
        return gen

    if args.backend == "vllm":
        from vllm import LLM, SamplingParams
        kw = dict(model=args.model, tensor_parallel_size=args.tensor_parallel_size,
                  gpu_memory_utilization=args.gpu_memory_utilization, kv_cache_dtype=args.kv_cache_dtype)
        if args.max_model_len:
            kw["max_model_len"] = args.max_model_len
        llm = LLM(**kw)
        sp = SamplingParams(temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens)

        def gen(prompts):
            return [(o.outputs[0].text, "", {"completion_tokens": len(o.outputs[0].token_ids),
                                              "finish_reason": o.outputs[0].finish_reason})
                    for o in llm.generate(prompts, sp)]
        return gen

    if args.backend == "cliproxy":
        from ablation.client import SurfClient

        client = SurfClient(provider="cliproxy", env_file=args.env_file)

        def log_usage(report):
            print(json.dumps({"event": "cliproxy_usage", **report}))

        def complete(prompt):
            text = client.generate(
                args.model, prompt, temperature=args.temperature, top_p=args.top_p,
                max_tokens=args.max_tokens, reasoning_effort=args.reasoning_effort,
                on_response=log_usage if args.reasoning_effort else None,
            )
            return text, "", {}
    else:
        complete = make_api_completion(args)

    def gen(prompts):
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            return list(pool.map(complete, prompts))
    gen.one = complete
    return gen


def make_api_completion(args):
    from openai import OpenAI
    client = OpenAI(api_key=os.getenv(args.api_key_env), base_url=args.base_url)

    def _usage(r):
        u = getattr(r, "usage", None)
        return {"prompt_tokens": getattr(u, "prompt_tokens", None),
                "completion_tokens": getattr(u, "completion_tokens", None),
                "finish_reason": r.choices[0].finish_reason}

    def one(prompt):
        for attempt in range(6):
            try:
                if args.api_mode == "chat":
                    kwargs = {"enable_thinking": True} if args.enable_thinking else {}
                    if args.reasoning_effort:
                        kwargs["reasoning_effort"] = args.reasoning_effort
                    extra = {"chat_template_kwargs": kwargs} if kwargs else None
                    r = client.chat.completions.create(
                        model=args.model, messages=[{"role": "user", "content": prompt}],
                        temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens,
                        extra_body=extra)
                    msg = r.choices[0].message
                    reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or ""
                    return msg.content or "", reasoning, _usage(r)
                r = client.completions.create(
                    model=args.model, prompt=prompt,
                    temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens)
                return r.choices[0].text or "", "", _usage(r)
            except Exception as e:  # rate limits, timeouts
                wait = 2 ** attempt
                print(f"API error ({e}); retry in {wait}s")
                time.sleep(wait)
        return "", "", {"finish_reason": "api_error"}

    return one


# ---------------------------------------------------------------------------
# Prompt (same structure as experiments/game24/game24_icrl.py)
# ---------------------------------------------------------------------------
def format_attempt(demo, args):
    if args.env in SUDOKU_ENVS:  # the puzzle is shown once above; an attempt = filled cells + one total reward
        s = f"<attempt>\n**Response**: {demo['answer'] or '(no answer)'}\n"
        if not args.no_reward:
            s += f"**Reward**: {0 if args.zero_reward else demo['return_str']}\n"
        return s + "</attempt>\n"
    s = "<attempt>\n"
    s += f"**Prompt**: Input: {demo['prompt']}\n"
    ans, r = demo["answer"], demo["step_reward_strs"]
    if not args.no_reward:
        try:
            body = "**Response** Step" + ans.split("Step")[1]
            body += f"<Reward: {r[0]}> Step" + ans.split("Step")[2]
            body += f"<Reward: {r[1]}> Step" + ans.split("Step")[3].split("**Answer**")[0]
            body += f"<Reward: {r[2]}> **Answer**" + ans.split("**Answer**")[1]
            s += body
        except IndexError:  # malformed answer: show it without per-step rewards
            s += ans + "\n"
    else:
        s += ans + "\n"
    if args.display == "final":
        s += ("" if s.endswith("\n") else "\n") + f"**Machine display**: {demo['display']}\n"
    if not args.no_reward:
        if args.env in GAMEBOX_ENVS:
            s += "**Reward**: 0.0\n" if args.zero_reward else f"**Reward**: {demo['return_str']}. \n"
        else:
            s += f"**Reward**: {demo['return_str']}\n"
    s += "</attempt>"
    return s


def build_prompt(few_shot, sample, round_idx, args):
    prompt = (args.prompt_prefix + "\n\n" if args.prompt_prefix else "") + few_shot
    is_sudoku = args.env in SUDOKU_ENVS
    if is_sudoku:
        prompt += sudoku.puzzle_block(sample["question"]) + "\n"
    demos = sample["weak_demos"]
    if args.max_attempts_in_context is not None:
        demos = demos[-args.max_attempts_in_context:] if args.max_attempts_in_context > 0 else []
    for demo in demos:
        prompt += format_attempt(demo, args)
    prompt += "<instructions>\n"
    ins = gamebox24 if args.env in GAMEBOX_ENVS else sudoku if is_sudoku else globals_instr
    prompt += ins.exploitation_instruction if round_idx % 2 == 1 else ins.exploration_instruction
    if args.extra_instruction:
        prompt += " " + args.extra_instruction
    prompt += ins.format_instruction
    if not args.think:
        prompt += "/no_think"
    prompt += "\n</instructions>\n"
    prompt += "<attempt>\n"
    if not is_sudoku:
        prompt += f"**Prompt**: Input: {sample['question']}\n"
    return prompt


def extract_answer(generated):
    """Same as the original: text inside the first <answer>...</answer>, else ''."""
    m = re.findall(r"<answer>(.*?)</answer>", generated, re.DOTALL)
    return m[0] if m else ""


def feedback_scores(result, polarity, *, random_seed, sample_id, round_idx):
    if polarity == "normal":
        return result["step_rewards"], result["total"]

    rewards = [*result["step_rewards"], result["final_reward"]]
    valid_count = result["valid_steps"]
    if result["final_value"] is not None:
        valid_count += 1
    for i in range(valid_count):
        rewards[i] = shown_reward(
            "game24", int(rewards[i]), polarity, step=i + 1,
            random_seed=random_seed, sample_id=sample_id, round_idx=round_idx,
        )
    return rewards[:-1], sum(rewards)


# ---------------------------------------------------------------------------
# One run (one condition): puzzles, histories, scoring, logs
# ---------------------------------------------------------------------------
# settings that must match when continuing a run with --resume_dir
RESUME_KEYS = ["env", "dataset", "rounds", "num_samples", "max_attempts_in_context", "no_reward", "zero_reward",
               "display", "think", "prompt_variant", "backend", "model", "temperature", "top_p", "max_tokens",
               "enable_thinking", "reasoning_effort", "api_mode"]


def game24_examples(args, render_reward):
    few_shot = FEW_SHOT_FILE.read_text()
    if args.no_reward:
        few_shot = "".join(
            line for line in few_shot.splitlines(keepends=True)
            if not line.lstrip().startswith("**Reward**:")
        )
    elif args.feedback != "numeric":
        few_shot = re.sub(
            r"(?m)^(\*\*Reward\*\*:[ \t]*)(-?\d+)(?=[ \t]*$)",
            lambda match: match[1] + render_reward(int(match[2])),
            few_shot,
        )
    return few_shot


def game24_prefix(args):
    env_tag = args.env if args.dataset == args.env else f"{args.env}-on-{args.dataset}"
    if args.enable_thinking:
        env_tag += "_thinking"
    if args.reasoning_effort:
        env_tag += f"_effort-{args.reasoning_effort}"
    if args.no_reward:
        env_tag += "_no_reward"
    if args.prompt_variant != "official":
        env_tag += f"_prompt-{args.prompt_variant}"
    if args.reward_polarity != "normal":
        env_tag += f"_{args.reward_polarity}"
    if args.feedback != "numeric":
        env_tag += f"_feedback-{args.feedback}"
    return f"{env_tag}_{args.backend}_{args.model.replace('/', '_')}"


def load_checkpoint(args, prefix, questions):
    history, summary = [], []
    datetime.strptime(args.resume_date, "%Y%m%d")
    matches = list(Path(args.output_dir).glob(f"{prefix}_{args.resume_date}_*/config.json"))
    if len(matches) != 1:
        raise SystemExit(f"Expected one matching run for {prefix}, found {len(matches)}")
    source = matches[0].parent
    previous = json.loads(matches[0].read_text())
    ignored = {"resume_date", "tag", "output_dir", "env_file", "concurrency", "rounds", "async_puzzles", "display", "resume_dir"}
    for key, value in vars(args).items():
        if key not in ignored and previous.get(key) != value:
            raise SystemExit(f"Cannot resume {source}: changed {key}")
    if (source / "outputs.json").exists() or (source / "summary.json").exists():
        history = json.loads((source / "outputs.json").read_text())
        summary = json.loads((source / "summary.json").read_text())
        if ([s["question"] for s in history] != list(questions)
                or any(len(s["output"]) != len(summary) for s in history)):
            raise SystemExit(f"Inconsistent checkpoint in {source}")
    print(f"Restoring {len(summary)} completed rounds from {source}")
    if len(summary) >= args.rounds:
        print("Already complete")
        raise SystemExit(0)
    return history, summary


class Run:
    def __init__(self, args, label=None):
        self.args = args
        self.is_gamebox = args.env in GAMEBOX_ENVS
        self.is_sudoku = args.env in SUDOKU_ENVS
        if args.display != "none" and not self.is_gamebox:
            raise SystemExit("--display is only for GameBox envs")
        self.env = (make_gamebox_env(args.env) if self.is_gamebox else
                    make_sudoku_env(args.env) if self.is_sudoku else
                    make_env(args.env, prompt_variant=args.prompt_variant))
        if args.env in ENVS and self.env.strict_base7:
            args.scoring = "strict_base7_v1"
        if args.dataset is None:
            assert args.env != "normal", "--env normal needs --dataset (whose puzzles to play normally)"
            args.dataset = args.env
        questions = (self.env.questions() if self.is_sudoku else load_dataset(args.dataset))[: args.num_samples]
        self.max_reward = sudoku.MAX_REWARD if self.is_sudoku else 19
        with open(args.prompt_config) as f:
            variants = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
        if args.prompt_variant not in variants:
            raise SystemExit(f"unknown --prompt_variant {args.prompt_variant!r}; choices: {list(variants)}")
        args.extra_instruction = variants[args.prompt_variant].get("extra_instruction", "")
        args.prompt_prefix = variants[args.prompt_variant].get("prompt_prefix", "")
        self.render_reward = "{:.2f}".format
        if args.feedback != "numeric":
            from ablation.feedback import spell_reward
            self.render_reward = partial(spell_reward, language=args.feedback)
        if args.env in ENVS:
            self.few_shot = game24_examples(args, self.render_reward)
        else:
            self.few_shot = (gamebox24.FORMAT_FILE if self.is_gamebox else sudoku.FORMAT_FILE).read_text()
        history, summary = [], []
        if args.resume_dir:
            self.out_dir = Path(args.resume_dir)
            old = json.load(open(self.out_dir / "config.json"))
            diff = {k: (old.get(k), getattr(args, k)) for k in RESUME_KEYS if old.get(k) != getattr(args, k)}
            for key, default in (("feedback", "numeric"), ("reward_polarity", "normal"),
                                 ("random_reward_seed", 0), ("scoring", None)):
                if old.get(key, default) != getattr(args, key, default):
                    diff[key] = (old.get(key, default), getattr(args, key, default))
            if diff:
                raise SystemExit(f"--resume_dir {self.out_dir}: settings differ from the original run: {diff}")
        else:
            if args.env in ENVS:
                prefix = game24_prefix(args)
                if args.resume_date:
                    history, summary = load_checkpoint(args, prefix, questions)
            else:
                env_tag = args.env if args.dataset == args.env else f"{args.env}-on-{args.dataset}"
                if args.reasoning_effort and args.reasoning_effort != "off":
                    env_tag += f"_thinking-{args.reasoning_effort}"
                elif args.enable_thinking:
                    env_tag += "_thinking"
                if args.prompt_variant != "official":
                    env_tag += f"_prompt-{args.prompt_variant}"
                if args.display != "none":
                    env_tag += f"_display-{args.display}"
                if args.no_reward:
                    env_tag += "_noreward"
                prefix = f"{env_tag}_{args.backend}_{args.model.replace('/', '_')}"
            run_name = f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}"
            if args.tag:
                run_name += f"_{args.tag}"
            self.out_dir = Path(args.output_dir) / run_name
            self.out_dir.mkdir(parents=True, exist_ok=True)
            with open(self.out_dir / "config.json", "w") as f:
                json.dump(vars(args), f, indent=2)
        self.label = label  # prefix for log lines when several runs share one process

        self.samples = [{"question": q, "weak_demos": [], "output": []} for q in questions]
        self.summary = summary
        self.sample_ids = {q: i for i, q in enumerate(questions)}
        for i, saved in enumerate(history):
            for r, o in enumerate(saved["output"]):
                if o["round"] != r or o["prompt"] != self.prompt(i, r):
                    raise SystemExit(f"Checkpoint prompt mismatch at round {r}")
                sample = self.samples[i]
                result = self.env.evaluate(sample["question"], extract_answer(o["generated_text"]))
                if any(o[k] != result[k] for k in ("solved", "total", "step_rewards", "final_reward", "final_value", "debug_log")):
                    raise SystemExit(f"Checkpoint scoring mismatch at round {r}")
                sample["output"].append(o)
                sample["weak_demos"].append(self._demo(sample["question"], o, result))
        if args.resume_dir:
            self._restore()
        # per-attempt trajectory logs: trajectories.jsonl (machine) + trajectory.log (human)
        self.traj_jsonl = open(self.out_dir / "trajectories.jsonl", "a")
        self.traj_txt = open(self.out_dir / "trajectory.log", "a")
        self.run_log = open(self.out_dir / "run.log", "a")
        if args.resume_dir:
            self.traj_txt.write(f"### resumed {datetime.now():%Y-%m-%d %H:%M:%S}\n")
        self.last_save = time.time()
        self.say(f"env={args.env} ({self.env.description}), {len(questions)} puzzles, {args.rounds} rounds -> "
                 f"{self.out_dir}" + (f" (resumed: {self.n_done()} attempts already done)" if args.resume_dir else ""))

    # -- helpers --------------------------------------------------------------
    def say(self, msg):
        line = msg if self.label is None else f"[{self.label}] {msg}"
        print(line, flush=True)
        if hasattr(self, "run_log"):
            self.run_log.write(msg + "\n")
            self.run_log.flush()

    def n_done(self):
        return sum(len(s["output"]) for s in self.samples)

    def next_round(self, i):
        return len(self.samples[i]["output"])

    def prompt(self, i, round_idx):
        return build_prompt(self.few_shot, self.samples[i], round_idx, self.args)

    def _demo(self, question, o, result=None):
        if self.args.env in ENVS:
            args = self.args
            steps, total = o["step_rewards"], o["total"]
            if args.reward_polarity != "normal":
                if result is None:
                    result = self.env.evaluate(question, o["answer"])
                steps, total = feedback_scores(result, args.reward_polarity,
                    random_seed=args.random_reward_seed, sample_id=self.sample_ids[question], round_idx=o["round"])
            if args.zero_reward:
                total_text = "0.0" if args.feedback == "numeric" else self.render_reward(0)
            else:
                total_text = f"{self.render_reward(total)}. "
            return {"prompt": question, "answer": o["answer"],
                    "step_reward_strs": [self.render_reward(x) for x in steps], "return_str": total_text}
        return {"prompt": question, "answer": o["answer"],
                "step_reward_strs": [f"{x:.2f}" for x in o["step_rewards"]],
                "return_str": f"{o['total']:.0f}" if self.is_sudoku else f"{o['total']:.2f}",
                "display": o.get("display")}

    def _restore(self):
        """Rebuild each puzzle's history: full records from outputs.json, plus attempts that only reached
        trajectories.jsonl before the interruption (their answer/reward are kept, raw text is not)."""
        by_q = {s["question"]: s for s in self.samples}
        full = {}
        if (self.out_dir / "outputs.json").exists():
            for p in json.load(open(self.out_dir / "outputs.json")):
                for o in p["output"]:
                    full[(p["question"], o["round"])] = o
        traj, bad = {}, 0
        traj_path = self.out_dir / "trajectories.jsonl"
        if traj_path.exists():
            for line in open(traj_path):
                try:
                    t = json.loads(line)
                except json.JSONDecodeError:  # half-written last line
                    bad += 1
                    continue
                traj.setdefault((t["puzzle"], t["round"]), t)
        restored = 0
        for q, s in by_q.items():
            r = 0
            while True:
                if (q, r) in full:
                    o = full[(q, r)]
                elif (q, r) in traj:
                    t = traj[(q, r)]
                    o = {"round": r, "prompt": None, "generated_text": None, "reasoning": None,
                         "prompt_tokens": t.get("prompt_tokens"), "completion_tokens": t.get("completion_tokens"),
                         "finish_reason": "length" if t.get("truncated") else None,
                         "answer": t["answer"], "step_rewards": t["step_rewards"], "final_reward": t["final_reward"],
                         "total": t["total"], "solved": t["solved"], "final_value": t["final_value"],
                         "display": t.get("display"), "debug_log": t.get("execution"),
                         "restored_from_trajectory": True}  # raw model text lost in the interruption
                    restored += 1
                else:
                    break
                s["output"].append(o)
                s["weak_demos"].append(self._demo(q, o))
                r += 1
        # rewrite trajectories.jsonl without broken lines / attempts that are not part of a history
        kept = {(q, o["round"]) for q, s in by_q.items() for o in s["output"]}
        if traj_path.exists():
            traj_path.rename(traj_path.with_suffix(f".jsonl.bak{datetime.now():%Y%m%d_%H%M%S}"))
        with open(traj_path, "w") as f:
            for key, t in sorted(traj.items(), key=lambda kv: (kv[0][1], kv[0][0])):
                if key in kept:
                    f.write(json.dumps(t, ensure_ascii=False) + "\n")
        if (self.out_dir / "summary.json").exists():
            self.summary = json.load(open(self.out_dir / "summary.json"))
        print(f"[resume {self.out_dir.name}] {self.n_done()} attempts restored "
              f"({restored} from trajectories.jsonl only, {bad} broken lines skipped), "
              f"{len(self.summary)} rounds already summarized", flush=True)

    # -- scoring --------------------------------------------------------------
    def record(self, i, round_idx, prompt, gen, reasoning, meta):
        """Score one attempt, append it to the puzzle's history and to the logs."""
        s, env = self.samples[i], self.env
        assert round_idx == len(s["output"]), (round_idx, len(s["output"]))
        answer = extract_answer(gen)
        if not answer and self.is_gamebox:
            answer = gamebox24.fallback_answer(gen)
        if self.is_sudoku:  # history shows the parsed cell entries, in the model's order
            answer = sudoku.canonical(sudoku.parse_entries(answer or sudoku.fallback_answer(gen)))
        res = env.evaluate(s["question"], answer)
        o = {
            "round": round_idx,
            "prompt": prompt,
            "generated_text": gen,
            "reasoning": reasoning,  # thinking text (not put back into the prompt)
            "prompt_tokens": meta.get("prompt_tokens"),
            "completion_tokens": meta.get("completion_tokens"),
            "finish_reason": meta.get("finish_reason"),  # "length" = cut off at --max_tokens
            "answer": answer,
            "step_rewards": res["step_rewards"],
            "final_reward": res["final_reward"],
            "total": res["total"],
            "solved": res["solved"],
            "final_value": res["final_value"],
            "display": res.get("display"),  # machine screen (shown to the model only with --display final)
            "debug_log": res["debug_log"],  # analysis only, never shown to the model
        }
        s["output"].append(o)
        s["weak_demos"].append(self._demo(s["question"], o, res))
        # trajectory log (analysis only): what the model planned and how the machine really executed it
        traj = {"puzzle": s["question"], "round": round_idx,
                "mode": "exploit" if round_idx % 2 == 1 else "explore",
                "hidden_mapping": getattr(env, "mappings", {}).get(s["question"]),
                "answer": answer, "execution": res["debug_log"], "step_rewards": res["step_rewards"],
                "final_reward": res["final_reward"], "total": res["total"], "solved": res["solved"],
                "final_value": res["final_value"], "display": res.get("display"),
                "no_answer_tag": not extract_answer(gen), "reasoning_chars": len(reasoning or ""),
                "prompt_tokens": meta.get("prompt_tokens"), "completion_tokens": meta.get("completion_tokens"),
                "truncated": meta.get("finish_reason") == "length"}
        if self.is_sudoku:
            traj.update(cells_wrong=res["cells_wrong"], cells_missing=res["cells_missing"])
        self.traj_jsonl.write(json.dumps(traj, ensure_ascii=False) + "\n")
        self.traj_txt.write(f"[round {round_idx:2d} {traj['mode']:7s}] puzzle {s['question']}"
                            + (f"  mapping {traj['hidden_mapping']}" if traj["hidden_mapping"] else "") + "\n"
                            + f"  answer : {' '.join(answer.split()) or '(none)'}\n"
                            + "".join(f"  exec   : {line}\n" for line in res["debug_log"])
                            + f"  reward : steps {res['step_rewards']} + final {res['final_reward']} = {res['total']}"
                            + f"  | display {res.get('display')}  | solved {res['solved']}"
                            + f"  | tokens {meta.get('completion_tokens')}{' TRUNCATED' if traj['truncated'] else ''}\n")

    def round_complete(self, round_idx):
        return all(len(s["output"]) > round_idx for s in self.samples)

    def finish_round(self, round_idx, seconds):
        """All puzzles have an attempt for round_idx: print and save the round summary."""
        outs = [s["output"][round_idx] for s in self.samples]
        stats = {
            "round": round_idx,
            "mode": "exploit" if round_idx % 2 == 1 else "explore",
            "mean_reward": float(np.mean([o["total"] for o in outs])),
            "solve_rate": float(np.mean([o["solved"] for o in outs])),
            "prompt_chars_max": max(len(o["prompt"] or "") for o in outs),
            "seconds": None if seconds is None else round(seconds, 1),
            "truncated": sum(o["finish_reason"] == "length" for o in outs),
        }
        self.summary.append(stats)
        best_so_far = np.mean([any(o["solved"] for o in s["output"][: round_idx + 1]) for s in self.samples])
        self.say(f"round {round_idx:3d} [{stats['mode']:7s}] mean reward {stats['mean_reward']:6.2f} / {self.max_reward}  "
                 f"solve {stats['solve_rate']:.1%}  solved-at-least-once {best_so_far:.1%}  "
                 f"truncated {stats['truncated']}  ({stats['seconds']}s, longest prompt {stats['prompt_chars_max']} chars)")
        self.save()

    def save(self):
        self.traj_jsonl.flush()
        self.traj_txt.flush()
        tmp = self.out_dir / "outputs.json.tmp"
        with open(tmp, "w") as f:
            json.dump([{"question": s["question"], "output": s["output"]} for s in self.samples], f, indent=1)
        tmp.replace(self.out_dir / "outputs.json")
        with open(self.out_dir / "summary.json", "w") as f:
            json.dump(self.summary, f, indent=2)
        self.last_save = time.time()

    def close(self):
        self.save()
        self.traj_jsonl.close()
        self.traj_txt.close()
        if self.summary:
            self.say(f"done. round 0 (no rewards in context yet) mean reward {self.summary[0]['mean_reward']:.2f}, "
                     f"last round {self.summary[-1]['mean_reward']:.2f}. Results in {self.out_dir}")
        self.run_log.close()


# ---------------------------------------------------------------------------
# Scheduling
# ---------------------------------------------------------------------------
def run_async(runs, concurrency, save_every=120, progress_every=600):
    """Keep `concurrency` requests in flight across all puzzles of all runs. A puzzle's next attempt is queued
    as soon as its previous one is scored; free slots go to the puzzle that is furthest behind (lowest round),
    so all runs advance together and the slow tail at the end is short. Each puzzle's history depends only on
    its own attempts, so this gives the same trajectories as running round by round."""
    import heapq
    from concurrent.futures import FIRST_COMPLETED, wait
    t_start = time.time()
    n_start = sum(r.n_done() for r in runs)
    total = sum(len(r.samples) * r.args.rounds for r in runs)
    ready, pending = [], {}
    for k, run in enumerate(runs):
        for i in range(len(run.samples)):
            nr = run.next_round(i)
            if nr < run.args.rounds:
                heapq.heappush(ready, (nr, k, i))
        # rounds completed before a resume but never summarized
        for r in range(len(run.summary), run.args.rounds):
            if not run.round_complete(r):
                break
            run.finish_round(r, None)
    round_started = {}
    last_progress = time.time()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        def fill():
            while ready and len(pending) < concurrency:
                r, k, i = heapq.heappop(ready)
                prompt = runs[k].prompt(i, r)
                round_started.setdefault((k, r), time.time())
                pending[pool.submit(runs[k].generate.one, prompt)] = (k, i, r, prompt)
        fill()
        while pending:
            finished, _ = wait(list(pending), return_when=FIRST_COMPLETED)
            for fut in finished:
                k, i, r, prompt = pending.pop(fut)
                run = runs[k]
                gen, reasoning, meta = fut.result()
                run.record(i, r, prompt, gen, reasoning, meta)
                if r + 1 < run.args.rounds:
                    heapq.heappush(ready, (r + 1, k, i))
                if len(run.summary) == r and run.round_complete(r):
                    run.finish_round(r, time.time() - round_started[(k, r)])
                elif time.time() - run.last_save > save_every:
                    run.save()
            fill()
            if time.time() - last_progress > progress_every:
                last_progress = time.time()
                done = sum(r.n_done() for r in runs)
                rate = (done - n_start) / max(1e-9, time.time() - t_start) * 60
                eta = (total - done) / rate / 60 if rate else float("nan")
                print(f"[progress {datetime.now():%H:%M}] {done}/{total} attempts, {rate:.0f}/min, "
                      f"rough ETA {eta:.1f} h | " + "  ".join(f"{r.label}:{r.n_done()}" for r in runs), flush=True)
    print(f"total time {time.time() - t_start:.0f}s", flush=True)


def main():
    args = parse_args()
    if args.resume_dir and not args.async_puzzles:
        raise SystemExit("--resume_dir needs --async_puzzles")
    run = Run(args)
    run.generate = make_generator(args, run.env)
    if args.async_puzzles:
        if not hasattr(run.generate, "one"):
            raise SystemExit("--async_puzzles needs --backend api or mock")
        run_async([run], args.concurrency)
    else:
        for round_idx in range(len(run.summary), args.rounds):
            prompts = [run.prompt(i, round_idx) for i in range(len(run.samples))]
            t0 = time.time()
            generations = run.generate(prompts)
            for i, (prompt, (gen, reasoning, meta)) in enumerate(zip(prompts, generations)):
                run.record(i, round_idx, prompt, gen, reasoning, meta)
            run.finish_round(round_idx, time.time() - t0)
    run.close()

globals_instr.exploitation_instruction = exploitation_instruction
globals_instr.exploration_instruction = exploration_instruction
globals_instr.format_instruction = format_instruction

if __name__ == "__main__":
    main()
