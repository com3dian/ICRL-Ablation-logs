"""Run several conditions of game24_hidden_icrl.py in one process with one shared request queue.

Every puzzle of every run is its own chain of attempts. A fixed number of requests (--concurrency, e.g. the
llama-server --parallel slots) is kept in flight; whenever one finishes, the free slot goes to the puzzle that
is furthest behind across all runs. So the GPU stays busy until the very end instead of idling when the fast
runs finish first. Results are the same as running each condition on its own (each puzzle only ever sees its
own history).

For a local server only (api/mock backends). Single runs (e.g. GPT through an API) keep using
game24_hidden_icrl.py directly, unchanged.

Example (2x2 GameBox):
  python run_many.py --concurrency 8 --common "--env gamebox24_base10 --backend api \
      --base_url http://127.0.0.1:8000/v1 --model qwen4-35b-a3b --think --max_tokens 4096" \
    --run noshow_reward="" --run noshow_noreward="--no_reward" \
    --run display_reward="--display final" --run display_noreward="--display final --no_reward"
Continue interrupted runs by adding "--resume_dir <output dir>" to a run's arguments.
"""
import argparse
import shlex

import game24_hidden_icrl as icrl


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--concurrency", type=int, required=True, help="requests in flight across all runs")
    p.add_argument("--common", default="", help="arguments shared by all runs (game24_hidden_icrl.py flags)")
    p.add_argument("--run", action="append", required=True, metavar='NAME="ARGS"',
                   help="one condition: a label and its extra game24_hidden_icrl.py flags; repeat per run")
    a = p.parse_args()

    runs = []
    for spec in a.run:
        name, _, extra = spec.partition("=")
        args = icrl.parse_args(shlex.split(a.common) + shlex.split(extra) + ["--async_puzzles"])
        if args.backend not in ("api", "mock"):
            raise SystemExit("run_many.py is for api/mock backends")
        run = icrl.Run(args, label=name)
        run.generate = icrl.make_generator(args, run.env)
        runs.append(run)
    print(f"{len(runs)} runs, {sum(len(r.samples) for r in runs)} puzzle chains, concurrency {a.concurrency}",
          flush=True)
    try:
        icrl.run_async(runs, a.concurrency)
    finally:
        for run in runs:
            run.close()


if __name__ == "__main__":
    main()
