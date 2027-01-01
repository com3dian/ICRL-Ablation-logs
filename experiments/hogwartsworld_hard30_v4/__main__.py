"""Interactive offline prompt for inspecting an individual scene."""

import argparse

from . import CURRENT_POLICY, V5_POLICY, make


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=int, choices=range(1, 31))
    parser.add_argument("--variation", type=int, default=0)
    parser.add_argument("--limit", type=int, default=15)
    versions = parser.add_mutually_exclusive_group()
    versions.add_argument("--hogwarts-v5", action="store_true")
    versions.add_argument("--hogwarts-v6", action="store_true")
    args = parser.parse_args()
    policy = V5_POLICY if args.hogwarts_v5 or args.hogwarts_v6 else CURRENT_POLICY
    scene = make(args.task, args.variation, args.limit, policy=policy, enchanted=args.hogwarts_v6)
    print(scene.reset())
    while not scene.finished:
        try:
            action = input("> ")
        except EOFError:
            return
        obs, state = scene.step(action)
        print(obs, state)


if __name__ == "__main__":
    main()
