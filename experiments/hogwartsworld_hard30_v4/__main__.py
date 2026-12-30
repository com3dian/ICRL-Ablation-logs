"""Interactive offline prompt for inspecting an individual scene."""

import argparse

from . import make


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=int, choices=range(1, 31))
    parser.add_argument("--variation", type=int, default=0)
    parser.add_argument("--limit", type=int, default=15)
    args = parser.parse_args()
    scene = make(args.task, args.variation, args.limit)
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
