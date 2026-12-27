"""Offline-only witnesses and exhaustive constraint checks. Never imported by the runner."""

from itertools import permutations

from . import TASKS, make


def paths(v):
    mix = ["dragon blood", "unicorn hair"] if v else ["flobberworm mucus", "silver dust"]
    yield [
        "read potion textbook",
        "read herbology notes",
        "read safety manual",
        "add moonstone",
        *("add " + x for x in mix),
        "heat",
        "cool",
        "add phoenix feather",
        "brew potion",
        "apply potion to apple",
        "wait 10 minutes",
        "cancel invisibility",
    ]
    day = ["wait one day"]
    yield (
        ["read herbology book"]
        + ([] if v else ["water plant"])
        + day * 2
        + ["repot plant", "move to sunlight", "add fertilizer", "water plant"]
        + day * 2
        + ["move to shade"]
        + day
        + ["inspect leaves", "inspect roots", "harvest mandrake"]
    )
    targets = ("goblet", "crown", "watch") if v else ("box", "watch", "locket")
    yield ["select " + x for x in targets] + ["destroy together"]
    runes = ["fire", "water", "earth", "wind", "light", "shadow"]
    yield [
        ("inspect door" if i == "6" else "activate " + runes[int(i)])
        for i in ("04261534" if v else "01201261561")
    ] + ["open door"]
    yield (
        [
            "read poison encyclopedia",
            "read antidote handbook",
            "perform aura test",
            "perform crystal test",
        ]
        + ["administer antidote " + x for x in ("bjh" if v else "adg")]
        + ["wait 10 minutes"] * 3
        + ["check vital signs", "discharge student"]
    )
    east, west = ("move west", "move east") if v else ("move east", "move west")
    yield [
        east,
        east,
        "pick up red",
        east,
        "move south",
        "pick up blue",
        east,
        east,
        east,
        "move south",
        "pick up green",
        west,
        "move south",
        "touch cup",
    ]
    yield (
        ["read manual", "replace core", "repair hourglass"]
        + ["rotate clockwise" if v else "rotate counterclockwise"] * 3
        + [
            "reverse inner ring",
            "set anchor",
            "replace crystal",
            "activate device",
            "test device",
            "return watch",
            "inspect watch",
            "submit device",
        ]
    )
    am, pm = ("dragonfly", "woodlice") if v else ("woodlice", "dragonfly")
    yield [
        f"feed {am} to bowtruckle",
        "feed meat to hippogriff",
        "feed mushroom to niffler",
        "feed berries to mooncalf",
        "feed woodlice to demiguise",
        "advance to evening",
        f"feed {pm} to bowtruckle",
        "feed meat to hippogriff",
        "feed apple to niffler",
        "feed moonflower to mooncalf",
        "feed berries to demiguise",
        "advance to night",
    ]
    order = (
        "key eye sun leaf feather star moon flame" if v else "sun star feather key moon flame eye leaf"
    )
    yield (
        ["read tablet " + x for x in "abcde"]
        + [f"place {x} at {i}" for i, x in enumerate(order.split(), 1)]
        + ["activate circle"]
    )
    yield (
        (["distract cat"] if v else [])
        + ["move to hallway", "move to east", "move to reading", "move to gate"]
        + ([] if v else ["freeze time"])
        + ["unlock gate", "move to archive"]
        + (["freeze time"] if v else [])
        + [
            "take manuscript",
            "cast silence",
            "move to gate",
            "move to reading",
            "move to east",
            "move to hallway",
            "move to entrance",
        ]
    )


def replay(world, path):
    world.reset()
    for i, action in enumerate(path, 1):
        if world.finished or action not in world.commands:
            raise AssertionError((world.number, world.v, i, action))
        obs, state = world.step(action)
        yield action, obs, state
    if not world.success or world.score != 100 or world.steps > 15:
        raise AssertionError((world.number, world.v, obs, state))


def lock_distance(world, monotone=False):
    queue = [(world.state, 0)]
    seen = {world.state}
    for state, depth in queue:
        if not state[0]:
            return depth + 1  # open door
        for i in range(-1, 6):
            nxt = world.transition(state, i)
            if monotone and nxt[0].bit_count() > state[0].bit_count():
                continue
            if nxt not in seen:
                queue.append((nxt, depth + 1))
                seen.add(nxt)


def ritual_solutions(world):
    for order in permutations(world.names):
        positions = dict(zip(order, range(1, 9)))
        counts = [sum(check(positions) for _, check in group) for group in world.tablets.values()]
        if sorted(counts) == [0, 3, 3, 3, 3]:
            yield order


def main():
    for v in range(2):
        for name, path in zip(TASKS, paths(v), strict=True):
            world = make(name, v)
            trace = list(replay(world, path))
            print(f"{v} {name:24} {len(trace):2} steps  {world.score}/100")
        lock = make(4, v)
        if not 8 <= lock_distance(lock) <= 12 or lock_distance(lock, True) is not None:
            raise AssertionError("Lock difficulty changed")
        circle = make(9, v)
        if list(ritual_solutions(circle)) != [circle.order]:
            raise AssertionError("Ambiguous ritual")


if __name__ == "__main__":
    main()
