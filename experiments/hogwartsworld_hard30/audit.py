"""Private reference solutions. Never imported by the model runner."""

import argparse
from pathlib import Path

from experiments.hogwartsworld_hard10.audit import paths as first_ten
from experiments.hogwartsworld_hard10.audit import replay

from . import TASKS, make


def rank(labels):
    return ["rank " + x for x in labels] + ["submit"]


def paths(v):
    yield from first_ten(v)
    yield (
        [
            "read packets",
            "plant g as donor" if v else "plant b as donor",
            "plant i as mother" if v else "plant d as mother",
            "cool donor",
        ]
        + ["advance"] * (4 + 2 * v)
        + ["pollinate", "advance", "extract", "test toxicity", "wait 24 hours"]
    )
    moves = ("e8", "c3", "a4", "b6") if v else ("e5", "c2", "a1", "b7")
    yield (
        [f"move {x} {n}" for x, n in moves]
        + ["sleep " + x for x in ("abe" if v else "abd")]
        + ["dusk", "sleep a" if v else "sleep b", "dusk", "dusk", "dusk", "declare"]
    )
    yield ["read guide", "read diary", "read rescues"] + rank("hdeacbgf" if v else "fcbgahed")
    roots = ("amplifier", "pump") if v else ("controller", "cooler")
    yield [
        "read logs",
        "inspect traces",
        "repair vent",
        "simulate",
        "restart",
        "repair " + roots[0],
        "simulate",
        "repair " + roots[1],
        "simulate",
        "mark " + roots[0],
        "mark " + roots[1],
        "submit",
    ]
    steps = "rcmlcrlcrr" if v else "lcllclrcrl"
    yield [
        {"l": "take left", "m": "take middle", "r": "take right", "c": "collect"}[x] for x in steps
    ] + ["place seals"]
    for _ in range(2):
        yield (
            ["read resonance"]
            + [
                a
                for n, x in enumerate("dafbec" if v else "cdbfea", 1)
                for a in (f"give {x} to {n}", f"test {n}")
            ]
            + ["group spell"]
        )
    top = "bdh" if v else "fac"
    yield (
        ["read manual"]
        + [op + " " + x for x in top[:2] for op in ("registry", "medical", "temporal", "witness")]
        + rank(top)
    )
    cycles = (
        (("nectar", "peak", "rebirth"), ("berries", "peak", "rebirth"), ("seeds", "forest", "vitality"))
        if v
        else (
            ("seeds", "forest", "rebirth"),
            ("nectar", "forest", "rebirth"),
            ("berries", "volcano", "vitality"),
        )
    )
    yield [
        a
        for f, h, c in cycles
        for a in ("feed " + f, "home " + h, "cast " + c, "advance", "inspect ashes")
    ][:-1]
    shortest = "aed" if v else "daf"
    yield (
        ["calibrate x", "calibrate y"]
        + [f"measure {x}{n} in {c}" for x, c in zip(shortest, "xy") for n in "123"]
        + rank(shortest)
    )
    for _ in range(2):
        labels = "cfadbe" if v else "abcdef"
        yield [
            "drink " + labels[i] if isinstance(i, int) else i
            for i in (
                1,
                0,
                "enter tunnel",
                "pass guardian",
                3,
                "cross curse",
                5,
                2,
                "lift gate",
                "take relic",
                4,
                "dash back",
                "reach shore",
            )
        ]
    yield (
        ["wrap knife", "open casing", "release catch", "attach crystal", "pick lock"]
        + (["brace with glass", "apply resin"] if v else ["clamp 150"])
        + [
            "attach wire to wood",
            "ground seal",
            "inspect scale",
            "place 150" if v else "place 100",
            "place 250",
            "take artifact",
            "leave",
        ]
    )
    for _ in range(2):
        yield [
            "read tapestry",
            "read register",
            "read law",
            "read status",
            "read aliases",
            "heir k" if v else "heir l",
            "parent g" if v else "parent i",
            "branch c" if v else "branch d",
            "forgery 2" if v else "forgery 5",
            "link g c",
            "link i d",
            "submit",
        ]
    rooms = "ehgacdbf" if v else "abcdefgh"
    yield [
        f"{'absorb' if n < 0 else 'release'} {abs(n) * 10} {rooms[i]}"
        for n, i in (
            (-3, 0),
            (3, 1),
            (-2, 0),
            (2, 2),
            (-3, 3),
            (3, 4),
            (-2, 3),
            (2, 5),
            (-3, 6),
            (3, 7),
            (-2, 6),
            (1, 1),
            (1, 4),
        )
    ] + ["test stability"]
    yield [
        "install maple",
        "install birch",
        "install storm" if v else "install lunar",
        "install steel",
        "install amber" if v else "install jade",
        "cast speed",
        "cast stability",
        "test speed",
        "test turn",
        "test endurance",
        "test load",
        "test structure",
        "full course",
    ]
    for _ in range(2):
        yield (
            ["read bench", "read magic", "source c" if v else "source a", "converter c2", "prism c3"]
            + (
                ["mirror slash e3", "mirror slash c4", "mirror back b4", "magic slash a3"]
                if v
                else ["mirror back a3", "mirror back c4", "mirror slash d4", "magic back e3"]
            )
            + ["activate", "open"]
        )
    yield [
        "energy 5",
        "crystal green" if v else "crystal white",
        "rotate cw" if v else "rotate ccw",
        "rune moon" if v else "rune star",
        "activate",
        "cool",
        "crystal white" if v else "crystal red",
        "activate",
        "cool",
        "energy 1",
        "crystal blue" if v else "crystal green",
        "activate",
    ]


def audit(write=False):
    lines = [
        "# Hard 30 reviewer traces, tasks 11–30",
        "",
        (
            "Keep these reference solutions outside model prompts. "
            "Some actions rely on earlier exploration, including prior observations on the evidence tasks. "
            "For tasks 1–10 see [Hard 10](../hogwartsworld_hard10/TRACES.md)."
        ),
        "",
    ]
    for i, (name, p0, p1) in enumerate(zip(TASKS, paths(0), paths(1), strict=True), 1):
        if i > 10:
            lines += [f"## {i:02} · {name}", ""]
        for v, path in enumerate((p0, p1)):
            world = make(i, v)
            trace = list(replay(world, path))
            print(f"{i:02} {name:26} v{v} {len(trace):2} steps {world.score}/100")
            if i <= 10:
                continue
            lines += [f"### Variation {v}", "", world.goal, "", "```text"]
            for n, (a, obs, s) in enumerate(trace, 1):
                lines += [f"{n:02}> {a}", f"{obs}  [{s.reward:+d}, score {s.score}]"]
            lines += ["```", ""]
    if write:
        Path(__file__).with_name("TRACES.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-traces", action="store_true")
    audit(parser.parse_args().write_traces)
