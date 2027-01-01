"""Reversible command effects on the V5 worlds. The displayed command stays in history."""

from functools import lru_cache

from .counterintuitive import CLUES, SWAPS


def paired_labels(verb, pairs):
    return [(f"{verb} {a}", f"{verb} {b}") for a, b in pairs]


# The left and right sides are both commands. Each swap is its own inverse.
EXCHANGES = {
    **SWAPS,
    1: [("heat", "cool")],
    2: [("move to sunlight", "move to shade")],
    3: paired_labels("select", [("watch", "mirror"), ("box", "diary"), ("goblet", "ring")]),
    4: paired_labels("activate", [("fire", "water"), ("light", "shadow")]),
    5: paired_labels("administer antidote", ["ab", "cd", "ef", "gh", "ij"]),
    6: [("move east", "move west")],
    7: [("rotate clockwise", "rotate counterclockwise")],
    9: [(f"place {item} at {slot}", f"place {item} at {slot + 4}")
        for item in "sun star feather key moon flame eye leaf".split() for slot in range(1, 5)],
    11: [(f"plant {seed} as donor", f"plant {seed} as mother") for seed in "abcdefghij"],
    12: SWAPS[12] + [(f"move {plant} {base + col}", f"move {plant} {base + 5 - col}")
                     for plant in "abcde" for base in (0, 4) for col in (1, 2)],
    13: paired_labels("rank", ["ah", "bg", "cf", "de"]),
    14: SWAPS[14] + [pair for verb in ("mark", "unmark")
                     for pair in paired_labels(verb, ["aj", "bi", "ch", "dg", "ef"])],
    15: [("take left", "take right")],
    16: [(f"give {wand} to {slot}", f"give {wand} to {7-slot}")
         for wand in "abcdef" for slot in range(1, 4)],
    18: paired_labels("rank", ["ab", "cd", "ef", "gh"]),
    19: [("cast rebirth", "cast vitality")],
    20: paired_labels("rank", ["ad", "be", "cf"]),
    21: paired_labels("drink", ["ad", "be", "cf"]),
    24: [("branch c", "branch d"), ("link g c", "link g d"), ("link i c", "link i d")],
    26: [(f"absorb {amount} {room}", f"release {amount} {room}")
         for amount in (10, 20, 30) for room in "abcdefgh"],
}

HINTS = {
    **CLUES,
    1: "A temperamental cauldron can misinterpret temperature commands.",
    2: "The greenhouse glass can redirect light when you move the plant.",
    3: "The selection spell can bind a different object from the one you name.",
    4: "Some activation runes share crossed channels.",
    5: "The antidote dispenser may draw from a neighboring vial.",
    6: "The maze can distort compass directions.",
    7: "The winding mechanism may reverse the motion of the dial.",
    9: "A rotating base can shift where offerings land.",
    11: "The planting trays can redirect seeds between the two roles.",
    12: "Both the growth spells and the pot numbers can behave unexpectedly.",
    13: "The ranking quill sometimes transposes the labels on the filing board.",
    14: "The repair controls and the marking panel each have a separate wiring fault.",
    15: "The staircase can redirect a side passage as you step onto it.",
    16: "The wand distributor can route a delivery to a different recipient.",
    18: "The filing clerk sometimes transposes neighboring records when ranking them.",
    19: "The ashes can change the effect of a life-cycle spell.",
    20: "The ranking tray may file a specimen under the label opposite its own.",
    21: "The enchanted bottle rack can redirect a sip to a different bottle.",
    24: "The tapestry can redirect branch entries and family links.",
    26: "The transfer valve may reverse the requested energy flow.",
    28: "The mount can change a mirror's orientation during placement.",
}
for named, blind in ((16, 17), (21, 22), (24, 25), (28, 29)):
    if named in EXCHANGES:
        EXCHANGES[blind] = EXCHANGES[named]
    HINTS[blind] = HINTS[named]


@lru_cache(maxsize=30)
def controls(number):
    mapping = {}
    for first, second in EXCHANGES[number]:
        if first == second or first in mapping or second in mapping:
            raise ValueError(f"Overlapping V6 commands for task {number}")
        mapping[first] = second
        mapping[second] = first
    return mapping


def remap(number, command):
    if number in (28, 29):
        # The two variations use different sets of accessible cells.
        if command.startswith(("mirror ", "magic ")):
            parts = command.split()
            if len(parts) == 3 and parts[1] in ("slash", "back"):
                parts[1] = "back" if parts[1] == "slash" else "slash"
                return " ".join(parts)
        return command
    return controls(number).get(command, command)


class EnchantedControls:
    def setup(self):
        super().setup()
        commands = set(self.commands)
        missing = {remap(self.number, command) for command in commands} - commands
        if missing:
            raise ValueError(f"Unavailable V6 commands for task {self.number}: {sorted(missing)}")
        self.goal += " " + HINTS[self.number]

    def act(self, command):
        return super().act(remap(self.number, command))


@lru_cache(maxsize=None)
def enchanted_world(base):
    return type("Enchanted" + base.__name__, (EnchantedControls, base), {})
