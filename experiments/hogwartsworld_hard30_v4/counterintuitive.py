"""Opt-in paired pilot for seven variation-0 tasks, based on the V4.13 simulator."""

from . import TASKS, make as original_world

# Each mechanical swap is an involution. Swapping the reference commands back
# provides a solution with the original command budget.
SWAPS = {
    8: [("feed woodlice to demiguise", "feed berries to demiguise")],
    10: [("freeze time", "cast silence")],
    12: [(f"sleep {plant}", f"feed {plant}") for plant in "abcde"],
    14: [(f"repair {rune}", f"disable {rune}") for rune in "abcdefghij"],
    23: [("fit rubber", "fit copper"), ("fit crystal", "fit silver")],
    27: [("install maple", "install oak"), ("install reed", "install pine"),
         ("install lunar", "install ember"), ("install steel", "install brass"),
         ("install jade", "install amber")],
    30: [("energy 1", "energy 5"), ("energy 2", "energy 4")],
}

CLUES = {
    8: "The Demiguise's bowl may transmute food before it is consumed.",
    10: "The library's protective enchantments may interfere with one another.",
    12: "The Mandrakes may react unusually to sleep and feeding spells.",
    14: "The greenhouse maintenance panel may misroute repair and isolation commands.",
    23: "The knife may transmute a fitting as it enters a slot.",
    27: "The workshop may substitute a different part of the same type during installation.",
    30: "The energy dial may be calibrated in an unusual direction.",
}


def remap(number, command):
    for first, second in SWAPS[number]:
        if command == first:
            return second
        if command == second:
            return first
    return command


class EnchantedControls:
    def setup(self):
        super().setup()
        self.goal += " " + CLUES[self.number]

    def act(self, command):
        return super().act(remap(self.number, command))


def make(number, changed=True):
    if number not in SWAPS:
        raise ValueError(f"Unknown pilot task {number}")
    if not changed:
        return original_world(number)
    name = list(TASKS)[number - 1]
    cls = type("Enchanted" + TASKS[name].__name__, (EnchantedControls, TASKS[name]), {})
    return cls(number, name, 0, 15)
