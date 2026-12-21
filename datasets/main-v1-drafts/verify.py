"""Independent recomputation of the answers of the math, logic and spatial items.

Run from anywhere:  python datasets/main-v1-drafts/verify.py

Every checker re-encodes the constraints as written in the English prompt and solves them by
brute force or exact arithmetic. It asserts that the solution is unique and compares it with the
stored answer. For multiple-choice items the checker decides which of the four English choices
is true (each choice is tagged with a keyword that must appear in the stored choice text), asserts
that exactly one is true, and compares its label with the stored label. Of the linguistic and
commonsense items only those that are pure calculation or enumeration have a checker
(optional); the others are justified in README.md.

Exit status is non-zero if any item fails or if a math/logic/spatial item has no checker.
"""

from __future__ import annotations

import itertools as it
import json
import math
import sys
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_items() -> dict[str, dict]:
    items = {}
    for line in (HERE / "items.jsonl").read_text("utf-8").splitlines():
        item = json.loads(line)
        items[item["id"]] = item
    return items


CHECKERS: dict[str, Callable[[dict], None]] = {}


def check(item_id: str) -> Callable[[Callable[[dict], None]], Callable[[dict], None]]:
    def register(fn: Callable[[dict], None]) -> Callable[[dict], None]:
        CHECKERS[item_id] = fn
        return fn

    return register


def fail(message: str) -> None:
    raise AssertionError(message)


def expect_int(item: dict, solutions: set[int]) -> None:
    """The brute force must find exactly one value and it must equal the stored integer."""
    if len(solutions) != 1:
        fail(f"expected exactly one solution, found {sorted(solutions)}")
    (value,) = solutions
    stored = item["answer"]["value"]
    if item["answer"]["type"] != "integer" or stored != value:
        fail(f"computed {value}, stored {stored!r}")


def expect_choice(item: dict, tagged: list[tuple[str, bool]]) -> None:
    """tagged[i] = (keyword in the English text of choice i, whether choice i is true)."""
    labels = list(item["choices"]["en"])
    if len(tagged) != len(labels):
        fail("number of tagged choices differs from the stored choices")
    for label, (keyword, _) in zip(labels, tagged, strict=True):
        text = item["choices"]["en"][label].lower()
        if keyword.lower() not in text:
            fail(f"choice {label} {text!r} does not contain keyword {keyword!r}")
    true_labels = [label for label, (_, ok) in zip(labels, tagged, strict=True) if ok]
    if len(true_labels) != 1:
        fail(f"{len(true_labels)} choices are true: {true_labels}")
    if item["answer"]["type"] != "multiple_choice" or item["answer"]["value"] != true_labels[0]:
        fail(f"computed {true_labels[0]}, stored {item['answer']['value']!r}")
    for lang, per_lang in item["choices"].items():
        if list(per_lang) != labels:
            fail(f"choice labels of {lang} differ from the English ones")


# ----------------------------------------------------------------------------- math


@check("math-main-0001")
def _(item: dict) -> None:
    expect_int(item, {4 * 25 + (6 - 4) * 18})


@check("math-main-0002")
def _(item: dict) -> None:
    on_board = 38 - 9 + 15
    assert on_board % 2 == 0
    expect_int(item, {on_board - on_board // 2})


@check("math-main-0003")
def _(item: dict) -> None:
    balls = ["r"] * 3 + ["b"] * 2 + ["g"] * 5
    pairs = list(it.permutations(range(len(balls)), 2))
    same = sum(1 for i, j in pairs if balls[i] == balls[j])
    probability = Fraction(same, len(pairs))
    if item["answer"]["type"] != "fraction" or Fraction(item["answer"]["value"]) != probability:
        fail(f"computed {probability}, stored {item['answer']['value']!r}")
    if probability != Fraction(14, 45):
        fail("not 14/45")


@check("math-main-0004")
def _(item: dict) -> None:
    expect_int(item, {x for x in range(-2000, 2001) if (x + 7) * 3 == x * 5 - 5})


@check("math-main-0005")
def _(item: dict) -> None:
    expect_int(item, {sum(1 for n in range(1, 101) if (n % 3 == 0) != (n % 5 == 0))})


@check("math-main-0006")
def _(item: dict) -> None:
    # Positions in km from P, time in minutes from Dan's start; Eli starts at minute 60.
    meetings = set()
    for minute in range(0, 24 * 60 + 1):
        dan = Fraction(4 * minute, 60)
        eli = 34 - Fraction(6 * max(minute - 60, 0), 60)
        if minute >= 60 and dan == eli:
            meetings.add(int(dan))
    expect_int(item, meetings)


@check("math-main-0007")
def _(item: dict) -> None:
    solutions = set()
    for start in range(1, 2001):
        water = Fraction(start)
        water -= water / 3
        water -= water / 4
        water -= 20
        water += 10
        if water == Fraction(start, 3):
            solutions.add(start)
    expect_int(item, solutions)


@check("math-main-0008")
def _(item: dict) -> None:
    count = 0
    for second in range(1, 121):
        flashing = sum(second % period == 0 for period in (4, 6, 10))
        count += flashing == 2
    expect_int(item, {count})


@check("math-main-0009")
def _(item: dict) -> None:
    solutions = set()
    for ari in range(0, 91):
        for ben in range(0, 91 - ari):
            cam = 90 - ari - ben
            ari2, ben2 = ari - 5, ben + 5
            if ari2 < 0 or ben2 % 2:
                continue
            ben3, cam3 = ben2 // 2, cam + ben2 // 2
            if ben3 == 20 and ari2 == cam3:
                solutions.add(ari)
    expect_int(item, solutions)


@check("math-main-0010")
def _(item: dict) -> None:
    combos = {
        (ones, twos, fives)
        for ones in range(1, 21)
        for twos in range(1, 11)
        for fives in range(1, 5)
        if ones + 2 * twos + 5 * fives == 20
    }
    expect_int(item, {len(combos)})


# ----------------------------------------------------------------------------- logic


@check("logic-main-0001")
def _(item: dict) -> None:
    # Box 7: in the cupboard, locked. Attributes: red, blue.
    models = [
        (red, blue)
        for red, blue in it.product([True, False], repeat=2)
        if (red or blue) and not red  # every box is red or blue; a red box is not locked, box 7 is
    ]
    assert models == [(False, True)]

    def always(predicate: Callable[[bool, bool], bool]) -> bool:
        return all(predicate(red, blue) for red, blue in models)

    expect_choice(
        item,
        [
            ("both red and blue", always(lambda r, b: r and b)),
            ("is red", always(lambda r, b: r)),
            ("neither", always(lambda r, b: not r and not b)),
            ("is blue", always(lambda r, b: b)),
        ],
    )


@check("logic-main-0002")
def _(item: dict) -> None:
    people = ["Ari", "Ben", "Cam", "Dan"]
    answers = set()
    orders = 0
    for ranks in it.permutations(range(4)):  # larger = taller
        h = dict(zip(people, ranks, strict=True))
        if h["Ari"] > h["Ben"] and h["Cam"] < h["Ben"] and h["Dan"] > h["Ari"]:
            orders += 1
            answers.add(sum(h[p] > h["Ben"] for p in people))
    assert orders == 1
    expect_int(item, answers)


@check("logic-main-0003")
def _(item: dict) -> None:
    states = [
        (p, q, r)
        for p, q, r in it.product([True, False], repeat=3)
        if (not p or not q) and (q or r) and (not r or p) and not p
    ]
    assert states == [(False, True, False)]

    def always(predicate: Callable[[bool, bool, bool], bool]) -> bool:
        return all(predicate(*s) for s in states)

    expect_choice(
        item,
        [
            ("both q and r", always(lambda p, q, r: q and r)),
            ("only r", always(lambda p, q, r: r and not q)),
            ("only q", always(lambda p, q, r: q and not r)),
            ("neither", always(lambda p, q, r: not q and not r)),
        ],
    )


@check("logic-main-0004")
def _(item: dict) -> None:
    counts = set()
    models = 0
    for s1, s2, s3, s4 in it.product([True, False], repeat=4):
        ok = (
            s1 == (s2 != s3)  # exactly one of S2, S3 is true
            and s2 == (not s4)
            and s3 == (s1 and s2)
            and s4 == ((not s1) or (not s2))
        )
        if ok:
            models += 1
            counts.add(sum([s1, s2, s3, s4]))
    assert models == 1
    expect_int(item, counts)


@check("logic-main-0005")
def _(item: dict) -> None:
    days = ["Monday", "Tuesday", "Wednesday", "Thursday"]
    solutions = []
    for order in it.permutations(range(4)):
        d = dict(zip(["Ari", "Ben", "Cam", "Dan"], order, strict=True))
        if d["Ari"] != 0 and d["Ben"] < d["Cam"] and d["Dan"] == d["Ari"] + 1 and d["Cam"] != 3:
            solutions.append(d)
    assert len(solutions) == 1
    cam = solutions[0]["Cam"]
    expect_choice(item, [(day, i == cam) for i, day in enumerate(days)])


@check("logic-main-0006")
def _(item: dict) -> None:
    solutions = set()
    for both in range(0, 15):
        soccer_only, basketball_only = 18 - both, 14 - both
        if (
            soccer_only >= 0
            and basketball_only >= 0
            and soccer_only + basketball_only + both + 6 == 30
        ):
            solutions.add(both)
    expect_int(item, solutions)


@check("logic-main-0007")
def _(item: dict) -> None:
    people = ["Ari", "Ben", "Cam", "Dan"]
    pets = ["cat", "dog", "bird", "fish"]
    cam_floors = set()
    models = 0
    for floors in it.permutations(range(1, 5)):
        floor = dict(zip(people, floors, strict=True))
        for kinds in it.permutations(pets):
            pet = dict(zip(people, kinds, strict=True))
            owner = {v: k for k, v in pet.items()}
            if (
                floor["Ben"] == floor["Cam"] + 1
                and floor["Ari"] != 4
                and pet["Dan"] == "fish"
                and floor[owner["cat"]] > floor[owner["fish"]]
                and floor[owner["dog"]] + 1 == floor[owner["bird"]]
                and pet["Cam"] != "dog"
            ):
                models += 1
                cam_floors.add(floor["Cam"])
    assert models == 1
    expect_int(item, cam_floors)


@check("logic-main-0008")
def _(item: dict) -> None:
    counts = set()
    models = 0
    for ari, ben, cam in it.product([True, False], repeat=3):  # True = truth-teller
        says_ari = not ben  # "Ben is a liar"
        says_ben = ben == cam  # "Cam and I are the same kind"
        says_cam = ari  # "Ari is a truth-teller"
        if ari == says_ari and ben == says_ben and cam == says_cam:
            models += 1
            counts.add(sum([ari, ben, cam]))
    assert models == 1
    expect_int(item, counts)


@check("logic-main-0009")
def _(item: dict) -> None:
    people = ["Ari", "Ben", "Cam", "Dan", "Eli", "Fay"]
    teams = 0
    for team in it.combinations(people, 3):
        t = set(team)
        if (
            not {"Ari", "Ben"} <= t
            and ("Cam" not in t or "Dan" in t)
            and ({"Eli", "Fay"} & t)
            and not {"Dan", "Fay"} <= t
        ):
            teams += 1
    expect_int(item, {teams})


@check("logic-main-0010")
def _(item: dict) -> None:
    labels = [
        lambda prize: prize != 1,
        lambda prize: prize != 3,
        lambda prize: prize in (2, 3),
        lambda prize: prize in (2, 4),
    ]
    solutions = {prize for prize in range(1, 5) if sum(label(prize) for label in labels) == 2}
    expect_int(item, solutions)


# ----------------------------------------------------------------------------- spatial

STEP = {"N": (0, 1), "E": (1, 0), "S": (0, -1), "W": (-1, 0)}


@check("spatial-main-0001")
def _(item: dict) -> None:
    ben = (0, 3)
    cam = (ben[0] + 3, ben[1])
    ns = "North" if cam[1] > 0 else "South"
    ew = "east" if cam[0] > 0 else "west"
    expected = ns + ew
    expect_choice(
        item,
        [
            (name, name.lower() == expected.lower())
            for name in ["Northeast", "Northwest", "Southeast", "Southwest"]
        ],
    )


@check("spatial-main-0002")
def _(item: dict) -> None:
    n = 9
    ari = 4  # 4th from the front
    ben = n - 3 + 1  # 3rd from the back
    assert ari < ben
    expect_int(item, {ben - ari - 1})


@check("spatial-main-0003")
def _(item: dict) -> None:
    compass = ["North", "East", "South", "West"]  # clockwise order seen from above
    heading = 0
    for turn in (+90, +180, -90):
        heading = (heading + turn // 90) % 4
    expect_choice(
        item, [(name, name == compass[heading]) for name in ["East", "West", "North", "South"]]
    )


@check("spatial-main-0004")
def _(item: dict) -> None:
    people = ["Ari", "Ben", "Cam", "Dan", "Eli"]
    solutions = []
    for order in it.permutations(range(1, 6)):  # 1 = westernmost
        p = dict(zip(people, order, strict=True))
        if (
            p["Ari"] < p["Ben"]
            and p["Cam"] == p["Dan"] + 1
            and p["Eli"] == 5
            and p["Dan"] < p["Ari"]
        ):
            solutions.append(p)
    assert len(solutions) == 1
    p = solutions[0]

    def between(x: str, a: str, b: str) -> bool:
        return min(p[a], p[b]) < p[x] < max(p[a], p[b])

    expect_choice(
        item,
        [
            ("ben's house is next to cam's", abs(p["Ben"] - p["Cam"]) == 1),
            ("ari's house is between cam's house and ben's", between("Ari", "Cam", "Ben")),
            ("dan's house is next to eli's", abs(p["Dan"] - p["Eli"]) == 1),
            ("eli's house is between ari's house and ben's", between("Eli", "Ari", "Ben")),
        ],
    )


@check("spatial-main-0005")
def _(item: dict) -> None:
    ari = (0, 0)
    ben = (6, -2)
    cam = (ben[0] - 3, ben[1] + 5)
    # Breadth-first search on the street grid inside a bounding box.
    frontier = {ari}
    seen = {ari}
    steps = 0
    while cam not in seen:
        frontier = {
            (x + dx, y + dy)
            for x, y in frontier
            for dx, dy in STEP.values()
            if -10 <= x + dx <= 20 and -10 <= y + dy <= 20
        } - seen
        seen |= frontier
        steps += 1
    expect_int(item, {steps})


@check("spatial-main-0006")
def _(item: dict) -> None:
    boxes = "PQRST"
    answers = set()
    models = 0
    for order in it.permutations(range(1, 6)):  # 1 = bottom
        h = dict(zip(boxes, order, strict=True))
        if h["R"] == h["S"] + 1 and h["P"] > h["R"] and h["T"] + 1 == h["Q"] and h["T"] < h["S"]:
            models += 1
            answers.add(sum(h[b] > h["Q"] for b in boxes))
    assert models == 1
    expect_int(item, answers)


@check("spatial-main-0007")
def _(item: dict) -> None:
    heading = "N"
    clockwise = "NESW"
    x = y = 0
    legs = [(None, 1), ("R", 2), ("L", 6), ("L", 7), ("R", 5)]
    for turn, metres in legs:
        if turn == "R":
            heading = clockwise[(clockwise.index(heading) + 1) % 4]
        elif turn == "L":
            heading = clockwise[(clockwise.index(heading) - 1) % 4]
        dx, dy = STEP[heading]
        x, y = x + dx * metres, y + dy * metres
    distance = math.isqrt(x * x + y * y)
    assert distance * distance == x * x + y * y
    expect_int(item, {distance})


@check("spatial-main-0008")
def _(item: dict) -> None:
    cells = [(r, c) for r in (1, 2, 3) for c in (1, 2, 3)]
    found = []
    for w, x, y, z in it.permutations(cells, 4):
        if (
            y == (x[0] + 1, x[1])  # Y directly south of X
            and z[0] == y[0]
            and z[1] > y[1]  # Z same row as Y, east of Y
            and w[1] == z[1]  # W same column as Z
            and w[0] > y[0]  # W in a row south of Y's row
            and z[1] != 3  # Z not in column 3
        ):
            found.append(w)
    assert len(found) == 1
    (w,) = found
    expect_choice(
        item,
        [
            ("row 3, column 3", w == (3, 3)),
            ("row 3, column 1", w == (3, 1)),
            ("row 3, column 2", w == (3, 2)),
            ("row 2, column 3", w == (2, 3)),
        ],
    )


@check("spatial-main-0009")
def _(item: dict) -> None:
    seats = 8  # seat numbers increase clockwise
    ari = 0
    ben = (ari + seats // 2) % seats
    cam = (ari + 2) % seats
    dan = (cam + seats // 2) % seats
    eli = (ben - 1) % seats  # right next to Ben, on the counterclockwise side
    expect_int(item, {(eli - dan) % seats})


def roll(faces: dict[str, str], direction: str) -> dict[str, str]:
    """Tip a cube over onto the face that points toward `direction` (3D rotation by vectors)."""
    vectors = {
        "T": (0, 0, 1),
        "B": (0, 0, -1),
        "N": (0, 1, 0),
        "S": (0, -1, 0),
        "E": (1, 0, 0),
        "W": (-1, 0, 0),
    }
    names = {v: k for k, v in vectors.items()}
    dx, dy, _ = vectors[direction]

    def rotate(v: tuple[int, int, int]) -> tuple[int, int, int]:
        # Rotation by 90 degrees about the horizontal axis perpendicular to `direction`,
        # taking the top (0,0,1) to `direction` and `direction` to the bottom (0,0,-1).
        x, y, z = v
        along = x * dx + y * dy  # component along the rolling direction
        across = (x - along * dx, y - along * dy)
        return (across[0] + z * dx, across[1] + z * dy, -along)

    new = {}
    for name, colour in faces.items():
        new[names[rotate(vectors[name])]] = colour
    return new


@check("spatial-main-0010")
def _(item: dict) -> None:
    faces = {"T": "Red", "B": "Green", "N": "Blue", "S": "Yellow", "E": "White", "W": "Black"}
    for direction in "ENWS":
        faces = roll(faces, direction)
    assert sorted(faces.values()) == sorted(["Red", "Green", "Blue", "Yellow", "White", "Black"])
    expect_choice(item, [(name, faces["T"] == name) for name in ["Black", "White", "Red", "Green"]])


# ------------------------------------------------- optional checkers (linguistic, commonsense)


@check("linguistic-main-0007")
def _(item: dict) -> None:
    # Cells: (both, only French, only German, neither) summing to 12; French and German > 6.
    scenarios = [
        (both, fr, de, 12 - both - fr - de)
        for both in range(13)
        for fr in range(13)
        for de in range(13)
        if both + fr + de <= 12 and both + fr > 6 and both + de > 6
    ]
    assert scenarios

    def always(predicate: Callable[[int, int], bool]) -> bool:
        return all(predicate(both, neither) for both, _, _, neither in scenarios)

    expect_choice(
        item,
        [
            ("at most one", always(lambda both, neither: both <= 1)),
            ("at least two", always(lambda both, neither: both >= 2)),
            ("at least four", always(lambda both, neither: both >= 4)),
            ("neither", always(lambda both, neither: neither >= 1)),
        ],
    )


@check("linguistic-main-0010")
def _(item: dict) -> None:
    def fee(age: int, student: bool) -> int:
        if age < 7 or age > 64:
            return 0
        return 6 if student else 10

    guests = [(7, False), (64, True), (65, False), (6, True), (30, True)]
    expect_int(item, {sum(fee(age, student) for age, student in guests)})


@check("commonsense-main-0005")
def _(item: dict) -> None:
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    today = days.index("Thursday")
    first = today + 10
    last = first + 8 - 1  # both end days are included in the 8 days
    expected = days[last % 7]
    expect_choice(item, [(d, d == expected) for d in ["Friday", "Saturday", "Sunday", "Monday"]])


def finish_time(order: str, start: int = 15 * 60) -> list[tuple[str, int]] | None:
    walk = {
        frozenset("HB"): 20,
        frozenset("HK"): 10,
        frozenset("HP"): 15,
        frozenset("BK"): 20,
        frozenset("BP"): 5,
        frozenset("KP"): 15,
    }
    closing = {"B": 15 * 60 + 35, "K": 16 * 60 + 20, "P": 16 * 60 + 20}
    now, here, log = start, "H", []
    for place in order:
        now += walk[frozenset(here + place)] + 10
        if now > closing[place]:
            return None
        log.append((place, now))
        here = place
    return log


@check("commonsense-main-0007")
def _(item: dict) -> None:
    names = {"bank": "B", "bakery": "K", "post office": "P"}
    options = [
        ("bank, bakery, post office", "BKP"),
        ("bakery, bank, post office", "KBP"),
        ("post office, bank, bakery", "PBK"),
        ("bank, post office, bakery", "BPK"),
    ]
    assert all("".join(names[w.strip()] for w in text.split(",")) == code for text, code in options)
    feasible_all = ["".join(o) for o in it.permutations("BKP") if finish_time("".join(o))]
    assert feasible_all == ["BPK"], feasible_all
    expect_choice(item, [(text, finish_time(code) is not None) for text, code in options])


@check("commonsense-main-0008")
def _(item: dict) -> None:
    people = ["Ari", "Ben", "Cam", "Dan", "Eli", "Fay", "Gus"]

    def valid(car1: set[str]) -> bool:
        car2 = set(people) - car1
        if len(car1) != 4 or len(car2) != 3:
            return False
        if len(car1 & {"Ari", "Ben"}) != 1 or len(car2 & {"Ari", "Ben"}) != 1:
            return False

        def together(a: str, b: str) -> bool:
            return (a in car1) == (b in car1)

        return (
            not together("Cam", "Dan")
            and together("Eli", "Fay")
            and not together("Gus", "Ben")
            and together("Dan", "Ari")
        )

    assert sum(valid(set(c)) for c in it.combinations(people, 4)) == 1
    options = [
        {"Ari", "Dan", "Eli", "Fay"},
        {"Ben", "Cam", "Eli", "Fay"},
        {"Ben", "Dan", "Eli", "Fay"},
        {"Ben", "Cam", "Eli", "Gus"},
    ]
    for text, members in zip(item["choices"]["en"].values(), options, strict=True):
        car1 = text.split(";")[0].split(":")[1]
        assert {n.strip() for n in car1.split(",")} == members, text
    expect_choice(
        item,
        [(f"car 1: {', '.join(sorted(o, key=people.index)).lower()}", valid(o)) for o in options],
    )


@check("commonsense-main-0009")
def _(item: dict) -> None:
    wash, dry = [30, 40, 20], [50, 20, 40]
    best = None
    for wash_order in it.permutations(range(3)):
        done = {}
        clock = 0
        for load in wash_order:
            clock += wash[load]
            done[load] = clock
        for dry_order in it.permutations(range(3)):
            dryer_free = 0
            for load in dry_order:
                dryer_free = max(dryer_free, done[load]) + dry[load]
            best = dryer_free if best is None else min(best, dryer_free)
    assert best is not None
    expect_int(item, {best})


@check("commonsense-main-0010")
def _(item: dict) -> None:
    offset = {"Ari": 2, "Ben": 0, "Cam": -1}  # clock of that place minus Ben's clock, in hours
    minutes = 0
    for minute in range(0, 24 * 60):  # Ben's clock, one-minute steps
        at_work = True
        for hours in offset.values():
            local = (minute + hours * 60) % (24 * 60)
            working = 9 * 60 <= local < 17 * 60 and not 12 * 60 <= local < 13 * 60
            at_work = at_work and working
        minutes += at_work
    assert minutes % 60 == 0
    expect_int(item, {minutes // 60})


# ----------------------------------------------------------------------------- driver

CHECKED_CATEGORIES = {"math", "logic", "spatial"}


def main() -> int:
    items = load_items()
    failures = 0
    total = 0
    for item_id, item in items.items():
        checker = CHECKERS.get(item_id)
        if checker is None:
            if item["category"] in CHECKED_CATEGORIES:
                print(f"FAIL {item_id}: no checker")
                failures += 1
                total += 1
            continue
        total += 1
        try:
            checker(item)
        except AssertionError as exc:
            print(f"FAIL {item_id}: {exc}")
            failures += 1
        else:
            print(f"PASS {item_id}")
    for item_id in sorted(set(CHECKERS) - set(items)):
        print(f"FAIL {item_id}: checker without item")
        failures += 1
    print(f"{total - failures} of {total} checked items passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
