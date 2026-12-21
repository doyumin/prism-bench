"""Independent recomputation of the answers of the candidate items (prism-main-v1-candidates).

Run from anywhere:  python datasets/main-v1-candidates/verify.py

Every checker re-encodes the conditions as written in the English prompt and solves them by
exhaustive search, exact simulation or exact arithmetic. It asserts that the solution is unique
and equals the stored answer. For multiple-choice items the checker decides which of the four
English choices is true (each choice is tagged with a keyword that must appear in the stored
choice text), asserts that exactly one is true, and compares its label with the stored label.
All 30 items have a checker. The linguistic and commonsense items also carry a one-line proof in
RATIONALE below (written by an AI, not yet checked by a human).

Exit status is non-zero if any item fails, if a math/logic/spatial item has no checker, or if a
linguistic/commonsense item has neither a checker nor a RATIONALE line.
"""

from __future__ import annotations

import itertools as it
import json
import math
import re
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
    """The search must find exactly one value and it must equal the stored integer."""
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


def prompt_has(item: dict, *fragments: str) -> None:
    """Guard: the English prompt still contains the numbers and phrases the checker encodes."""
    text = item["prompts"]["en"]
    for fragment in fragments:
        if fragment not in text:
            fail(f"English prompt does not contain {fragment!r}; checker is out of date")


# ----------------------------------------------------------------------------- math


@check("math-main-0011")
def _(item: dict) -> None:
    prompt_has(item, "add up to 12", "even")
    found = set()
    for n in range(100, 1000):
        digits = [int(c) for c in str(n)]
        if len(set(digits)) == 3 and 0 not in digits and sum(digits) == 12 and n % 2 == 0:
            found.add(n)
    expect_int(item, {len(found)})


@check("math-main-0012")
def _(item: dict) -> None:
    prompt_has(item, "day 1", "every 4th", "day 3", "every 6th", "day 2", "every 5th", "1 to 60")

    def works(first: int, step: int, day: int) -> bool:
        return day >= first and (day - first) % step == 0

    count = 0
    for day in range(1, 61):
        workers = [works(1, 4, day), works(3, 6, day), works(2, 5, day)]
        count += sum(workers) == 1
    expect_int(item, {count})


@check("math-main-0013")
def _(item: dict) -> None:
    prompt_has(item, "current ages is 50", "twice")
    ages = set()
    for cam in range(1, 100):
        for dan in range(1, 100):
            if not (cam > dan and cam + dan == 50):
                continue
            for years_ago in range(1, dan):  # Dan must already have been born
                cam_then, dan_then = cam - years_ago, dan - years_ago
                if cam_then == dan and cam_then == 2 * dan_then:
                    ages.add(cam)
    expect_int(item, ages)


def pour(state: list[int], src: int, dst: int, cap: tuple[int, ...]) -> None:
    amount = min(state[src], cap[dst] - state[dst])
    state[src] -= amount
    state[dst] += amount


@check("math-main-0014")
def _(item: dict) -> None:
    prompt_has(item, "9, 7 and 4 liters", "eight times")
    cap = (9, 7, 4)
    state = [9, 0, 0]
    steps = "AB AC BA CB AC CB AC BC".split()
    assert len(steps) == 8
    for step in steps:
        pour(state, "ABC".index(step[0]), "ABC".index(step[1]), cap)
    expect_int(item, {state[1]})


@check("math-main-0015")
def _(item: dict) -> None:
    prompt_has(item, "1 to 150", "digit 1")
    written = "".join(str(n) for n in range(1, 151))
    expect_int(item, {written.count("1")})


@check("math-main-0016")
def _(item: dict) -> None:
    prompt_has(item, "400 m", "3 m/s", "100 seconds", "5 m/s", "From second 100", "1250")
    # Positions in metres along the track, times in seconds; scan every half second (exact).
    meetings = set()
    for half in range(2 * 100, 2 * 1250 + 1):
        t = Fraction(half, 2)
        ben = 3 * t
        ari = 5 * (t - 100)
        if (ari - ben) % 400 == 0:
            meetings.add(t)
    assert all((t - 250) % 200 == 0 for t in meetings), sorted(meetings)
    expect_int(item, {len(meetings)})


# ----------------------------------------------------------------------------- logic


@check("logic-main-0011")
def _(item: dict) -> None:
    prompt_has(item, "Exactly one of Ben and Cam", "same kind", "Dan is a truth-teller, or Ari")

    def solve(cam_or_exclusive: bool) -> list[tuple[bool, ...]]:
        found = []
        for ari, ben, cam, dan in it.product([True, False], repeat=4):  # True = truth-teller
            says_ari = (not ben) != (not cam)  # exactly one of Ben and Cam is a liar
            says_ben = ari == dan
            if cam_or_exclusive:
                says_cam = dan != (not ari)
            else:
                says_cam = dan or (not ari)
            says_dan = (not cam) and ben
            if ari == says_ari and ben == says_ben and cam == says_cam and dan == says_dan:
                found.append((ari, ben, cam, dan))
        return found

    inclusive, exclusive = solve(False), solve(True)
    assert inclusive == exclusive, "the answer depends on how 'or' is read"
    assert len(inclusive) == 1
    expect_int(item, {sum(not x for x in inclusive[0])})


@check("logic-main-0012")
def _(item: dict) -> None:
    prompt_has(item, "Ari will finish 1st", "Cam will finish 4th", "Dan will finish ahead of Cam")
    solutions = []
    for places in it.permutations(range(1, 5)):
        p = dict(zip("ABCD", places, strict=True))
        eli = [p["A"] == 1, p["C"] == 4]
        fay = [p["C"] == 1, p["D"] == 2]
        gus = [p["D"] < p["C"], p["A"] < p["D"]]
        if all(sum(group) == 1 for group in (eli, fay, gus)):
            solutions.append(p)
    assert len(solutions) == 1
    expect_int(item, {solutions[0]["A"]})


def venn_models(premises: list[Callable[[list[tuple[int, ...]]], bool]], n_pred: int = 4):
    """All non-empty sets of non-empty Venn cells (a non-empty domain) satisfying the premises."""
    cells = list(it.product([0, 1], repeat=n_pred))
    for mask in range(1, 1 << len(cells)):
        model = [cells[i] for i in range(len(cells)) if mask >> i & 1]
        if all(p(model) for p in premises):
            yield model


@check("logic-main-0013")
def _(item: dict) -> None:
    CHOIR, READS, BEGINNER, BAND = range(4)
    premises = [
        lambda m: all(not t[CHOIR] or t[READS] for t in m),
        lambda m: all(not (t[BEGINNER] and t[READS]) for t in m),
        lambda m: all(not t[BAND] or t[CHOIR] or t[BEGINNER] for t in m),
        lambda m: any(t[BAND] and t[READS] for t in m),
    ]
    models = list(venn_models(premises))
    assert models

    def always(statement: Callable[[list[tuple[int, ...]]], bool]) -> bool:
        return all(statement(m) for m in models)

    expect_choice(
        item,
        [
            (
                "every band member can read music",
                always(lambda m: all(not t[BAND] or t[READS] for t in m)),
            ),
            ("is a beginner", always(lambda m: any(t[BAND] and t[BEGINNER] for t in m))),
            ("is a choir member.", always(lambda m: any(t[BAND] and t[CHOIR] for t in m))),
            (
                "every band member is a choir member",
                always(lambda m: all(not t[BAND] or t[CHOIR] for t in m)),
            ),
        ],
    )


@check("logic-main-0014")
def _(item: dict) -> None:
    prompt_has(
        item, "do not sit in neighbouring seats", "seat 1 or seat 5", "lower-numbered seat than Eli"
    )
    ways = 0
    for seats in it.permutations(range(1, 6)):
        s = dict(zip(["Ari", "Ben", "Cam", "Dan", "Eli"], seats, strict=True))
        if abs(s["Ari"] - s["Ben"]) != 1 and s["Cam"] not in (1, 5) and s["Dan"] < s["Eli"]:
            ways += 1
    expect_int(item, {ways})


@check("logic-main-0015")
def _(item: dict) -> None:
    prompt_has(item, "(4) If Ari's room and Cam's room are next to each other, Dan is in room 3")
    solutions = []
    for rooms in it.permutations(range(1, 6)):
        r = dict(zip(["Ari", "Ben", "Cam", "Dan", "Eli"], rooms, strict=True))
        ok = r["Ari"] < r["Dan"] and r["Dan"] < r["Ben"] and r["Cam"] < r["Ari"]
        if abs(r["Ari"] - r["Cam"]) == 1:
            ok = ok and r["Dan"] == 3
        if r["Dan"] < r["Eli"]:
            ok = ok and r["Ben"] == 3
        else:
            ok = ok and r["Ari"] == 3
        if ok:
            solutions.append(r)
    assert len(solutions) == 1
    expect_int(item, {solutions[0]["Eli"]})


@check("logic-main-0016")
def _(item: dict) -> None:
    prompt_has(item, "3, 1, 4, 3, 5, 2, 4, 3")
    lamps = [False] * 5
    for k in (3, 1, 4, 3, 5, 2, 4, 3):
        for j in (k - 1, k, k + 1):  # lamp numbers k-1, k, k+1, as long as they exist
            if 1 <= j <= 5:
                lamps[j - 1] = not lamps[j - 1]
    expect_int(item, {sum(lamps)})


# ----------------------------------------------------------------------------- linguistic

PEOPLE = ["Ari", "Ben", "Cam", "Dan"]


@check("linguistic-main-0011")
def _(item: dict) -> None:
    text = item["prompts"]["en"]
    calls = set(re.findall(r"(\w+) called (\w+)(?=[,.])", text.split("How many")[0]))
    assert len(calls) == 6, calls
    sentences = re.findall(r"\(\d\) ([^()]+?\.)", text)
    assert len(sentences) == 6, sentences
    true_count = 0
    for sentence in sentences:
        m = re.fullmatch(r"Only (\w+) called (\w+)\.", sentence)
        if m:
            x, y = m.groups()
            # X called Y, and nobody else called Y.
            ok = (x, y) in calls and all((z, y) not in calls for z in PEOPLE if z != x)
        else:
            m = re.fullmatch(r"(\w+) called only (\w+)\.", sentence)
            assert m, sentence
            x, y = m.groups()
            # X called Y, and X called nobody else.
            ok = (x, y) in calls and all((x, z) not in calls for z in PEOPLE if z != y)
        true_count += ok
    expect_int(item, {true_count})


@check("linguistic-main-0012")
def _(item: dict) -> None:
    text = item["prompts"]["en"]
    spoken = dict(re.findall(r"(Ari|Ben|Cam|Dan|Eli): \"([^\"]+)\"", text))
    assert list(spoken) == ["Ari", "Ben", "Cam", "Dan", "Eli"], spoken

    def parse(sentence: str):
        sentence = sentence.rstrip(".")
        m = re.fullmatch(r"(\w+) said that (.+)", sentence)
        if m:
            return ("said", m.group(1), parse(m.group(2)))
        m = re.fullmatch(r"the key is in the (drawer|box)", sentence, re.IGNORECASE)
        assert m, sentence
        return ("key", m.group(1))

    content = {person: parse(sentence) for person, sentence in spoken.items()}
    fact = ("key", "drawer")  # "In fact, the key is in the drawer."
    prompt_has(item, "In fact, the key is in the drawer")

    def is_true(statement) -> bool:
        if statement[0] == "key":
            return statement == fact
        _, speaker, said = statement
        # "X said that P" is true exactly when X really said P (each person said one sentence).
        return content[speaker] == said

    expect_int(item, {sum(is_true(content[p]) for p in content)})


@check("linguistic-main-0013")
def _(item: dict) -> None:
    prompt_has(item, "12 guests had dinner", "more than 7 guests paid", "fewer than 4 guests paid")
    found = set()
    for left in range(0, 13):  # guests who left without paying
        paid = 12 - left
        if not paid > 7 and not paid < 4 and not left % 2 == 1 and not left % 3 == 0:
            found.add(left)
    expect_int(item, found)


@check("linguistic-main-0014")
def _(item: dict) -> None:
    ate = {
        "Ari": {"apple", "plum", "cherry"},
        "Ben": {"plum", "lemon"},
        "Cam": {"lemon", "apple"},
    }
    prompt_has(
        item,
        "Ari ate the apple, plum and cherry cakes",
        "Ben ate the plum and lemon cakes",
        "Cam ate the lemon and apple cakes",
    )
    kinds = {"apple", "plum", "lemon", "cherry"}
    kids = list(ate)
    expect_choice(
        item,
        [
            ("all three ate", any(all(k in ate[c] for c in kids) for k in kinds)),
            ("at least two of the three", all(sum(k in ate[c] for c in kids) >= 2 for k in kinds)),
            ("none of the three ate every", all(ate[c] != kinds for c in kids)),
            (
                "neither of the other two",
                all(
                    any(k in ate[c] and all(k not in ate[o] for o in kids if o != c) for k in kinds)
                    for c in kids
                ),
            ),
        ],
    )


@check("linguistic-main-0015")
def _(item: dict) -> None:
    prompt_has(
        item,
        "(1) A visitor may enter only if",
        "(2) A visitor can be registered only if",
        "(3) Nobody who has passed",
    )
    models = []
    for allowed, registered, passed, card in it.product([True, False], repeat=4):
        if (
            (not allowed or registered)  # may enter only if registered
            and (not registered or passed or card)  # registered only if passed or card
            and not (passed and card)  # nobody has both
            and allowed  # Hal is allowed to enter
        ):
            models.append((registered, passed, card))
    assert models

    def always(f: Callable[[bool, bool, bool], bool]) -> bool:
        return all(f(*m) for m in models)

    expect_choice(
        item,
        [
            ("has passed the safety test.", always(lambda r, p, c: p)),
            ("holds a staff card.", always(lambda r, p, c: c)),
            ("has not passed the safety test.", always(lambda r, p, c: not p)),
            ("but not both", always(lambda r, p, c: (p or c) and not (p and c))),
        ],
    )


@check("linguistic-main-0016")
def _(item: dict) -> None:
    prompt_has(
        item,
        "Not all of the lamps are on",
        "At least two lamps are off",
        "Fewer than three lamps are on",
        "No more than two lamps are off",
        "Exactly two",
    )
    found = set()
    for on in range(0, 6):
        off = 5 - on
        claims = [not on == 5, off >= 2, on < 3, not off > 2]
        if sum(claims) == 2:
            found.add(on)
    expect_int(item, found)


# ----------------------------------------------------------------------------- spatial


def cross(a: tuple[int, int, int], b: tuple[int, int, int]) -> tuple[int, int, int]:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def dot(a: tuple[int, int, int], b: tuple[int, int, int]) -> int:
    return sum(x * y for x, y in zip(a, b, strict=True))


def rotate_about(axis: tuple[int, int, int], v: tuple[int, int, int]) -> tuple[int, int, int]:
    """90-degree right-handed rotation of v about a unit axis along a coordinate direction."""
    c = cross(axis, v)
    k = dot(axis, v)
    return (c[0] + axis[0] * k, c[1] + axis[1] * k, c[2] + axis[2] * k)


@check("spatial-main-0011")
def _(item: dict) -> None:
    prompt_has(
        item,
        "north, east, north, west, south, west, south, east",
        "1 on top, 2 facing north and 3 facing east",
    )
    up, north, east = (0, 0, 1), (0, 1, 0), (1, 0, 0)
    direction = {"north": north, "east": east, "south": (0, -1, 0), "west": (-1, 0, 0)}
    neg = lambda v: tuple(-x for x in v)  # noqa: E731
    faces = {up: 1, north: 2, east: 3, neg(up): 6, neg(north): 5, neg(east): 4}
    assert all(faces[v] + faces[neg(v)] == 7 for v in faces)
    for step in "north, east, north, west, south, west, south, east".split(", "):
        d = direction[step]
        axis = cross(up, d)  # horizontal axis the die turns about (tipping over its bottom edge)
        assert rotate_about(axis, up) == d and rotate_about(axis, d) == neg(up)
        faces = {rotate_about(axis, v): number for v, number in faces.items()}
    expect_int(item, {faces[up]})


@check("spatial-main-0012")
def _(item: dict) -> None:
    prompt_has(item, "numbered 1 to 6", "(6) People 3 and 6 turn 90 degrees to the left")
    heading = {i: 0 for i in range(1, 7)}  # 0 = north, 1 = east, 2 = south, 3 = west
    orders = [
        (1, lambda i, h: True),
        (2, lambda i, h: i % 2 == 0),
        (-1, lambda i, h: h == 1),
        (1, lambda i, h: i in (1, 2, 3)),
        (2, lambda i, h: h in (1, 3)),
        (-1, lambda i, h: i in (3, 6)),
    ]
    for turn, selected in orders:
        chosen = [
            i for i in heading if selected(i, heading[i])
        ]  # decided on the headings before the order
        for i in chosen:
            heading[i] = (heading[i] + turn) % 4
    expect_int(item, {sum(h == 0 for h in heading.values())})


@check("spatial-main-0013")
def _(item: dict) -> None:
    prompt_has(item, "round analogue wall clock in a mirror", "9:50")

    def hands(hour: int, minute: int) -> tuple[Fraction, Fraction]:
        """Angles in degrees clockwise from 12 o'clock: (hour hand, minute hand)."""
        return (Fraction(30 * (hour % 12) * 1) + Fraction(minute, 2), Fraction(6 * minute))

    seen_in_mirror = hands(9, 50)
    real_times = []
    for hour in range(12):
        for minute in range(60):
            hour_hand, minute_hand = hands(hour, minute)
            # A mirror in front of the clock reflects it about the vertical (12-6) axis.
            if (-hour_hand) % 360 == seen_in_mirror[0] and (-minute_hand) % 360 == seen_in_mirror[
                1
            ]:
                real_times.append((hour or 12, minute))
    assert len(real_times) == 1, real_times

    def is_real(text: str) -> bool:
        hour, minute = (int(x) for x in text.split(":"))
        return (hour, minute) == real_times[0]

    expect_choice(item, [(t, is_real(t)) for t in ["2:10", "3:10", "2:50", "3:50"]])


@check("spatial-main-0014")
def _(item: dict) -> None:
    prompt_has(item, "4 by 4 board", "F F F F L F F F R R L F F")
    x = y = heading = 0  # (0, 0) is the south-west corner; heading 0 = north, 1 = east, ...
    delta = [(0, 1), (1, 0), (0, -1), (-1, 0)]
    swapped = False
    for command in "FFFFLFFFRRLFF":
        if command == "F":
            nx, ny = x + delta[heading][0], y + delta[heading][1]
            if 0 <= nx < 4 and 0 <= ny < 4:
                x, y = nx, ny
            else:
                swapped = True
        else:
            turn = 1 if command == "R" else -1
            heading = (heading + (-turn if swapped else turn)) % 4
    expect_int(item, {abs(x) + abs(y)})


def left_of(seat: dict[str, int], step: int, x: str, k: int, y: str, n: int = 8) -> bool:
    """X sits k seats to the left of Y (`step` is the seat-number change per seat to the left)."""
    return seat[x] == (seat[y] + step * k) % n


@check("spatial-main-0015")
def _(item: dict) -> None:
    prompt_has(
        item,
        "Eight people",
        "Cam sits directly opposite Fay",
        "Dan sits 3 seats to the left of Ari",
        "Hal sits 2 seats to the left of Fay",
        "Ari sits 2 seats to the left of Ben",
        "Fay sits 1 seat to the left of Gus",
    )
    n = 8
    # Seat i is at angle -360*i/n degrees (numbered clockwise seen from above). Find which
    # neighbouring seat is on the LEFT of a person who sits there and faces the centre.
    angle = -2 * math.pi * 0 / n
    pos = (math.cos(angle), math.sin(angle))
    facing = (-pos[0], -pos[1])
    left = (-facing[1], facing[0])  # facing rotated 90 degrees counterclockwise (seen from above)
    clockwise_next = (math.cos(-2 * math.pi / n), math.sin(-2 * math.pi / n))
    counter_next = (math.cos(2 * math.pi / n), math.sin(2 * math.pi / n))
    to_cw = (clockwise_next[0] - pos[0], clockwise_next[1] - pos[1])
    to_ccw = (counter_next[0] - pos[0], counter_next[1] - pos[1])
    cw_on_left = to_cw[0] * left[0] + to_cw[1] * left[1] > to_ccw[0] * left[0] + to_ccw[1] * left[1]
    step = 1 if cw_on_left else -1  # seat index change when moving one seat to the left

    names = ["Ari", "Ben", "Cam", "Dan", "Eli", "Fay", "Gus", "Hal"]
    solutions = []
    for rest in it.permutations(range(1, n)):  # Ari fixed at seat 0 (the table can be rotated)
        seat = dict(zip(names, (0, *rest), strict=True))
        if (
            (seat["Cam"] - seat["Fay"]) % n == n // 2
            and left_of(seat, step, "Dan", 3, "Ari")
            and left_of(seat, step, "Hal", 2, "Fay")
            and left_of(seat, step, "Ari", 2, "Ben")
            and left_of(seat, step, "Fay", 1, "Gus")
        ):
            solutions.append(seat)
    assert len(solutions) == 1, len(solutions)
    seat = solutions[0]
    gap = (seat["Dan"] - seat["Ben"]) % n
    expect_int(item, {min(gap, n - gap) - 1})


@check("spatial-main-0016")
def _(item: dict) -> None:
    prompt_has(item, "4 by 4 by 4", "except the bottom face")
    count = 0
    for x, y, z in it.product(range(4), repeat=3):  # z = 3 is the top layer
        red = (x == 0) + (x == 3) + (y == 0) + (y == 3) + (z == 3)
        count += red == 2
    expect_int(item, {count})


# ----------------------------------------------------------------------------- commonsense

MIN = {"Mon": 0, "Tue": 1, "Wed": 2, "Thu": 3, "Fri": 4, "Sat": 5, "Sun": 6}


@check("commonsense-main-0011")
def _(item: dict) -> None:
    prompt_has(
        item,
        "Thursday, 16:20",
        "30 minutes",
        "15 minutes before closing time",
        "Friday is a public holiday",
        "from 08:30 to 10:00",
    )
    days = ["Thu", "Fri", "Sat", "Sun", "Mon"]
    holiday = {"Fri"}

    def office_open(day: str, minute: int) -> bool:
        if day in holiday or day == "Sun":
            return False
        close = 12 * 60 if day == "Sat" else 17 * 60
        return 9 * 60 <= minute <= close - 15  # accepts parcels until 15 minutes before closing

    def hal_can_be_there(day: str, minute: int) -> bool:
        if day == "Thu":
            return minute >= 16 * 60 + 20 + 30  # leaves home now, walks 30 minutes
        if day == "Sat":
            # Hal is at the dentist from 08:30 to 10:00 and then needs 30 minutes to walk over;
            # before 08:30 the post office is still closed.
            return minute >= 10 * 60 + 30
        return True

    options = {
        "Saturday at 09:00": ("Sat", 9 * 60),
        "Saturday at 10:30": ("Sat", 10 * 60 + 30),
        "Thursday at 16:50": ("Thu", 16 * 60 + 50),
        "Monday at 09:00": ("Mon", 9 * 60),
    }
    feasible = [
        (days.index(d), m)
        for d in days
        for m in range(24 * 60)
        if office_open(d, m) and hal_can_be_there(d, m)
    ]
    earliest = min(feasible)
    expect_choice(
        item,
        [(text, (days.index(d), m) == earliest) for text, (d, m) in options.items()],
    )


@check("commonsense-main-0012")
def _(item: dict) -> None:
    guests = {
        "Ari": {"meat", "fish"},
        "Ben": {"nuts"},
        "Dan": {"wheat"},
        "Eli": {"egg"},
        "Fay": {"dairy"},
    }
    prompt_has(
        item,
        "Ari eats no meat and no fish",
        "allergic to all nuts",
        "no wheat",
        "no eggs",
        "no dairy",
    )
    # What each dish contains, from everyday knowledge: a bread roll is wheat, walnuts are nuts,
    # mayonnaise contains egg, anchovies are fish, milk is dairy.
    contains = {
        "lentil soup with a bread roll": {"wheat"},
        "fruit salad topped with walnuts": {"nuts"},
        "stew made with only tomatoes, beans, water and salt, served with rice": set(),
        "apples baked with only sugar and cinnamon": set(),
        "potato salad with mayonnaise and anchovies": {"egg", "fish"},
        "sorbet": set(),
        "vegetable curry with rice": set(),
        "rice pudding made with milk": {"dairy"},
    }
    menus = [
        ("lentil soup", ["lentil soup with a bread roll", "fruit salad topped with walnuts"]),
        (
            "stew made",
            [
                "stew made with only tomatoes, beans, water and salt, served with rice",
                "apples baked with only sugar and cinnamon",
            ],
        ),
        ("potato salad", ["potato salad with mayonnaise and anchovies", "sorbet"]),
        ("vegetable curry", ["vegetable curry with rice", "rice pudding made with milk"]),
    ]
    for (_, dishes), label in zip(menus, item["choices"]["en"], strict=True):
        text = item["choices"]["en"][label].lower()
        assert all(d in text for d in dishes), (label, text)

    def edible(dishes: list[str]) -> bool:
        used = set().union(*(contains[d] for d in dishes))
        return all(not (avoid & used) for avoid in guests.values())

    expect_choice(item, [(keyword, edible(dishes)) for keyword, dishes in menus])


@check("commonsense-main-0013")
def _(item: dict) -> None:
    prompt_has(item, "at most 150 kg in total", "weighs 70 kg", "30, 30, 35, 40, 45, 55 and 60 kg")
    boxes = [30, 30, 35, 40, 45, 55, 60]
    limit = 150 - 70  # Cam rides along on every trip up and counts towards the limit
    best = len(boxes)
    # Exhaustive search: assign every box to one of at most `best` trips.
    for trips in range(1, len(boxes) + 1):
        feasible = False
        for assignment in it.product(range(trips), repeat=len(boxes)):
            loads = [0] * trips
            for weight, trip in zip(boxes, assignment, strict=True):
                loads[trip] += weight
            if max(loads) <= limit:
                feasible = True
                break
        if feasible:
            best = trips
            break
    expect_int(item, {best})


@check("commonsense-main-0014")
def _(item: dict) -> None:
    prompt_has(item, "padlock", "remote control", "glovebox", "jacket")
    needs = {
        "car key": [],  # in the jacket pocket in the hallway: nothing else is needed
        "remote": ["car key"],  # the car is locked
        "garage door": ["remote"],  # opens only with the remote
        "padlock key": ["garage door"],  # hangs on a hook inside the garage
    }

    def prerequisites(step: str) -> set[str]:
        out: set[str] = set()
        for need in needs[step]:
            out |= {need} | prerequisites(need)
        return out

    first = [s for s in needs if not needs[s]]
    assert first == ["car key"]
    assert all("car key" in prerequisites(s) for s in needs if s != "car key")
    expect_choice(
        item,
        [
            ("car key out of the jacket pocket", "car key" in first),
            ("remote control out of the glovebox", "remote" in first),
            ("padlock key from the hook", "padlock key" in first),
            ("open the garage door", "garage door" in first),
        ],
    )


@check("commonsense-main-0015")
def _(item: dict) -> None:
    prompt_has(
        item,
        "09:00",
        "5, 25 and 45 minutes past",
        "24 minutes",
        "7 minutes",
        "8 minutes",
        "3 minutes",
    )
    latest = None
    for leave in range(6 * 60, 9 * 60):  # minutes since midnight
        at_stop = leave + 8
        for hour in range(5, 10):
            for past in (5, 25, 45):
                departs = hour * 60 + past
                arrives_at_work = departs + 24 + 7
                if departs - 3 >= at_stop and arrives_at_work <= 9 * 60:
                    latest = leave if latest is None else max(latest, leave)
    assert latest is not None
    expect_int(item, {latest - 8 * 60})


@check("commonsense-main-0016")
def _(item: dict) -> None:
    prompt_has(
        item, "30-day month whose 1st is a Monday", "6th, 10th, 12th, 18th, 22nd, 23rd and 26th"
    )
    holidays = {6, 10, 12, 18, 22, 23, 26}

    def weekday_of(day: int) -> int:
        """0 = Monday ... 6 = Sunday; the 1st of the month is a Monday."""
        return (day - 1) % 7

    off_thursday = 0
    collections = 0
    for thursday in (d for d in range(1, 31) if weekday_of(d) == 3):
        monday = thursday - 3
        week = range(monday, monday + 7)
        assert all(1 <= d <= 30 for d in week)  # every week of this month lies fully inside it
        postponed = any(d in holidays and weekday_of(d) <= 3 for d in week)
        day = thursday
        if postponed:
            day += 1
            while day in holidays:
                day += 1
        collections += 1
        off_thursday += weekday_of(day) != 3
    assert collections == 4
    expect_int(item, {off_thursday})


# ------------------------------------------------------------------------ one-line proofs

RATIONALE: dict[str, str] = {
    "commonsense-main-0011": (
        "On Thursday Hal arrives at 16:50, after the 16:45 cut-off; Friday is a "
        "holiday; on Saturday the dentist ends at 10:00, so the walk ends at 10:30, "
        "before the 11:45 cut-off, and Hal cannot reach the post office earlier because "
        "Hal is at the dentist from 08:30 and the post office opens at 09:00 (also "
        "simulated in verify.py)."
    ),
    "commonsense-main-0012": (
        "Option A has a bread roll (wheat, Dan) and walnuts (nuts, Ben); C has "
        "mayonnaise (egg, Eli) and anchovies (fish, Ari); D has rice pudding made with "
        "milk (dairy, Fay); only B (tomatoes, beans, rice, apples, sugar, cinnamon) "
        "contains nothing any guest avoids (also checked in verify.py)."
    ),
    "commonsense-main-0013": (
        "Only 80 kg of boxes fit per trip (150 minus Cam's 70); the 60 kg and 55 kg "
        "boxes can each be paired with nothing, and the other five boxes weigh 180 kg, "
        "which needs at least 3 trips, so five trips are needed; five is achievable (60 "
        "| 55 | 45+35 | 40+30 | 30), and verify.py searches all packings."
    ),
    "commonsense-main-0014": (
        "The chain is: car key (jacket) -> unlock car and take the remote from the "
        "glovebox -> open the garage door -> take the padlock key -> unlock the shed; "
        "each step needs the previous one, so taking the car key out of the jacket is "
        "the only step that needs nothing else first (also checked in verify.py)."
    ),
    "commonsense-main-0015": (
        "To reach the office by 09:00 the bus must arrive by 08:53, so it leaves by "
        "08:29; the latest bus leaves at 08:25, Fay must be at the stop at 08:22 and so "
        "leaves home at 08:14, which is 14 minutes after 08:00 (also computed in "
        "verify.py)."
    ),
    "commonsense-main-0016": (
        "Thursdays are the 4th, 11th, 18th and 25th. The 4th is unaffected (the 6th is "
        "a Saturday); the 11th moves because of the 10th, to the 12th (holiday) and "
        "then to Saturday the 13th; the 18th is itself a holiday and moves to Friday "
        "the 19th; the 25th moves because of the 22nd and 23rd, by one day only, to the "
        "26th (holiday) and then to Saturday the 27th: three collections are not on "
        "Thursday (also computed in verify.py)."
    ),
    "linguistic-main-0011": (
        "'Only X called Y' means X called Y and nobody else did; 'X called only Y' "
        "means X called Y and nobody else. Callers of Ben are Ari and Cam (1 false); "
        "Ari called Ben and Cam (2 false); callers of Cam are Ari, Ben, Dan (3 false); "
        "Dan called only Cam (4 true); Ben called only Cam (5 true); only Cam called "
        "Ari (6 true): 3 (also computed in verify.py)."
    ),
    "linguistic-main-0012": (
        "Ari's statement is true because the key is in the drawer; Ben's is true "
        "because Ari really said that; Cam's is false because Ben really said that Ari "
        "said 'drawer', not 'box'; Dan's is true because Cam really said exactly that "
        "sentence (the key's location does not matter); Eli's is false because Dan "
        "really said something else: 3 (also computed in verify.py)."
    ),
    "linguistic-main-0013": (
        "Paid is at most 7 and at least 4, so the number who left without paying is "
        "between 5 and 8; not odd leaves 6 or 8, and not divisible by 3 leaves 8 (also "
        "computed in verify.py)."
    ),
    "linguistic-main-0014": (
        "No cake kind was eaten by all three (A false); cherry was eaten only by Ari (B "
        "false); Ari ate three of the four kinds, Ben and Cam two each, so nobody ate "
        "every kind (C true); Ben's plum was eaten by Ari and his lemon by Cam, so Ben "
        "ate no kind that neither of the others ate (D false)."
    ),
    "linguistic-main-0015": (
        "Entry requires registration (1), registration requires passing the test or "
        "holding a card (2), and nobody has both (3), so exactly one of the two holds; "
        "neither single alternative is forced."
    ),
    "linguistic-main-0016": (
        "Testing 0 to 5 lamps on gives 3, 3, 3, 3, 2 and 1 true claims respectively; "
        "only 4 lamps on makes exactly two claims true (also computed in verify.py)."
    ),
}

# ----------------------------------------------------------------------------- driver

CHECKED_CATEGORIES = {"math", "logic", "spatial"}


def numerals(text: str) -> list[str]:
    """Numerals of two or more digits (single digits are often spelled out in one language)."""
    return sorted(re.findall(r"\d{2,}", text))


def main() -> int:
    items = load_items()
    failures = 0
    total = 0
    for item_id, item in items.items():
        checker = CHECKERS.get(item_id)
        if checker is None:
            if item["category"] in CHECKED_CATEGORIES or item_id not in RATIONALE:
                print(
                    f"FAIL {item_id}: no checker"
                    + ("" if item["category"] in CHECKED_CATEGORIES else " and no rationale")
                )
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
    for item_id in sorted(set(RATIONALE) - set(items)):
        print(f"FAIL {item_id}: rationale without item")
        failures += 1
    # Heuristic (not a failure): the Korean and Japanese texts should use the same numerals.
    for item_id, item in items.items():
        ko = numerals(
            item["prompts"]["ko"] + "".join((item["choices"] or {"ko": {}})["ko"].values())
        )
        ja = numerals(
            item["prompts"]["ja"] + "".join((item["choices"] or {"ja": {}})["ja"].values())
        )
        if ko != ja:
            print(f"WARN {item_id}: numerals differ between ko {ko} and ja {ja}")
    print(f"{total - failures} of {total} checked items passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
