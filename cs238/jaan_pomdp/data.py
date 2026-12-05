"""Load the three recorded profiles used by the experiment."""

import itertools
import json
from pathlib import Path

USERS = ("user_1", "user_2", "user_3")
CONTEXTS = ("ordinary_work", "intensive_work", "leisure")
DEVICES = ("desk_lamp", "ambient_light", "fan", "background_audio")
DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data/preferences.json"


def load_preferences(path=DEFAULT_DATA):
    data = json.loads(Path(path).read_text())
    expected = set(itertools.product(USERS, CONTEXTS, DEVICES))
    observed = [
        (row["user"], row["context"], row["device"]) for row in data["preferences"]
    ]
    if len(observed) != len(expected) or set(observed) != expected:
        raise ValueError(
            "Preferences must cover all 36 user/context/device combinations once"
        )
    if any(
        type(row["preferred_on_0_1"]) is not int
        or row["preferred_on_0_1"] not in (0, 1)
        for row in data["preferences"]
    ):
        raise ValueError("Device preferences must be literal binary values")
    return data
