"""The interactive map of Armor: the algorithms that `arm` takes, with the exact names of `usable`, and its pages.

`arm` takes the detectors of anomalies and of drift, the classifiers, the regressors and the guards of a limit. The
classes of each role are read from the catalog of `usable`, so the map lists the real ones.

Draws docs/assets/maps/armor.svg with the same drawing as the other section maps (make_tree_map.py).

Run from the repo root:
    PYTHONPATH=. python docs/assets/maps/make_armor_map.py
"""

from make_tree_map import CYAN, HERE, ORANGE, PINK, REPO, draw, get_catalog

ROLES = ("AnomalyDetector", "DriftDetector", "Classifier", "Regressor")
rows = [i for i in get_catalog(REPO) if i.get("kind", "class") == "class"]
by = {r: sorted(i["class"] for i in rows if i.get("role") == r) for r in ROLES}
DOMAINS = tuple(sorted({i["domain"] for i in rows if i.get("role") in ROLES} | {"graph"}))

PAGES = [
    ("Anomaly", "a score for each sample", "anomaly/index.md", PINK, by["AnomalyDetector"]),
    ("Drift", "an alarm when the stream changes", "drift/index.md", ORANGE, by["DriftDetector"]),
    ("Classif", "the surprise, 1 - p(y)", "learn/index.md", CYAN, by["Classifier"]),
    ("Regress", "the error of the prediction", "learn/index.md", PINK, by["Regressor"]),
    ("Guard", "a limit that is violated", "protect/orca_limit.md", ORANGE, ["BandGuard", "PretradeGuard"]),
    ("Call", "arm(thing, name, orca)", "protect/armor_call.md", CYAN, []),
    ("Kinds", "what arm accepts", "protect/armor_kinds.md", PINK, []),
    ("Output", "a score and a flag", "protect/armor_output.md", ORANGE, []),
    ("Model", "protect_and_forward", "protect/orca_model.md", CYAN, []),
]

SUMMARIES = {
    "Call": "Armor().arm",
    "Kinds": "guard, role, refused",
    "Output": "name_score, name_flag",
    "Model": "input=, output=",
}


def main():
    draw(
        PAGES,
        DOMAINS,
        "THE MAP OF ARMOR",
        "the algorithms that arm takes, by role, and its pages; pass over a page to light its classes, click to open it",
        HERE / "armor.svg",
        "The map of Armor",
        {"Classifier": "C", "Regressor": "R"},
        "",
        "docs/assets/maps/make_armor_map.py",
        partial=True,
        summaries=SUMMARIES,
        jobs=["robot", "heal"],
        hub="Arm",
    )


if __name__ == "__main__":
    main()
