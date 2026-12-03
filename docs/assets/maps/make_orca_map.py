"""The interactive map of the Orca pages.

Draws docs/assets/maps/orca.svg with the same drawing as the other section maps (make_tree_map.py).

Run from the repo root:
    python docs/assets/maps/make_orca_map.py
"""

from make_tree_map import CYAN, HERE, ORANGE, PINK, draw

PAGES = [
    ("Label", "one label for each sample", "protect/orca_label.md", PINK, []),
    ("Choose", "algorithms and thresholds", "protect/orca_choose.md", CYAN, []),
    ("Limit", "a limit that you give", "protect/orca_limit.md", ORANGE, []),
    ("Model", "Orca around a model", "protect/orca_model.md", CYAN, []),
    ("Channels", "several channels together", "protect/orca_channels.md", PINK, []),
    ("Valve", "the pressure valve", "protect/orca_valve.md", ORANGE, []),
    ("Segments", "spike or regime", "protect/orca_segments.md", CYAN, []),
    ("Advice", "what to do about a verdict", "protect/advice.md", PINK, []),
    ("Finance", "wrong prints and orders", "finance/orca_finance.md", ORANGE, []),
    ("Robot", "a joint, a command", "protect/orca_robot.md", CYAN, []),
]

SUMMARIES = {
    "Label": "update, label, episodes",
    "Choose": "anomaly, drift, rule",
    "Limit": "BandGuard",
    "Model": "protect_and_forward",
    "Channels": "features=[...]",
    "Valve": "PressureOpinion",
    "Segments": "classify_segments",
    "Advice": "AdviceNode",
    "Finance": "PretradeGuard",
    "Robot": "cbf_advice",
}


def main():
    draw(
        PAGES,
        ("protect", "core"),
        "THE MAP OF ORCA",
        "the pages of Orca; pass over a page to light it, click to open it",
        HERE / "orca.svg",
        "The map of Orca",
        {},
        "",
        "docs/assets/maps/make_orca_map.py",
        partial=True,
        summaries=SUMMARIES,
    )


if __name__ == "__main__":
    main()
