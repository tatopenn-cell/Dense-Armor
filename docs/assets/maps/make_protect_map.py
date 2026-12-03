"""The interactive map of the Arm section, with the exact names of `usable`.

Draws docs/assets/maps/protect.svg with the same drawing as the other section maps (make_tree_map.py). The two engines
are modules, not classes of the catalog, so their cards carry a line of text.

Run from the repo root:
    python docs/assets/maps/make_protect_map.py
"""

from make_tree_map import CYAN, HERE, ORANGE, PINK, draw

PAGES = [
    ("Orca", "the orchestrator of the graph", "protect/orca/index.md", PINK, ["Orca"]),
    ("Armor", "arms an algorithm", "protect/armor/index.md", ORANGE, ["Armor"]),
    ("Advice", "what to do about a verdict", "protect/advice.md", CYAN, ["AdviceNode"]),
    ("Finance", "wrong prints and orders", "finance/orca_finance.md", PINK, []),
    ("Robot", "a joint, a command", "protect/orca_robot.md", ORANGE, []),
]

SUMMARIES = {"Finance": "PretradeGuard", "Robot": "cbf_advice"}


def main():
    draw(
        PAGES,
        ("protect", "core", "graph"),
        "THE MAP OF ARM",
        "the job, the page of each tool and its classes; pass over a page to light its classes, click to open it",
        HERE / "protect.svg",
        "The map of Arm",
        {"Classifier": "C", "Regressor": "R"},
        "",
        "docs/assets/maps/make_protect_map.py",
        partial=True,
        summaries=SUMMARIES,
    )


if __name__ == "__main__":
    main()
