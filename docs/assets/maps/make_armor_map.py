"""The interactive map of the Armor pages.

Run from the repo root:
    PYTHONPATH=. python docs/assets/maps/make_armor_map.py
"""

from make_tree_map import CYAN, HERE, ORANGE, PINK, draw

PAGES = [
    ("Call", "arm(thing, name, orca)", "protect/armor_call.md", PINK, []),
    ("Kinds", "what arm accepts", "protect/armor_kinds.md", ORANGE, []),
    ("Output", "a score and a flag", "protect/armor_output.md", CYAN, []),
    ("Model", "protect_and_forward", "protect/orca_model.md", PINK, []),
]

SUMMARIES = {
    "Call": "Armor().arm",
    "Kinds": "guard, role, refused",
    "Output": "name_score, name_flag",
    "Model": "tensor to tensor",
}


def main():
    draw(
        PAGES,
        ("protect", "core"),
        "THE MAP OF ARMOR",
        "what Armor arms into Orca; pass over a page to light it, click to open it",
        HERE / "armor.svg",
        "The map of Armor",
        {},
        "",
        "docs/assets/maps/make_armor_map.py",
        partial=True,
        summaries=SUMMARIES,
    )


if __name__ == "__main__":
    main()
