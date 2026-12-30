"""Keep the documentation and dependency lists in step with the code."""

import re
from pathlib import Path

from edes_localizer.cli import build_parser

ROOT = Path(__file__).parents[1]


def test_requirements_match_pyproject():
    block = re.search(r"^dependencies = \[(.*?)^\]", (ROOT / "pyproject.toml").read_text("utf-8"), re.S | re.M)
    declared = re.findall(r'"([^"]+)"', block.group(1))
    lines = (ROOT / "requirements.txt").read_text("utf-8").splitlines()
    assert [x for x in lines if x and not x.startswith("#")] == declared


def test_every_option_is_documented():
    text = (ROOT / "docs" / "FEATURES.md").read_text("utf-8")
    commands = build_parser()._subparsers._group_actions[0].choices
    for name, parser in commands.items():
        assert f"edes-localizer {name}" in text
        for action in parser._actions:
            for option in action.option_strings:
                if option.startswith("--") and option != "--help":
                    assert f"`{option}" in text, f"{name} {option} is missing from FEATURES.md"


def test_links_to_files_exist():
    for page in [ROOT / "README.md", ROOT / "CHANGELOG.md", ROOT / "examples" / "README.md",
                 *(ROOT / "docs").glob("*.md")]:
        for link in re.findall(r"\]\((?!https?:|#|mailto:)([^)#]+)", page.read_text("utf-8")):
            assert (page.parent / link).exists(), f"{page.name} links to missing {link}"
