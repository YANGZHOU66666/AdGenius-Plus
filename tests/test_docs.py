"""Offline checks for the bilingual docs and for relative links across the repository.

Every document in docs/ (and the root README) exists as English X.md plus Chinese X.zh-CN.md. The two versions
must carry the language switch line, have the same structure (heading levels, table rows, code blocks), mention
the same numbers outside code blocks, and link to the same targets; a Chinese version links to the
Chinese version of any document that has one. Every relative link in any Markdown file tracked by Git
must resolve to an existing file.
"""

import re
import subprocess
import unittest
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", "artifacts", "deprecated", "node_modules", "__pycache__"}

FENCE = re.compile(r"^```.*?^```[ \t]*$", re.M | re.S)
LINK = re.compile(r"!?\[[^\[\]\n]*\]\(([^)\s]+)\)")
HEADING = re.compile(r"^(#{1,6}) ", re.M)
NUMBER = r"(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?"
ZH_NUMBER = re.compile(NUMBER + r"(\s*万)?")
EN_NUMBER = re.compile(NUMBER + r"(\s*million\b|M\b)?")


def bilingual_pairs() -> list[tuple[Path, Path]]:
    english = [ROOT / "README.md"] + sorted(p for p in (ROOT / "docs").glob("*.md") if not p.name.endswith(".zh-CN.md"))
    return [(en, en.with_name(en.stem + ".zh-CN.md")) for en in english]


def without_code(text: str) -> str:
    return FENCE.sub("", text)


def structure(text: str) -> dict:
    blocks = FENCE.findall(text)
    prose = without_code(text)
    return {
        "headings": [len(m.group(1)) for m in HEADING.finditer(prose)],
        "table_rows": sum(1 for line in prose.splitlines() if line.lstrip().startswith("|")),
        "code_blocks": [block.splitlines()[0] for block in blocks],
    }


def numbers(text: str, chinese: bool) -> set[str]:
    prose = LINK.sub("", without_code(text))
    found = set()
    for match in (ZH_NUMBER if chinese else EN_NUMBER).finditer(prose):
        value = Decimal(match.group(1).replace(",", "") + (match.group(2) or ""))
        if match.group(3):
            value *= Decimal(10_000) if chinese else Decimal(1_000_000)
        found.add(format(value.normalize(), "f"))
    return found


def link_targets(text: str, chinese: bool) -> set[str]:
    targets = set(LINK.findall(without_code(text)))
    if chinese:
        targets = {t.replace(".zh-CN.md", ".md") for t in targets}
    return targets


def markdown_files() -> list[Path]:
    """Markdown files tracked by Git (local untracked notes are ignored); falls back to a directory walk."""
    try:
        listed = subprocess.run(["git", "ls-files", "-z", "--", "*.md"], cwd=ROOT, capture_output=True,
                                check=True).stdout.decode().split("\0")
        paths = [ROOT / name for name in listed if name]
    except (OSError, subprocess.CalledProcessError):
        paths = list(ROOT.rglob("*.md"))
    return sorted(path for path in paths
                  if path.exists() and not SKIP_DIRS.intersection(path.relative_to(ROOT).parts))


class BilingualDocsTest(unittest.TestCase):
    maxDiff = None

    def test_every_doc_has_both_languages(self):
        chinese = {p.name for p in (ROOT / "docs").glob("*.zh-CN.md")}
        english = {en.name for en, _ in bilingual_pairs()}
        for en, zh in bilingual_pairs():
            self.assertTrue(zh.exists(), f"{en.relative_to(ROOT)} has no Chinese version")
        for name in chinese:
            self.assertIn(name.replace(".zh-CN.md", ".md"), english, f"docs/{name} has no English version")

    def test_switch_lines(self):
        for en, zh in bilingual_pairs():
            with self.subTest(doc=en.name):
                self.assertEqual(en.read_text().splitlines()[2], f"**English** | [简体中文]({zh.name})")
                self.assertEqual(zh.read_text().splitlines()[2], f"[English]({en.name}) | **简体中文**")

    def test_same_structure(self):
        for en, zh in bilingual_pairs():
            with self.subTest(doc=en.name):
                self.assertEqual(structure(en.read_text()), structure(zh.read_text()))

    def test_same_numbers(self):
        for en, zh in bilingual_pairs():
            with self.subTest(doc=en.name):
                en_numbers = numbers(en.read_text(), chinese=False)
                zh_numbers = numbers(zh.read_text(), chinese=True)
                self.assertEqual(sorted(en_numbers - zh_numbers), [], "only in English")
                self.assertEqual(sorted(zh_numbers - en_numbers), [], "only in Chinese")

    def test_same_link_targets(self):
        for en, zh in bilingual_pairs():
            with self.subTest(doc=en.name):
                en_links = link_targets(en.read_text(), chinese=False) - {zh.name}
                zh_links = link_targets(zh.read_text(), chinese=True) - {en.name}
                self.assertEqual(en_links, zh_links)

    def test_chinese_docs_link_to_chinese_versions(self):
        wrong = []
        for en, zh in bilingual_pairs():
            for target in LINK.findall(without_code(zh.read_text())):
                path = target.split("#")[0]
                if re.match(r"[a-z]+:", target) or not path.endswith(".md") or path.endswith(".zh-CN.md"):
                    continue
                if path == en.name:
                    continue  # the language switch line
                resolved = zh.parent / path
                if resolved.with_name(resolved.stem + ".zh-CN.md").exists():
                    wrong.append(f"{zh.relative_to(ROOT)} -> {target}")
        self.assertEqual(wrong, [])


class RelativeLinksTest(unittest.TestCase):
    maxDiff = None

    def test_relative_links_resolve(self):
        broken = []
        for path in markdown_files():
            for target in LINK.findall(without_code(path.read_text())):
                if re.match(r"[a-z]+:", target) or target.startswith("#"):
                    continue
                if not (path.parent / target.split("#")[0]).exists():
                    broken.append(f"{path.relative_to(ROOT)} -> {target}")
        self.assertEqual(broken, [])


if __name__ == "__main__":
    unittest.main()
