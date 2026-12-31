#!/usr/bin/env python3
"""Validate the AI-Internals dictionary.

Checks entry structure, required fields, minimum depth, same-file links,
global slug uniqueness, and basic placeholder/citation hygiene.
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DICT_DIR = ROOT / "dictionary"

ENTRY_RE = re.compile(r'^<a id="([a-z0-9]+(?:-[a-z0-9]+)*)"></a>\s*\n### (.+?)\s*$', re.M)
FIELD_LABELS = [
    "Family",
    "Maturity",
    "Covers",
    "What it does",
    "Improves",
    "Makes worse",
    "Pros",
    "Cons",
    "Full description",
    "Use it when",
    "Avoid it when",
    "See also",
    "Sources",
]
ALLOWED_MATURITY = {"Established", "Specialized", "Research", "Hardware-dependent"}
PLACEHOLDER_RE = re.compile(r"\b(TODO|TBD|FIXME|lorem ipsum|citation needed)\b", re.I)
BULLET_RE = re.compile(r"^\s*[-*]\s+(.+?)\s*$", re.M)
LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")


@dataclass
class Entry:
    file: Path
    slug: str
    title: str
    body: str
    fields: dict[str, str] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def words(self, text: str) -> int:
        return len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'’\-]*", text))


def field_value(body: str, label: str) -> str | None:
    pattern = re.compile(
        rf"^\*\*{re.escape(label)}:\*\*[ \t]*(.*?)(?=^\*\*[A-Z][^*\n]{{1,40}}:\*\*|\Z)",
        re.S | re.M,
    )
    match = pattern.search(body)
    if not match:
        return None
    return match.group(1).strip()


def strip_markdown(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"[*_>#]", " ", text)
    return text


def parse_file(path: Path) -> tuple[list[Entry], list[str]]:
    content = path.read_text(encoding="utf-8")
    file_errors: list[str] = []
    if not content.startswith("# "):
        file_errors.append("file must start with a single '# ' title")
    if PLACEHOLDER_RE.search(content):
        file_errors.append("placeholder text found (TODO/TBD/FIXME/etc.)")

    matches = list(ENTRY_RE.finditer(content))
    if not matches:
        file_errors.append("no entries found")
        return [], file_errors

    heading_count = len(re.findall(r"^### ", content, flags=re.M))
    if heading_count != len(matches):
        file_errors.append(
            f"{heading_count} level-3 headings but {len(matches)} entries with anchors; "
            "every ### heading needs the exact anchor line above it"
        )

    entries: list[Entry] = []
    for index, match in enumerate(matches):
        start = match.start()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(content)
        body = content[match.end() : end]
        # Remove trailing horizontal rule and any section separators.
        body = re.split(r"^---\s*$", body, maxsplit=1, flags=re.M)[0].strip()
        entry = Entry(file=path, slug=match.group(1), title=match.group(2).strip(), body=body)
        entries.append(entry)

    return entries, file_errors


def validate_entry(entry: Entry) -> None:
    errs = entry.errors
    for label in FIELD_LABELS:
        value = field_value(entry.body, label)
        if value is None:
            errs.append(f"missing field **{label}:**")
            continue
        entry.fields[label] = value

    maturity = entry.fields.get("Maturity")
    if maturity is not None and maturity.strip().rstrip(".") not in ALLOWED_MATURITY:
        errs.append(
            f"Maturity must be one of {sorted(ALLOWED_MATURITY)}; found {maturity!r}"
        )

    covers = entry.fields.get("Covers", "").strip()
    if covers is not None and entry.words(covers) < 1:
        errs.append("Covers is empty")

    for label in ("What it does", "Improves", "Makes worse"):
        value = entry.fields.get(label)
        if value is not None and entry.words(strip_markdown(value)) < 9:
            errs.append(f"{label} is too short (need at least 9 words)")

    for label in ("Use it when", "Avoid it when"):
        value = entry.fields.get(label)
        if value is not None and entry.words(strip_markdown(value)) < 7:
            errs.append(f"{label} is too short (need at least 7 words)")

    for label in ("Pros", "Cons"):
        value = entry.fields.get(label)
        if value is None:
            continue
        bullets = [b for b in BULLET_RE.findall(value) if b.strip()]
        if len(bullets) < 2:
            errs.append(f"{label} needs at least 2 bullet points")
        for bullet in bullets:
            if entry.words(strip_markdown(bullet)) < 4:
                errs.append(f"{label} has a bullet that is too short: {bullet!r}")

    description = entry.fields.get("Full description")
    if description is not None:
        desc_words = entry.words(strip_markdown(description))
        if desc_words < 55:
            errs.append(f"Full description is too short ({desc_words} words, need 55)")

    see_also = entry.fields.get("See also")
    same_file_links = 0
    if see_also is not None:
        links = LINK_RE.findall(see_also)
        if not links:
            errs.append("See also needs at least one markdown link")
        for _text, target in links:
            if target.startswith("#"):
                same_file_links += 1
        if links and same_file_links == 0:
            errs.append("See also needs at least one same-file (#slug) link")
    entry._same_file_links = same_file_links  # type: ignore[attr-defined]

    sources = entry.fields.get("Sources")
    if sources is not None and len(sources.strip()) < 15:
        errs.append("Sources is too short or missing a real reference")

    all_text = strip_markdown(entry.title + "\n" + entry.body)
    total_words = entry.words(all_text)
    if total_words < 120:
        errs.append(f"entry is too short ({total_words} words, need 120)")

    if PLACEHOLDER_RE.search(entry.body):
        errs.append("placeholder text found in entry")


def main() -> int:
    if not DICT_DIR.is_dir():
        print(f"ERROR: missing dictionary directory: {DICT_DIR}", file=sys.stderr)
        return 1

    files = sorted(DICT_DIR.glob("[0-9][0-9]-*.md"))
    if not files:
        print("ERROR: no dictionary files matching [0-9][0-9]-*.md", file=sys.stderr)
        return 1

    all_entries: list[Entry] = []
    file_errors: dict[str, list[str]] = {}
    for path in files:
        entries, errs = parse_file(path)
        file_errors[path.name] = errs
        for entry in entries:
            validate_entry(entry)
        all_entries.extend(entries)

    # Global checks.
    slug_counts = Counter(e.slug for e in all_entries)
    title_counts = Counter(e.title.casefold() for e in all_entries)
    anchors_by_file: dict[str, set[str]] = {}
    for entry in all_entries:
        anchors_by_file.setdefault(entry.file.name, set()).add(entry.slug)

    for slug, count in slug_counts.items():
        if count > 1:
            locations = ", ".join(sorted({e.file.name for e in all_entries if e.slug == slug}))
            for entry in all_entries:
                if entry.slug == slug:
                    entry.errors.append(f"duplicate global slug {slug!r} ({count} times: {locations})")

    for title, count in title_counts.items():
        if count > 1:
            for entry in all_entries:
                if entry.title.casefold() == title:
                    entry.errors.append(f"duplicate entry title {entry.title!r} across dictionary")

    # Resolve markdown links inside entries (same-file and relative dictionary files).
    for entry in all_entries:
        see_also = entry.fields.get("See also", "")
        for _label, target in LINK_RE.findall(see_also):
            if target.startswith("#"):
                target_slug = target[1:]
                if target_slug not in anchors_by_file[entry.file.name]:
                    entry.errors.append(f"See also link target not found in file: {target}")
            elif ".md#" in target:
                file_part, anchor = target.split(".md#", 1)
                candidate = (entry.file.parent / (file_part + ".md")).resolve()
                if candidate.name in anchors_by_file:
                    if anchor not in anchors_by_file[candidate.name]:
                        entry.errors.append(f"See also link target not found: {target}")
                elif not candidate.exists():
                    entry.errors.append(f"See also file not found: {target}")
            elif not target.startswith(("http://", "https://", "mailto:")):
                entry.errors.append(f"unrecognized See also link target: {target}")

    file_entry_counts = Counter(e.file.name for e in all_entries)
    total_words = sum(e.words(strip_markdown(e.title + "\n" + e.body)) for e in all_entries)

    print("AI-Internals dictionary validation")
    print("=" * 72)
    print(f"{'File':<50} {'Entries':>7} {'Words':>9}")
    print("-" * 72)
    for path in files:
        entries = [e for e in all_entries if e.file.name == path.name]
        words = sum(e.words(strip_markdown(e.title + "\n" + e.body)) for e in entries)
        print(f"{path.name:<50} {len(entries):>7} {words:>9}")
    print("-" * 72)
    print(f"{'TOTAL':<50} {len(all_entries):>7} {total_words:>9}")
    print()

    problems = 0
    for path in files:
        if file_errors[path.name]:
            problems += 1
            print(f"[FILE] {path.name}")
            for err in file_errors[path.name]:
                print(f"  - {err}")
    for entry in all_entries:
        if entry.errors:
            problems += 1
            print(f"[ENTRY] {entry.file.name}#{entry.slug} ({entry.title})")
            for err in entry.errors:
                print(f"  - {err}")

    # Thresholds protect against accidentally truncated or shallow files.
    if len(all_entries) < 500:
        problems += 1
        print(f"[GLOBAL] only {len(all_entries)} entries; target is at least 500")
    for path in files:
        count = file_entry_counts[path.name]
        if count < 20:
            problems += 1
            print(f"[FILE] {path.name} has only {count} entries; target is at least 20")

    if problems:
        print(f"\nFAILED: {problems} problem group(s).")
        return 1

    print("PASS: structure, fields, depth, slugs, and entry links are valid.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
