"""Normalize human-readable tables under outputs without changing data files."""
from __future__ import annotations

from pathlib import Path
import unicodedata


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"


def _width(value: str) -> int:
    return sum(2 if unicodedata.east_asian_width(char) in {"F", "W"} else 1 for char in value)


def _pad(value: str, width: int, right: bool = False) -> str:
    padding = " " * (width - _width(value))
    return f"{padding}{value}" if right else f"{value}{padding}"


def _cells(line: str) -> list[str]:
    parts = [part.strip() for part in line.strip().split("|")]
    if line.strip().startswith("|"):
        parts = parts[1:]
    if line.strip().endswith("|"):
        parts = parts[:-1]
    return parts


def _format_table(lines: list[str]) -> list[str]:
    rows = [_cells(line) for line in lines]
    if len({len(row) for row in rows}) != 1 or len(rows) < 2:
        return lines
    separator = rows[1]
    if not all(cell.replace(":", "").replace("-", "") == "" for cell in separator):
        return lines
    widths = [max(3, *(_width(row[index]) for number, row in enumerate(rows) if number != 1)) for index in range(len(rows[0]))]
    right_aligned = [cell.endswith(":") for cell in separator]
    formatted = []
    for number, row in enumerate(rows):
        if number == 1:
            cells = ["-" * (width - 1) + ":" if right_aligned[index] else "-" * width for index, width in enumerate(widths)]
        else:
            cells = [_pad(cell, widths[index], right_aligned[index]) for index, cell in enumerate(row)]
        formatted.append("| " + " | ".join(cells) + " |")
    return formatted


def _format_tabular_block(lines: list[str]) -> list[str]:
    if len(lines) < 2 or not all("\t" in line for line in lines):
        return lines
    rows = [[cell.strip() for cell in line.split("\t")] for line in lines]
    if len({len(row) for row in rows}) != 1:
        return lines
    widths = [max(3, *(_width(row[index]) for row in rows)) for index in range(len(rows[0]))]
    header = "| " + " | ".join(_pad(cell, widths[index]) for index, cell in enumerate(rows[0])) + " |"
    divider = "| " + " | ".join("-" * width for width in widths) + " |"
    body = ["| " + " | ".join(_pad(cell, widths[index]) for index, cell in enumerate(row)) + " |" for row in rows[1:]]
    return [header, divider, *body]


def format_file(path: Path) -> bool:
    lines = path.read_text(encoding="utf-8").splitlines()
    output: list[str] = []
    index = 0
    changed = False
    while index < len(lines):
        line = lines[index]
        if "|" in line:
            end = index
            while end < len(lines) and "|" in lines[end]:
                end += 1
            replacement = _format_table(lines[index:end])
        elif "\t" in line:
            end = index
            while end < len(lines) and "\t" in lines[end]:
                end += 1
            replacement = _format_tabular_block(lines[index:end])
        else:
            output.append(line)
            index += 1
            continue
        output.extend(replacement)
        changed |= replacement != lines[index:end]
        index = end
    if changed:
        path.write_text("\n".join(output) + "\n", encoding="utf-8", newline="\n")
    return changed


def main() -> int:
    changed = [path for path in OUTPUTS.rglob("*") if path.is_file() and path.suffix in {".txt", ".md"} and format_file(path)]
    print(f"Formatted tables: {len(changed)}")
    for path in changed:
        print(path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
