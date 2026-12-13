"""Load NIST SP 800-53 (OSCAL JSON) and Markdown policies into retrievable chunks."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    id: str  # "AC-2(3)" for NIST, "POL-access-control#2" for policies
    source: str  # "nist-800-53r5" or the policy file name
    title: str
    text: str


def nist_label(control_id: str) -> str:
    """OSCAL id 'ac-2.3' -> the label people use, 'AC-2(3)'."""
    base, _, enh = control_id.partition(".")
    return base.upper() + (f"({enh})" if enh else "")


def _param_text(params: dict[str, dict], pid: str) -> str:
    p = params.get(pid, {})
    if p.get("label"):
        return f"[Assignment: organization-defined {p['label']}]"
    sel = p.get("select", {})
    if sel.get("choice"):
        return "[Selection: " + "; ".join(sel["choice"]) + "]"
    return "[Assignment]"


def _prose(part: dict, params: dict[str, dict]) -> list[str]:
    out = []
    if part.get("prose"):
        out.append(re.sub(r"\{\{\s*insert:\s*param,\s*([\w.-]+)\s*\}\}", lambda m: _param_text(params, m.group(1)), part["prose"]))
    for sub in part.get("parts", []):
        out.extend(_prose(sub, params))
    return out


def _withdrawn(control: dict) -> bool:
    return any(p.get("name") == "status" and p.get("value") == "withdrawn" for p in control.get("props", []))


def load_nist(path: str | Path) -> list[Chunk]:
    """One chunk per control and per enhancement: statement plus discussion. Withdrawn controls are skipped."""
    catalog = json.loads(Path(path).read_text(encoding="utf-8"))["catalog"]
    chunks: list[Chunk] = []

    def walk(control: dict, inherited: dict[str, dict]) -> None:
        params = {**inherited, **{p["id"]: p for p in control.get("params", [])}}
        if not _withdrawn(control):
            parts = {p["name"]: p for p in control.get("parts", [])}
            statement = " ".join(_prose(parts["statement"], params)) if "statement" in parts else ""
            guidance = " ".join(_prose(parts["guidance"], params)) if "guidance" in parts else ""
            text = f"{control['title']}. {statement}\nDiscussion: {guidance}".strip()
            chunks.append(Chunk(nist_label(control["id"]), "nist-800-53r5", control["title"], text))
        for child in control.get("controls", []):
            walk(child, params)

    for group in catalog["groups"]:
        for control in group.get("controls", []):
            walk(control, {})
    return chunks


def load_policies(directory: str | Path) -> list[Chunk]:
    """Splits each Markdown policy at '## ' headings; chunk ids are POL-<file>#<section number>."""
    chunks: list[Chunk] = []
    for f in sorted(Path(directory).glob("*.md")):
        text = f.read_text(encoding="utf-8")
        doc_title = next((ln[2:].strip() for ln in text.splitlines() if ln.startswith("# ")), f.stem)
        sections = re.split(r"(?m)^## ", text)[1:]
        for i, sec in enumerate(sections, 1):
            heading, _, body = sec.partition("\n")
            chunks.append(Chunk(f"POL-{f.stem}#{i}", f.name, f"{doc_title}: {heading.strip()}", f"{doc_title}: {heading.strip()}. {body.strip()}"))
    return chunks
