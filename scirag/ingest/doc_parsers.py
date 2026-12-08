"""Parsers for non-PDF knowledge sources: Markdown, plain text, meeting notes and chat logs.

Every parser returns a ``ParsedDoc``: the text as markdown with explicit ``#``
headings, plus metadata. All formats then share one chunker and one data model,
so provenance (document, version, section, source_url) looks the same everywhere.

Meeting notes (``.json`` with ``"type": "meeting"``)::

    {"type": "meeting", "title": "...", "date": "2026-11-03", "source_url": "...",
     "attendees": ["..."], "agenda": [{"topic": "...", "notes": [{"speaker": "...", "text": "..."}]}],
     "action_items": [{"owner": "...", "task": "...", "due": "..."}]}

Chat logs (``.json`` with ``"type": "chat"``)::

    {"type": "chat", "channel": "#finance-ops", "title": "...", "source_url": "...",
     "messages": [{"ts": "2026-11-03T10:01", "user": "...", "text": "..."}]}

One section per agenda topic / per chat day, so a citation points at the topic or day.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from ..chunk.section_parser import RawSection

SUPPORTED_SUFFIXES = {".pdf", ".md", ".markdown", ".txt", ".json"}

_MD_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*#*\s*$", re.MULTILINE)
_TXT_HEADING_RE = re.compile(r"^[A-Z][A-Z0-9 &/,\-()]{2,60}$")
_FRONT_MATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)


@dataclass
class ParsedDoc:
    title: str
    markdown: str
    source: str  # markdown | text | meeting | chat | pdf
    source_url: str | None = None
    year: int | None = None
    authors: list[str] = field(default_factory=list)
    paged: bool = False  # PDFs carry page numbers; other formats do not


def split_markdown(md: str) -> list[RawSection]:
    """Sections from explicit ``#`` headings; text before the first heading becomes "Overview"."""
    heads = list(_MD_HEADING_RE.finditer(md))
    out: list[RawSection] = []
    lead = md[: heads[0].start()].strip() if heads else md.strip()
    if lead:
        out.append(RawSection(idx=0, name="Overview", level=1, start=0,
                              end=heads[0].start() if heads else len(md), body=lead))
    for i, m in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(md)
        body = md[m.end():end].strip()
        if not body:
            continue
        out.append(RawSection(idx=len(out), name=m.group(2).strip(), level=len(m.group(1)),
                              start=m.end(), end=end, body=body))
    return out


def _norm(text: str) -> str:
    return unicodedata.normalize("NFKC", text).replace("\r\n", "\n")


def parse_markdown(text: str, fallback_title: str) -> ParsedDoc:
    text = _norm(text)
    meta: dict = {}
    fm = _FRONT_MATTER_RE.match(text)
    if fm:
        meta = yaml.safe_load(fm.group(1)) or {}
        text = text[fm.end():]
    title = meta.get("title")
    m = re.match(r"\s*#\s+(.+?)\s*\n", text)
    if m:  # the H1 is the title, not a section
        title = title or m.group(1).strip()
        text = text[m.end():]
    return ParsedDoc(title=str(title or fallback_title), markdown=text, source="markdown",
                     source_url=meta.get("source_url"), year=meta.get("year"),
                     authors=list(meta.get("authors") or []))


def parse_text(text: str, fallback_title: str) -> ParsedDoc:
    """Plain text: first line is the title; ALL-CAPS lines are headings."""
    lines = _norm(text).strip().splitlines()
    title = lines[0].strip() if lines else fallback_title
    body = []
    for line in lines[1:]:
        s = line.strip()
        body.append(f"## {s.title()}" if _TXT_HEADING_RE.match(s) else line)
    return ParsedDoc(title=title or fallback_title, markdown="\n".join(body), source="text")


def parse_meeting(d: dict, fallback_title: str) -> ParsedDoc:
    parts = []
    if d.get("attendees"):
        parts.append("## Attendees\n" + ", ".join(d["attendees"]))
    for item in d.get("agenda", []):
        notes = "\n\n".join(f"{n.get('speaker', 'Unknown')}: {n['text']}" for n in item.get("notes", []))
        parts.append(f"## {item['topic']}\n{notes}")
    if d.get("action_items"):
        rows = [f"- {a.get('owner', '?')}: {a['task']}" + (f" (due {a['due']})" if a.get("due") else "")
                for a in d["action_items"]]
        parts.append("## Action Items\n" + "\n".join(rows))
    title = d.get("title") or fallback_title
    if d.get("date"):
        title = f"{title} ({d['date']})"
    return ParsedDoc(title=title, markdown=_norm("\n\n".join(parts)), source="meeting",
                     source_url=d.get("source_url"), authors=list(d.get("attendees") or []))


def parse_chat(d: dict, fallback_title: str) -> ParsedDoc:
    days: dict[str, list[str]] = {}
    for msg in d.get("messages", []):
        ts = str(msg.get("ts", ""))
        day, _, clock = ts.partition("T")
        days.setdefault(day or "undated", []).append(f"[{clock[:5]}] {msg.get('user', '?')}: {msg['text']}")
    channel = d.get("channel", "")
    parts = [f"## {channel} {day}".strip() + "\n" + "\n\n".join(msgs) for day, msgs in days.items()]
    return ParsedDoc(title=d.get("title") or channel or fallback_title, markdown=_norm("\n\n".join(parts)),
                     source="chat", source_url=d.get("source_url"))


def parse_file(path: Path) -> ParsedDoc:
    suffix = path.suffix.lower()
    stem = path.stem.replace("-", " ").replace("_", " ").strip().title()
    if suffix == ".pdf":
        from .pdf_parser import pdf_title, pdf_to_markdown

        return ParsedDoc(title=pdf_title(path) or stem, markdown=pdf_to_markdown(path), source="pdf",
                         paged=True)
    text = path.read_text(encoding="utf-8")
    if suffix in (".md", ".markdown"):
        return parse_markdown(text, stem)
    if suffix == ".txt":
        return parse_text(text, stem)
    if suffix == ".json":
        d = json.loads(text)
        kind = d.get("type")
        if kind == "meeting":
            return parse_meeting(d, stem)
        if kind == "chat":
            return parse_chat(d, stem)
        raise ValueError(f'{path.name}: JSON must have "type": "meeting" or "chat"')
    raise ValueError(f"unsupported file type: {path.suffix} (supported: {sorted(SUPPORTED_SUFFIXES)})")
