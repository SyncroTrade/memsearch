"""``title_context``: a chunk is embedded with its file's title in front, and stored as it is."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from memsearch.chunker import document_title, with_title
from memsearch.core import MemSearch

from .test_chunk_mode_plumbing import _run_index
from .test_rekey_unchanged_chunks import make_memsearch, write_note

BODY = "Always draw a high on the wick of the candle."


class _Embedder:
    model_name = "fake"
    dimension = 4
    batch_size = 8

    def __init__(self) -> None:
        self.seen: list[str] = []

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.seen += texts
        return [[float(len(t)), 0.0, 0.0, 0.0] for t in texts]


def _index(tmp_path: Path, text: str, *, title_context: bool, ms: MemSearch | None = None):
    note = write_note(tmp_path / "note.md", text)
    embedder = _Embedder()
    if ms is None:
        ms, _ = make_memsearch([note], embedder)
    ms._embedder, ms._chunk_mode, ms._title_context = embedder, "block", title_context
    asyncio.run(ms.index_file(note))
    return ms, embedder.seen


@pytest.mark.parametrize(
    ("text", "title"),
    [
        ("intro\n\n## Part\n\n# Swing structure \n\n# Later\n", "Swing structure"),
        ("```\n# a comment\n```\n# Real\n", "Real"),
        ("## Only a part\n\ntext\n", ""),
        ("", ""),
    ],
)
def test_document_title_is_the_first_level_1_heading(text: str, title: str) -> None:
    assert document_title(text) == title


def test_a_very_long_title_is_clamped_and_still_not_repeated() -> None:
    long = "x" * 5000
    title = document_title(f"# {long}\n\ntext\n")
    assert len(title.encode()) <= 512
    assert with_title(f"# {long}\nbody", title) == f"# {long}\nbody"


def test_with_title_never_repeats_an_opening_heading() -> None:
    assert with_title(BODY, "Swing structure") == f"Swing structure\n\n{BODY}"
    assert with_title(f"# Swing structure\n{BODY}", "Swing structure") == f"# Swing structure\n{BODY}"
    assert with_title(BODY, "") == BODY


def test_only_the_embedded_text_names_the_title(tmp_path: Path) -> None:
    ms, seen = _index(tmp_path, f"# Swing structure\n\nThe opening.\n\n{BODY}\n", title_context=True)
    assert seen == ["# Swing structure\n\nThe opening.", f"Swing structure\n\n{BODY}"]
    assert BODY in {r["content"] for r in ms._store.all_records()}


def test_off_is_unchanged(tmp_path: Path) -> None:
    _, seen = _index(tmp_path, f"# Swing structure\n\nThe opening.\n\n{BODY}\n", title_context=False)
    assert seen[1] == BODY


def test_switching_or_renaming_re_embeds_and_a_shift_does_not(tmp_path: Path) -> None:
    text = f"# Swing structure\n\nThe opening.\n\n{BODY}\n"
    ms, _ = _index(tmp_path, text, title_context=False)
    assert len(_index(tmp_path, text, title_context=True, ms=ms)[1]) == 2
    assert _index(tmp_path, text, title_context=True, ms=ms)[1] == []
    shifted = text.replace("The opening.", "The opening.\n\nA new line of text.")
    assert _index(tmp_path, shifted, title_context=True, ms=ms)[1] == ["Swing structure\n\nA new line of text."]
    renamed = _index(tmp_path, shifted.replace("Swing", "Fractal"), title_context=True, ms=ms)[1]
    assert f"Fractal structure\n\n{BODY}" in renamed and len(renamed) == 3
    assert len(ms._store.all_records()) == 3


@pytest.mark.parametrize(("flags", "expected"), [((), False), (("--title-context",), True)])
def test_index_flag(monkeypatch, tmp_path: Path, flags: tuple[str, ...], expected: bool) -> None:
    result, instances = _run_index(monkeypatch, tmp_path, *flags)
    assert result.exit_code == 0, result.output
    assert [i.kwargs["title_context"] for i in instances] == [expected]
