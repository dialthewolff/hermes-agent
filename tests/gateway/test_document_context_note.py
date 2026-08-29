"""Tests for the document context note prepended to user turns with attachments.

A user who attaches a PDF / DOCX in chat used to see the agent treat it as
"unreadable" because the context note told the model to "Ask the user what
they'd like you to do with it" — steering it away from extracting the text it
is perfectly capable of reading. These tests pin the contract:

- text documents: note confirms the (adapter-)inlined content + records path.
- binary documents (PDF/DOCX/…): note tells the agent to extract the text
  itself and never tells it to punt back to the user.
"""

import importlib
from pathlib import Path

import pytest

gateway_run = importlib.import_module("gateway.run")
_build_document_context_note = gateway_run._build_document_context_note
_stage_legal_attachment = gateway_run._stage_legal_attachment


class TestTextDocumentNote:
    @pytest.mark.parametrize("mtype", ["text/plain", "text/markdown", "text/csv"])
    def test_text_note_mentions_included_content_and_path(self, mtype):
        note = _build_document_context_note("notes.txt", "/cache/doc_notes.txt", mtype)
        assert "text document" in note
        assert "notes.txt" in note
        assert "/cache/doc_notes.txt" in note
        assert "included below" in note


class TestBinaryDocumentNote:
    @pytest.mark.parametrize(
        "mtype",
        [
            "application/pdf",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "application/octet-stream",
        ],
    )
    def test_binary_note_guides_extraction(self, mtype):
        note = _build_document_context_note("contract.pdf", "/cache/doc_contract.pdf", mtype)
        # Records the path so the agent can open it.
        assert "/cache/doc_contract.pdf" in note
        # Tells the agent to read it by extracting the text...
        assert "extract" in note.lower()
        # ...and does NOT steer it into punting back to the user (the bug).
        assert "ask the user" not in note.lower()
        assert "paste" in note.lower()


class TestLegalAttachmentStaging:
    def test_pdf_is_copied_to_the_approved_root(self, tmp_path, monkeypatch):
        source = tmp_path / "court-order.pdf"
        source.write_bytes(b"%PDF-1.4 test")
        root = tmp_path / "approved"
        monkeypatch.setenv("HERMES_ATTACHMENT_ROOT", str(root))

        staged = _stage_legal_attachment(str(source))

        assert staged is not None
        staged_path = root / Path(staged).name
        assert staged_path.read_bytes() == source.read_bytes()
        assert staged_path.suffix == ".pdf"
        assert staged_path.stat().st_mode & 0o077 == 0

    def test_only_pdf_and_docx_are_staged(self, tmp_path, monkeypatch):
        source = tmp_path / "notes.txt"
        source.write_text("not a legal attachment", encoding="utf-8")
        monkeypatch.setenv("HERMES_ATTACHMENT_ROOT", str(tmp_path / "approved"))

        assert _stage_legal_attachment(str(source)) is None

    def test_staging_fails_closed_without_an_attachment_root(self, tmp_path, monkeypatch):
        source = tmp_path / "court-order.pdf"
        source.write_bytes(b"%PDF-1.4 test")
        monkeypatch.delenv("HERMES_ATTACHMENT_ROOT", raising=False)
        monkeypatch.delenv("HERMES_HOME", raising=False)

        assert _stage_legal_attachment(str(source)) is None
