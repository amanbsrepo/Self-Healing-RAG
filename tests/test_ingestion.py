from dataclasses import replace
from io import BytesIO

import pytest
from PyPDF2 import PdfWriter
from PyPDF2.generic import DecodedStreamObject, DictionaryObject, NameObject

from self_healing_rag.config import Settings
from self_healing_rag.ingestion import Upload, scan_local_corpus, stage_uploads


@pytest.fixture
def settings(tmp_path):
    documents = tmp_path / "documents"
    documents.mkdir()
    return Settings(data_dir=tmp_path, documents_dir=documents, corpus_id="test-corpus")


def upload(name, data):
    return Upload(name, BytesIO(data))


@pytest.mark.parametrize("name", [
    "../outside.md", "/absolute.md", "dir/sub.md", r"dir\sub.md", "C:drive.md",
    "folder\uff0fescape.md", ".hidden.md", "nul.txt", "bad\x00.md",
])
def test_upload_paths_must_be_plain_filenames(settings, name):
    batch = stage_uploads(settings, [upload(name, b"Synthetic text.")], ())
    assert [(item.status, item.code) for item in batch.results] == [("rejected", "unsafe_name")]
    assert not batch.documents
    assert not list((settings.corpus_root / settings.corpus_id).iterdir())


def test_upload_checks_duplicates_and_name_collisions(settings):
    batch = stage_uploads(settings, [
        upload("Manual.md", b"Original instructions."),
        upload("Copy.txt", b"Original instructions."),
        upload("Ｍanual.md", b"Different instructions."),
    ], ())
    original, duplicate, collision = batch.results
    assert original.status == "accepted"
    assert duplicate.status == "duplicate" and duplicate.document_id == original.document_id
    assert collision.code == "collision"
    assert len(batch.documents) == 1
    assert batch.documents[0].filename == "Manual.md"


def test_oversized_empty_malformed_and_unsupported_files_are_reported(settings, caplog):
    secret = "SYNTHETIC_NON_DISCLOSURE_MARKER"
    settings = replace(settings, max_upload_bytes=48, max_extracted_chars=20)
    batch = stage_uploads(settings, [
        upload("oversize.txt", b"x" * 49),
        upload("empty.md", b"  \n"),
        upload("binary.md", b"\xff" + secret.encode()),
        upload("broken.pdf", b"%PDF-1.7\n" + secret.encode()),
        upload("unknown.exe", b"ignored"),
        upload("text-limit.txt", b"x" * 21),
    ], ())
    assert [item.code for item in batch.results] == [
        "too_large", "empty", "malformed", "malformed", "unsupported_type", "text_limit",
    ]
    assert not batch.documents
    assert secret not in caplog.text
    assert all(secret not in item.message for item in batch.results)


def test_corpus_limits_and_enabled_extensions(settings):
    settings = replace(settings, supported_file_types=(".md",), max_corpus_documents=1)
    batch = stage_uploads(settings, [
        upload("one.md", b"A first document."),
        upload("two.md", b"A different document."),
        upload("ignored.txt", b"Text support is disabled."),
    ], ())
    assert [item.code for item in batch.results] == ["accepted", "corpus_limit", "unsupported_type"]


def test_local_import_skips_symlinks_and_preserves_valid_documents(settings, tmp_path):
    outside = tmp_path / "outside.md"
    outside.write_text("External synthetic marker.")
    (settings.documents_dir / "linked.md").symlink_to(outside)
    (settings.documents_dir / "safe.txt").write_text("This file belongs to the corpus.")
    batch = scan_local_corpus(settings)
    assert [(item.filename, item.code) for item in batch.results] == [
        ("linked.md", "unreadable"), ("safe.txt", "accepted"),
    ]
    assert [doc.filename for doc in batch.documents] == ["safe.txt"]

    linked_root = tmp_path / "linked-root"
    linked_root.symlink_to(settings.documents_dir, target_is_directory=True)
    rejected = scan_local_corpus(replace(settings, documents_dir=linked_root))
    assert rejected.rejected and not rejected.documents


def test_stable_document_ids_and_page_local_chunks(settings):
    settings = replace(settings, chunk_size_words=8, chunk_overlap_words=2)
    document = settings.documents_dir / "signal-report.md"
    document.write_text("Lighting uses four green flashes. Inspect the amber switch first.")
    initial, = scan_local_corpus(settings).documents

    additional = settings.documents_dir / "a-new.md"
    additional.write_text("An unrelated document sorts earlier.")
    same = next(doc for doc in scan_local_corpus(settings).documents if doc.filename == document.name)
    assert same.id == initial.id
    assert same.chunks == initial.chunks
    assert all(chunk.id.startswith("v2::") and chunk.page == 1 for chunk in same.chunks)
    assert [chunk.ordinal for chunk in same.chunks] == list(range(len(same.chunks)))
    assert all(chunk.content_sha256 == initial.content_sha256 for chunk in same.chunks)
    additional.unlink()
    assert scan_local_corpus(settings).documents[0].chunks == initial.chunks

    document.write_text("The content of the same filename was explicitly changed on disk.")
    updated, = scan_local_corpus(settings).documents
    assert updated.id != initial.id


def make_pdf():
    writer = PdfWriter()
    for text in ("A synthetic first page.", "A synthetic second page."):
        writer.add_blank_page(width=300, height=300)
        page = writer.pages[-1]
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({
                NameObject("/F1"): DictionaryObject({
                    NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"),
                    NameObject("/BaseFont"): NameObject("/Helvetica"),
                }),
            }),
        })
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 20 20 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = stream
    out = BytesIO()
    writer.write(out)
    return out.getvalue()


def test_pdf_worker_preserves_pages_and_enforces_limits(settings):
    data = make_pdf()
    result = stage_uploads(settings, [upload("fixture.pdf", data)], ())
    assert result.results[0].status == "accepted"
    document, = result.documents
    assert [(chunk.page, chunk.ordinal) for chunk in document.chunks] == [(1, 0), (2, 0)]
    assert "second page" in document.chunks[1].text
    limited = stage_uploads(replace(settings, max_pdf_pages=1), [upload("fixture.pdf", data)], ())
    assert limited.results[0].code == "pdf_page_limit"


def test_pdf_worker_timeout_has_a_safe_error(settings, monkeypatch):
    import subprocess

    def time_limit(*args, **kwargs):
        raise subprocess.TimeoutExpired("private details", timeout=kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", time_limit)
    result = stage_uploads(settings, [upload("fixture.pdf", b"%PDF-1.7\nfixture")], ())
    assert result.results[0].code == "pdf_timeout"
    assert "private details" not in result.results[0].message
