"""Deterministic checks on the repository's public descriptions.

The texts a reader sees before installing must name every supported LLM backend
and must not attribute a capability to a runtime that never demonstrated it. This
module reads repository files only: no network, no server, no live probe.
"""

from __future__ import annotations

from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_LLM_BACKENDS = ("llama.cpp", "Strata", "Radiance")


def _read(relative_path: str) -> str:
    return (_ROOT / relative_path).read_text(encoding="utf-8")


def _lines(relative_path: str, needle: str) -> list[str]:
    return [line for line in _read(relative_path).splitlines() if needle in line]


def _one_line(relative_path: str, needle: str) -> str:
    matches = _lines(relative_path, needle)
    assert len(matches) == 1, f"expected one line with {needle!r} in {relative_path}"
    return matches[0]


def test_readme_service_line_and_routing_bullet_name_every_llm_backend():
    service_line = _one_line("README.md", "**Use llama.cpp")
    routing_bullet = _one_line("README.md", "Route chat to")
    for line in (service_line, routing_bullet):
        for backend in _LLM_BACKENDS:
            assert backend in line, f"{backend} missing from {line!r}"


def test_readme_still_attributes_embeddings_to_llama_cpp_only():
    embedding_bullet = _one_line("README.md", "**Embed documents and queries")
    assert "llama.cpp" in embedding_bullet
    assert "Radiance" not in embedding_bullet


def test_packaging_description_names_every_llm_backend():
    description = _one_line("pyproject.toml", "description = ")
    for backend in _LLM_BACKENDS:
        assert backend in description, f"{backend} missing from {description!r}"


def test_parity_behavior_row_names_every_llm_backend_without_new_claims():
    behavior_row = _one_line("docs/FUNCTIONAL-PARITY.md", "| Contracts and roles |")
    for backend in _LLM_BACKENDS:
        assert backend in behavior_row, f"{backend} missing from {behavior_row!r}"
    assert "Embeddings remain llama.cpp-only." in behavior_row


def test_parity_document_keeps_radiance_embeddings_declared_absent():
    radiance_row = _one_line("docs/FUNCTIONAL-PARITY.md", "| Radiance backend |")
    assert "Embeddings are absent" in radiance_row
