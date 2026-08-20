import pytest

from coursekit.lab import load_lab_implementation


def test_default_loads_reference_solution(monkeypatch) -> None:
    monkeypatch.delenv("TRITON_COURSE_IMPL", raising=False)
    module = load_lab_implementation("labs.lab00_addressing")
    assert module.__name__.endswith(".solution")


def test_can_load_starter(monkeypatch) -> None:
    monkeypatch.setenv("TRITON_COURSE_IMPL", "starter")
    module = load_lab_implementation("labs.lab00_addressing")
    assert module.__name__.endswith(".starter")


def test_explicit_selection_overrides_environment(monkeypatch) -> None:
    monkeypatch.setenv("TRITON_COURSE_IMPL", "solution")
    module = load_lab_implementation("labs.lab00_addressing", "starter")
    assert module.__name__.endswith(".starter")


def test_rejects_unknown_implementation(monkeypatch) -> None:
    monkeypatch.setenv("TRITON_COURSE_IMPL", "mystery")
    with pytest.raises(ValueError, match="starter.*solution"):
        load_lab_implementation("labs.lab00_addressing")
