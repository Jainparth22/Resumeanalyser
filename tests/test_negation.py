import pytest

from resume_analyser.negation import strip_negated
from resume_analyser.taxonomy import load_default_taxonomy


def skills(text):
    return load_default_taxonomy().confirmed_skills(strip_negated(text))


@pytest.mark.parametrize("text", [
    "I have no experience with PyTorch or Docker.",
    "Never used Docker.",
    "Not familiar with PyTorch, Docker",
    "No prior hands-on experience in Docker.",
])
def test_negated_skills_are_not_credited(text):
    assert not {"Docker", "PyTorch"} & skills(text)


def test_only_the_negated_clause_is_removed():
    assert skills("No experience in Docker, but strong PyTorch work.") == {"PyTorch"}
    assert skills("Never used PyTorch. Deployed services with Docker.") == {"Docker"}


@pytest.mark.parametrize("text", [
    "Shipped releases without downtime using Docker.",
    "Not only experienced in Docker but also PyTorch.",
    "Reduced costs with no extra servers by using Docker.",
])
def test_ordinary_uses_of_no_and_not_are_kept(text):
    assert "Docker" in skills(text)
