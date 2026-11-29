"""Drop statements of what a candidate has NOT done before matching skills.

Without this, "no experience with PyTorch or Docker" credits both skills. The
rule is deliberately narrow: a negating word followed by a word about
experience, removed up to the end of the clause. Other phrasings still slip
through.
"""

import re

_NEGATED = re.compile(
    r"\b(?:no|not|never|without|lack(?:s|ing)?|zero)\b"
    r"(?:\s+(?:any|prior|previous|hands-on|direct|professional|real|yet|actually|been|very|much))*"
    r"\s+(?:experience[d]?|knowledge|exposure|familiarity|familiar|background|proficiency|proficient|"
    r"skilled|used|worked)\b"
    r"(?:(?!\bbut\b|\bhowever\b|\balthough\b|\bthough\b)[^.;\n])*",
    re.IGNORECASE,
)


def strip_negated(text):
    return _NEGATED.sub(" ", text)
