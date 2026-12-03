"""The active commercial policy, shared by retrieval, scoring and recommendation."""

import json
from functools import cache
from importlib.resources import files


@cache
def active_policy() -> dict:
    return json.loads(files("underwriting").joinpath("policy.json").read_text(encoding="utf-8"))


def clause_id(section: str) -> str:
    return f"{active_policy()['version']}#{section}"
