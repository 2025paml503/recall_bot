"""Tests for the semantic-fact parser (robust to small-model JSON)."""
from __future__ import annotations

from src.extraction import parse_facts


def test_canonical_form():
    out = parse_facts({"facts": [{"key": "city", "value": "Pune",
                                  "action": "add"}]})
    assert out == [{"key": "city", "value": "Pune", "action": "add"}]


def test_field_name_as_key():
    # what llama3.2 actually returned
    out = parse_facts({"facts": [
        {"name": "Deepak Garg", "value": "Deepak Garg", "action": "add"},
        {"city": "Pune", "value": "Pune", "action": "add"}]})
    keys = {r["key"]: r["value"] for r in out}
    assert keys == {"name": "Deepak Garg", "city": "Pune"}


def test_empty_for_filler():
    assert parse_facts({"facts": []}) == []


def test_bare_list_and_dedup():
    out = parse_facts([{"insurance": "INS-GOLD"}, {"insurance": "INS-GOLD"}])
    assert out == [{"key": "insurance", "value": "INS-GOLD", "action": "add"}]


def test_key_cleaned():
    out = parse_facts({"facts": [{"key": "Preferred Time", "value": "evening"}]})
    assert out[0]["key"] == "preferred_time"
