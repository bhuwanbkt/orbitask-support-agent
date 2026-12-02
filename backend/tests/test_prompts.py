"""Prompt template guardrails: immutable versions, valid files, correct selection."""

import json

import pytest

from app.agent import prompts as P


def test_released_versions_are_immutable():
    """tests/prompts.lock pins name@version -> content hash.

    If this fails you edited a released prompt file. Restore it and put the change in a
    NEW version file (copy vN.md to vN+1.md), then run:  python -m app.agent.prompts --lock
    """
    locked = json.loads(P.LOCK_PATH.read_text())
    current = P.lock_contents()
    edited = [k for k, sha in current.items() if k in locked and locked[k] != sha]
    assert not edited, f"released prompt versions were edited in place: {edited}"
    new = sorted(set(current) - set(locked))
    assert not new, f"new prompt versions missing from the lock: {new} (run python -m app.agent.prompts --lock)"
    removed = sorted(set(locked) - set(current))
    assert not removed, f"prompt versions were deleted: {removed}. Keep old versions for evals and rollback."


def test_every_file_loads_and_validates():
    families = P.load_all()
    assert {"router", "answer", "answer_chat_rules", "answer_voice_rules", "grounding_judge",
            "voice_instructions"} <= set(families)
    for fam in families.values():
        for p in fam.versions.values():
            assert p.description and p.changelog and p.date
            p.render(**{name: "x" for name in p.inputs})  # every template renders with its declared inputs


def test_render_rejects_wrong_inputs():
    with pytest.raises(P.PromptError):
        P.get("answer").render()
    with pytest.raises(P.PromptError):
        P.get("router").render(unexpected="x")


def test_default_is_latest_and_old_versions_stay_available():
    assert P.select("answer").version == max(P.load_all()["answer"].versions)
    assert P.get("answer", 1).version == 1  # kept for evals and rollback


def test_pin_and_sticky_canary():
    assert P.select("answer", "any", "answer=v1").version == 1
    picks = [P.select("answer", f"session-{i}", "answer=v1+v2:20%").version for i in range(2000)]
    share = picks.count(2) / len(picks)
    assert 0.15 < share < 0.25
    # Sticky: the same session always gets the same version.
    assert len({P.select("answer", "session-42", "answer=v1+v2:50%").version for _ in range(20)}) == 1


@pytest.mark.parametrize("bad", ["answer", "answer=2", "answer=v9", "nope=v1", "answer=v1+v2:150%"])
def test_invalid_specs_are_rejected(bad):
    P.parse_spec.cache_clear()
    with pytest.raises(P.PromptError):
        P.parse_spec(bad)


def test_refs_are_unique():
    refs = [p.ref for f in P.load_all().values() for p in f.versions.values()]
    assert len(refs) == len(set(refs))
