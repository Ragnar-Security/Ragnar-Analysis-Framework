from __future__ import annotations

import pytest

from ragnar_analysis_framework import registry


def test_register_and_resolve():
    reg = registry.Registry()

    @reg.register("model", "dummy")
    class Dummy:
        pass

    assert reg.resolve("model", "dummy") is Dummy


def test_duplicate_name_fails_fast():
    reg = registry.Registry()

    @reg.register("model", "dup")
    class A:
        pass

    with pytest.raises(registry.RegistryError):

        @reg.register("model", "dup")
        class B:
            pass


def test_unknown_name_raises():
    reg = registry.Registry()
    with pytest.raises(registry.RegistryError):
        reg.resolve("model", "nope")


def test_list_category():
    reg = registry.Registry()

    @reg.register("representation", "vec")
    class V:
        pass

    assert "vec" in reg.list("representation")


def test_entry_point_discovery(monkeypatch):
    import importlib.metadata as md

    from ragnar_analysis_framework import registry as r

    class FakeEP:
        name = "ext-model"

        def load(self):
            class ExtModel:
                pass

            return ExtModel

    def fake_eps(group=None):
        return [FakeEP()] if group == "raf.model" else []

    monkeypatch.setattr(md, "entry_points", fake_eps)
    reg = r.Registry()
    reg.discover_entry_points()
    assert "ext-model" in reg.list("model")


# ---------------------------------------------------------------------------
# transactional discovery: one bad EP must not block the rest
# ---------------------------------------------------------------------------


def test_discovery_skips_failing_ep_and_succeeds_for_good_one(monkeypatch):
    """A raising entry point must be skipped; the good one must still register.

    Also verifies that a second `resolve` call does not re-run discovery
    (i.e. `_discovered` is set even on partial failure).
    """
    import importlib.metadata as md

    from ragnar_analysis_framework import registry as r

    class GoodEP:
        name = "good-model"

        def load(self):
            class GoodModel:
                pass

            return GoodModel

    class BadEP:
        name = "bad-model"

        def load(self):
            raise ImportError("simulated bad plugin")

    def fake_eps(group=None):
        if group == "raf.model":
            return [GoodEP(), BadEP()]
        return []

    monkeypatch.setattr(md, "entry_points", fake_eps)
    reg = r.Registry()

    # First resolve triggers discovery — must not raise despite bad EP.
    result = reg.resolve("model", "good-model")
    assert result.__name__ == "GoodModel"

    # Second resolve must NOT re-run discovery (discovered flag was set).
    # We verify this by checking bad-model was never registered (not just
    # absent because it raised — it's absent AND no second attempt occurred).
    with pytest.raises(r.RegistryError):
        reg.resolve("model", "bad-model")

    # _discovered must be True so future resolve() calls skip discovery.
    assert reg._discovered is True


# ---------------------------------------------------------------------------
# reload idempotency: re-registering same class must no-op
# ---------------------------------------------------------------------------


def test_reregistering_same_class_is_noop():
    """Re-registering the exact same class object must succeed silently."""
    from ragnar_analysis_framework import registry as r

    reg = r.Registry()

    @reg.register("model", "idempotent")
    class MyModel:
        pass

    # Same object — must not raise.
    reg.register("model", "idempotent")(MyModel)
    # Still resolves to the original.
    assert reg.resolve("model", "idempotent") is MyModel


def test_reregistering_different_class_still_raises():
    """A genuinely different class under the same name must still raise."""
    from ragnar_analysis_framework import registry as r

    reg = r.Registry()

    @reg.register("model", "conflict")
    class ModelA:
        pass

    with pytest.raises(r.RegistryError):

        @reg.register("model", "conflict")
        class ModelB:
            pass


def test_reload_idempotency_via_qualname(monkeypatch):
    """Simulates importlib.reload: a fresh class at the same module+qualname
    must be accepted as idempotent, not raise RegistryError."""
    from ragnar_analysis_framework import registry as r

    reg = r.Registry()

    class OriginalModel:
        pass

    OriginalModel.__module__ = "mypackage.models"
    OriginalModel.__qualname__ = "OriginalModel"

    reg.register("model", "reloaded")(OriginalModel)

    # Simulate reload: a new class object with same module+qualname.
    class ReloadedModel:
        pass

    ReloadedModel.__module__ = "mypackage.models"
    ReloadedModel.__qualname__ = "OriginalModel"

    # Must not raise.
    reg.register("model", "reloaded")(ReloadedModel)


# ---------------------------------------------------------------------------
# discovery collision regression: pre-registered object wins,
#           good non-colliding EP still registers, _discovered is set
# ---------------------------------------------------------------------------


def test_discovery_collision_skips_colliding_ep_and_registers_good_one(monkeypatch):
    """A discovery EP that collides with a pre-registered object must be
    skipped (logged); the non-colliding EP must still register; the
    pre-registered object must remain bound; and _discovered must be True.

    This exercises the except branch inside discover_entry_points so the
    # pragma: no cover tag on that branch can be removed.
    """
    import importlib.metadata as md

    from ragnar_analysis_framework import registry as r

    # Pre-register an object under ("model", "pre-registered").
    reg = r.Registry()

    class PreRegistered:
        pass

    reg.register("model", "pre-registered")(PreRegistered)

    # EP that tries to register a DIFFERENT object under the same name.
    class CollidingEP:
        name = "pre-registered"

        def load(self):
            class Impostor:
                pass

            return Impostor

    # EP that registers a new, non-colliding name.
    class GoodEP:
        name = "new-model"

        def load(self):
            class NewModel:
                pass

            return NewModel

    def fake_eps(group=None):
        if group == "raf.model":
            return [CollidingEP(), GoodEP()]
        return []

    monkeypatch.setattr(md, "entry_points", fake_eps)

    # discovery must not raise even though CollidingEP collides.
    reg.discover_entry_points()

    # pre-registered object still resolves to the original.
    assert reg.resolve("model", "pre-registered") is PreRegistered

    # good non-colliding EP was registered successfully.
    assert reg.resolve("model", "new-model").__name__ == "NewModel"

    # _discovered is True — future calls skip re-discovery.
    assert reg._discovered is True
