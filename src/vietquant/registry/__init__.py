"""A public, git-hostable research registry of verified Research Cards.

``store`` admits, verifies, lists and reproduces cards; ``site`` builds the static website.
See ``docs/registry.md``.
"""

from vietquant.registry.store import (
    SCHEMA,
    NotReproducible,
    RegistryError,
    ReproResult,
    add_card,
    card_badges,
    list_cards,
    load_registry_card,
    read_reproductions,
    record_reproduction,
    reproduce_card,
    verify_registry,
)

__all__ = [
    "SCHEMA",
    "NotReproducible",
    "RegistryError",
    "ReproResult",
    "add_card",
    "build_site",
    "card_badges",
    "list_cards",
    "load_registry_card",
    "read_reproductions",
    "record_reproduction",
    "reproduce_card",
    "verify_registry",
]


def __getattr__(name: str):
    if name == "build_site":
        from vietquant.registry.site import build_site

        return build_site
    raise AttributeError(name)
