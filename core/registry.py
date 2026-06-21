"""
Module registry — maps module names to their BaseModule instances.

Modules register themselves at startup (main.py calls registry.register()).
inference.run() then calls registry.all_modules() to gather context from
every registered parameter source (weather, soil, etc.).

Adding a new data source = create a BaseModule subclass + one registry.register() call.
"""

from modules.base import BaseModule

_registry: dict[str, BaseModule] = {}


def register(module: BaseModule) -> None:
    """Add a module instance to the registry under its name attribute."""
    _registry[module.name] = module


def get(name: str) -> BaseModule | None:
    """Return the registered module for the given name, or None if not found."""
    return _registry.get(name)


def all_modules() -> list[BaseModule]:
    """Return all registered module instances (order matches registration order)."""
    return list(_registry.values())
