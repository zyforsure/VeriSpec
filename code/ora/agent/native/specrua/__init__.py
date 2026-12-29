"""SpecRUA speculative robot-use agents (framework-level reproduction).

Non-invasive hooks + a per-session speculation manager. Inert unless
``SPECRUA_ENABLE=1``; drafter traffic is separate from the target provider.
"""

__all__ = ("hooks",)
