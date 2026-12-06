"""One read/write context policy. An explicit free-mode choice is authoritative."""
from dataclasses import dataclass


@dataclass(frozen=True)
class WorkContext:
    project: str = ""
    iteration: int = 0

    @property
    def campaign(self):
        return bool(self.project)


def resolve_work_context(owner):
    app = getattr(owner, "app", owner)
    if bool(getattr(app, "campaign_free_mode", False)):
        return WorkContext()
    from .campaign_manager import CAMPAIGN
    project = str(CAMPAIGN.get_active_project_name() or "").strip()
    if not project:
        return WorkContext()
    return WorkContext(project, int(CAMPAIGN.get_current_iteration_num() or 1))


def in_campaign_context(owner):
    return resolve_work_context(owner).campaign


def require_same_context(owner, expected):
    if resolve_work_context(owner) != expected:
        raise ValueError("Zmieniono projekt lub tryb pracy podczas operacji. Wynik nie zostanie przypisany do innego projektu.")
