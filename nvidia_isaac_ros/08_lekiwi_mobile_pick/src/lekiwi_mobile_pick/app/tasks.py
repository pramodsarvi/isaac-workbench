"""Task types and outcomes for the fetch & inventory app."""
import dataclasses
import itertools

_ids = itertools.count(1)

FETCH, INVENTORY, GOTO = "fetch", "inventory", "goto"
SUCCESS, FAILED, NOT_FOUND, ESTOPPED, NAV_FAILED, ERROR, CANCELLED = (
    "success", "failed", "not_found", "estopped", "nav_failed", "error", "cancelled")


@dataclasses.dataclass(eq=False)
class Task:
    kind: str                  # fetch | inventory | goto
    place: str                 # where to go / where the object is
    object: str = None         # fetch only (catalog name)
    deliver_to: str = "home"   # fetch only: place name or "home"
    text: str = ""
    id: int = dataclasses.field(default_factory=lambda: next(_ids))

    def as_dict(self):
        return dataclasses.asdict(self)

    def describe(self):
        if self.kind == FETCH:
            return f"fetch {self.object} from {self.place} -> {self.deliver_to}"
        if self.kind == INVENTORY:
            return f"inventory {self.place}"
        return f"go to {self.place}"
