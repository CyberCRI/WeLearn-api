from typing import Literal, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, model_validator

PrincipalKind = Literal["account", "guest", "unattributed"]


class ImpactAttribution(BaseModel):
    """Identity metadata for an individual environmentally tracked model run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    principal_kind: PrincipalKind
    welearn_user_id: UUID | None = None

    @model_validator(mode="after")
    def validate_identity(self) -> Self:
        if self.principal_kind == "unattributed":
            if self.welearn_user_id is not None:
                raise ValueError("Unattributed runs cannot have a user ID")
        elif self.welearn_user_id is None:
            raise ValueError("Attributed runs need a user ID")
        return self

    def trace_metadata(self) -> dict[str, str]:
        metadata = {"principal_kind": self.principal_kind}
        if self.welearn_user_id is not None:
            metadata["welearn_user_id"] = str(self.welearn_user_id)
        return metadata
