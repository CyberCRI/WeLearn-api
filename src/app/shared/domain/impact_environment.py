from typing import Annotated

from pydantic import StringConstraints

ImpactEnvironment = Annotated[
    str, StringConstraints(strict=True, pattern=r"^[a-zA-Z0-9_-]{1,64}$")
]
