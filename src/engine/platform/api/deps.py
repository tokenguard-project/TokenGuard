from typing import Annotated

from fastapi import Depends
from sqlalchemy.orm import Session

from src.engine.platform.storage.database import get_db as _get_db

DbSession = Annotated[Session, Depends(_get_db)]
