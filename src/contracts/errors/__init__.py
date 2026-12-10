"""Error contracts: one structured form for failures of any component.

Depends on the Python standard library, ``src.domain`` and the public failure
and identity contracts of the other boundaries; none of them depends on this
package. It catches and converts no exception, retries nothing and recovers
nothing.
"""

from .consistency import validate_error_causes
from .enums import ErrorOrigin, OperationKind
from .failures import ComponentFailure, ExecutionError
from .security import MAX_SUMMARY_LENGTH, reject_sensitive_content, require_summary

__all__ = [
    "MAX_SUMMARY_LENGTH",
    "ComponentFailure",
    "ErrorOrigin",
    "ExecutionError",
    "OperationKind",
    "reject_sensitive_content",
    "require_summary",
    "validate_error_causes",
]
