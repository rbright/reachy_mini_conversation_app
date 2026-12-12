from enum import Enum


class ToolState(Enum):
    """Status of a background tool."""

    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class SystemTool(Enum):
    """System tools are tools that are used to manage the background tool manager."""

    TASK_STATUS = "task_status"
    TASK_CANCEL = "task_cancel"


SYSTEM_TOOL_NAMES = frozenset(tool.value for tool in SystemTool)

# The dispatcher returns this error for a cancelled tool; the background manager maps it to CANCELLED.
TOOL_CANCELLED_ERROR = "Tool cancelled"
