"""
Conversation Memory and Interaction History Module.

Responsibilities:
- Store conversation messages between the user and agent.
- Maintain previous user requests and agent responses.
- Retrieve relevant conversation history when needed.
- Preserve important information across multiple interactions.
- Manage short-term and long-term memory.
- Summarize older conversations to reduce token usage.
- Store task history and previously completed operations.
- Provide relevant memories to the agent when generating responses.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from config import MemoryConfig

# ---------------------------------------------------------
# SECTION 1: DEFINE THE MEMORY MESSAGE DATA STRUCTURE
# ---------------------------------------------------------
# This dataclass represents an individual message stored
# in the coding agent's conversation history.
#
# Each message contains:
# - role: Identifies the sender of the message, such as
#   "user" or "assistant".
# - content: Contains the actual text of the message.
# - is_task: Indicates whether the message represents the
#   user's original task or request.
# - timestamp: Records when the message was created.
#
# The is_task attribute helps the ContextManager identify
# and preserve the user's actual task when older conversation
# messages are removed to save context space.
#
# The timestamp is automatically generated using the
# current system time whenever a MemoryMessage is created.

@dataclass
class MemoryMessage:
    role: str                 # "user" | "assistant"
    content: str
    is_task: bool = False     # True for the user's actual request (pinned in context)
    timestamp: float = field(default_factory=time.time)

    def to_llm(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}

# ---------------------------------------------------------
# SECTION 2: DEFINE CONVERSATION MEMORY
# ---------------------------------------------------------
# This class manages the conversation history of the
# current coding agent session.
#
# It stores messages exchanged between the user and the
# assistant in chronological order.
#
# Its main responsibilities include:
# - Adding new messages to the conversation history.
# - Providing access to previously stored messages.
# - Identifying the most recent user task.
# - Clearing the conversation history.
# - Returning the total number of stored messages.
#
# ConversationMemory only manages the current session.
# Unlike LongTermMemory, it does not save messages to disk.

class ConversationMemory:
    """Ordered history of the current session."""

    def __init__(self) -> None:
        self._messages: list[MemoryMessage] = []

    def add(self, role: str, content: str, is_task: bool = False) -> None:
        self._messages.append(MemoryMessage(role, content, is_task))

    @property
    def messages(self) -> list[MemoryMessage]:
        return list(self._messages)

    def last_task_index(self) -> int | None:
        for i in range(len(self._messages) - 1, -1, -1):
            if self._messages[i].is_task:
                return i
        return None

    def clear(self) -> None:
        self._messages.clear()

    def __len__(self) -> int:
        return len(self._messages)

# ---------------------------------------------------------
# SECTION 3: DEFINE LONG-TERM MEMORY
# ---------------------------------------------------------
# This class manages persistent notes that can be retained
# between different coding agent sessions.
#
# Unlike ConversationMemory, which stores messages exchanged
# during the current session, LongTermMemory stores a smaller
# collection of important information as notes.
#
# These notes are stored in a JSON file inside the configured
# memory directory of the project workspace.
#
# Its main responsibilities include:
# - Loading previously saved notes when the agent starts.
# - Adding new notes to long-term memory.
# - Preventing duplicate or empty notes.
# - Limiting the total number of stored notes.
# - Saving updated notes to a JSON file.
# - Clearing all stored notes when requested.
# - Providing notes in a readable text format for the LLM.
#
# The class also respects the persist configuration setting,
# allowing long-term memory storage to be disabled.

class LongTermMemory:
    """Small persistent list of notes stored as JSON in the workspace."""

    FILENAME = "notes.json"

    # -----------------------------------------------------
    # SECTION 3.1: INITIALIZE LONG-TERM MEMORY
    # -----------------------------------------------------
    # This constructor initializes the long-term memory system.
    #
    # It performs the following operations:
    # 1. Receives and stores the memory configuration object.
    # 2. Constructs the full path to notes.json inside the
    #    configured memory directory.
    # 3. Initializes an empty list to store memory notes.
    # 4. Calls _load() to retrieve previously saved notes,
    #    if persistent memory is enabled and the file exists.
    #
    # This ensures that previously stored notes are available
    # to the coding agent when a new session starts.

    def __init__(self, config: MemoryConfig) -> None:
        self.config = config
        self._path: Path = config.memory_dir / self.FILENAME
        self._notes: list[str] = []
        self._load()

    # -- persistence ------------------------------------------------------- #

    # -----------------------------------------------------
    # SECTION 3.2: PERSISTENCE HELPER METHODS
    # -----------------------------------------------------
    # This section contains the private methods responsible
    # for loading and saving long-term memory notes.
    #
    # Persistence means storing information on disk so that
    # it remains available even after the application exits.
    #
    # These methods handle:
    # - Reading previously saved notes from a JSON file.
    # - Writing updated notes back to the JSON file.
    #
    # Both methods check whether persistence is enabled
    # before performing filesystem operations.

    def _load(self) -> None:
        if not self.config.persist or not self._path.exists():
            return
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            self._notes = [str(n) for n in data.get("notes", [])]
        except (json.JSONDecodeError, OSError):
            self._notes = []  # corrupt file: start fresh rather than crash

    def _save(self) -> None:
        if not self.config.persist:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(
            json.dumps({"notes": self._notes}, indent=2), encoding="utf-8"
        )

    # -- API --------------------------------------------------------------- #

    # -----------------------------------------------------
    # SECTION 3.3: LONG-TERM MEMORY API METHODS
    # -----------------------------------------------------
    # This section contains the public methods and properties
    # used by the rest of the application to interact with
    # long-term memory.
    #
    # These methods provide a simple interface for:
    # - Adding new memory notes.
    # - Clearing existing notes.
    # - Retrieving the stored notes.
    # - Converting notes into readable text for the LLM.
    #
    # The internal loading and saving operations are handled
    # separately by the private persistence helper methods.

    def add_note(self, note: str) -> None:
        note = note.strip()
        if not note or note in self._notes:
            return
        self._notes.append(note)
        self._notes = self._notes[-self.config.max_notes:]
        self._save()

    def clear(self) -> None:
        self._notes.clear()
        self._save()

    @property
    def notes(self) -> list[str]:
        return list(self._notes)

    def as_text(self) -> str:
        if not self._notes:
            return "(none)"
        return "\n".join(f"- {n}" for n in self._notes)