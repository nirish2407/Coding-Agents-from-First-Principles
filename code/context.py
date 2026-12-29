"""
Project Context and Codebase Context Management Module.

Responsibilities:
- Collect information about the user's project.
- Scan project directories and identify relevant files.
- Build an overview of the project structure.
- Gather relevant source code and configuration information.
- Identify project dependencies and technologies.
- Select relevant files and code sections for the current task.
- Manage context size to stay within LLM token limits.
- Provide the agent with the necessary information to understand
  the existing project before making changes.
"""

from __future__ import annotations

import os
from pathlib import Path

from config import ContextConfig, ToolConfig
from llm import Message
from memory import ConversationMemory, LongTermMemory
from prompts import build_system_prompt
from skills import available_skills

# ---------------------------------------------------------
# SECTION 1: DEFINE THE CONTEXT MANAGER CLASS
# ---------------------------------------------------------
# This class is responsible for managing and preparing all
# the information that the coding agent provides to the LLM.
#
# It combines information from multiple sources:
# - Application context configuration.
# - Project workspace and its file structure.
# - Current conversation history.
# - Long-term memory and previously saved notes.
# - Available tools and their descriptions.
#
# Its main responsibility is to build an organized list of
# messages that can be sent to the language model.
#
# It also ensures that the context does not exceed the
# configured character limit by removing older messages
# when necessary.

class ContextManager:

    # -----------------------------------------------------
    # SECTION 1.1: INITIALIZE THE CONTEXT MANAGER
    # -----------------------------------------------------
    # This constructor initializes the ContextManager and
    # stores the dependencies required to prepare the LLM context.
    #
    # It receives:
    # - config: Settings that control context size and limits.
    # - tool_config: Settings related to the project workspace
    #   and directories that should be ignored.
    # - memory: Stores the messages from the current conversation.
    # - long_term: Stores persistent notes across conversations.
    # - tools_description: A description of the tools available
    #   to the coding agent.
    #
    # Each parameter is assigned to an instance variable so
    # that the other methods in this class can access it.

    def __init__(
        self,
        config: ContextConfig,
        tool_config: ToolConfig,
        memory: ConversationMemory,
        long_term: LongTermMemory,
        tools_description: str,
    ) -> None:
        self.config = config
        self.tool_config = tool_config
        self.memory = memory
        self.long_term = long_term
        self.tools_description = tools_description

    # -----------------------------------------------------
    # SECTION 1.2: TRUNCATE TOOL OBSERVATIONS
    # -----------------------------------------------------
    # This method limits the number of characters retained
    # from a tool's output or observation.
    #
    # It performs the following operations:
    # 1. Retrieves the maximum allowed observation length
    #    from the context configuration.
    # 2. Checks whether the provided text exceeds that limit.
    # 3. If the text is within the limit, returns it unchanged.
    # 4. Otherwise, divides the allowed character limit into
    #    two halves.
    # 5. Preserves the beginning and end of the original text.
    # 6. Inserts a message indicating how many characters
    #    were omitted from the middle.
    #
    # Preserving both the beginning and end helps retain
    # potentially useful information, such as error messages,
    # command output, and final execution results.
    #
    # This prevents excessively large tool outputs from
    # consuming too much of the available conversation context.

    def truncate_observation(self, text: str) -> str:
        limit = self.config.max_observation_chars
        if len(text) <= limit:
            return text
        half = limit // 2
        return f"{text[:half]}\n... [{len(text) - limit} chars omitted] ...\n{text[-half:]}"

    # -----------------------------------------------------
    # SECTION 1.3: GENERATE THE WORKSPACE FILE TREE
    # -----------------------------------------------------
    # This method creates a compact textual representation
    # of the files contained in the agent's project workspace.
    #
    # The workspace structure gives the LLM an overview of
    # the project so it can understand which files are available
    # before deciding what actions to perform.
    #
    # It performs the following operations:
    # 1. Retrieves the root directory of the project workspace.
    # 2. Loads the list of directories that should be ignored.
    # 3. Initializes an empty list to store file paths.
    # 4. Retrieves the maximum number of file entries allowed.
    # 5. Walks through the workspace directory recursively.
    # 6. Filters out ignored directories and sorts the remaining
    #    directory names for consistent output.
    # 7. Calculates each file's path relative to the workspace root.
    # 8. Adds the relative file path to the entries list.
    # 9. Stops collecting files when the configured limit is reached.
    # 10. Adds a message indicating that additional files exist.
    #
    # Finally, it returns all collected file paths as a
    # newline-separated string.
    #
    # If the workspace contains no files, it returns
    # "(empty workspace)" instead.
    #
    # The workspace tree is refreshed whenever this method
    # is called, allowing the LLM to receive an updated
    # overview of the project during agent execution.

    def workspace_tree(self) -> str:
        """Compact list of files in the workspace (refreshed every step)."""
        root: Path = self.tool_config.workspace
        ignored = set(self.tool_config.ignored_dirs)
        entries: list[str] = []
        limit = self.config.tree_max_entries

        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in ignored)
            rel_dir = Path(dirpath).relative_to(root)
            for name in sorted(filenames):
                entries.append(str(rel_dir / name) if str(rel_dir) != "." else name)
                if len(entries) >= limit:
                    entries.append("... (more files not shown)")
                    return "\n".join(entries)
        return "\n".join(entries) or "(empty workspace)"

    def agent_instructions(self) -> str:
        """Load the agent guide and the selected workspace's root guidance."""
        root = self.tool_config.workspace.resolve()
        guide = Path(__file__).resolve().parent / "AGENTS.md"
        sections: list[str] = []
        seen: set[Path] = set()

        for label, path in (
            ("Coding agent guide", guide),
            ("Workspace guidance", root / "AGENTS.md"),
        ):
            resolved = path.resolve()

            if resolved in seen or not resolved.is_file():
                continue

            if label == "Workspace guidance" and not resolved.is_relative_to(root):
                continue

            seen.add(resolved)

            try:
                content = resolved.read_text(encoding="utf-8").strip()
            except (OSError, UnicodeError):
                sections.append(f"{label}: could not read AGENTS.md.")
                continue

            if content:
                sections.append(f"## {label}\n{self.truncate_observation(content)}")

        return "\n\n".join(sections)

    # -----------------------------------------------------
    # SECTION 1.4: BUILD THE LLM CONTEXT
    # -----------------------------------------------------
    # This section contains the main entry point responsible
    # for preparing the complete message history sent to the LLM.
    #
    # The build method combines:
    # - The system prompt containing the agent's instructions.
    # - Available tool descriptions.
    # - Long-term memory notes.
    # - The current project workspace file tree.
    # - Relevant messages from the current conversation.
    #
    # It also manages the context character limit by selecting
    # which conversation messages should be retained.
    #
    # More recent messages are prioritized, while the most
    # recent task message is preserved separately.
    #
    # If older messages are removed, placeholder messages
    # are inserted to indicate that some conversation history
    # has been omitted.

    def build(self) -> list[Message]:
        prompt = build_system_prompt(
            tools=self.tools_description,
            notes=self.long_term.as_text(),
            tree=self.workspace_tree(),
        )
        instructions = self.agent_instructions()
        if instructions:
            prompt += "\n\n" + instructions
        skills = available_skills()
        if skills:
            catalog = "\n".join(f"- {name}: {description}" for name, description in skills.items())
            prompt += (
                "\n\n## Available skills\n"
                "Use load_skill with the name when a skill applies to the task.\n" + catalog
            )
        system = {
            "role": "system",
            "content": prompt,
        }

        history = self.memory.messages
        if not history:
            return [system]

        pinned_idx = self.memory.last_task_index()
        budget = self.config.max_context_chars - len(system["content"])

        keep: set[int] = set()
        if pinned_idx is not None:
            keep.add(pinned_idx)
            budget -= len(history[pinned_idx].content)

        # Walk backwards so the most recent messages survive trimming.
        for i in range(len(history) - 1, -1, -1):
            if i in keep:
                continue
            size = len(history[i].content)
            if size > budget:
                break
            keep.add(i)
            budget -= size

        messages: list[Message] = [system]
        prev = -1
        for i in sorted(keep):
            gap = i - prev - 1
            if gap > 0 and prev >= 0:
                messages.append(self._omitted_note(gap))
            messages.append(history[i].to_llm())
            prev = i
        return messages

    # -----------------------------------------------------
    # SECTION 1.5: CREATE A PLACEHOLDER FOR OMITTED MESSAGES
    # -----------------------------------------------------
    # This static method creates a placeholder message that
    # informs the LLM when some earlier conversation messages
    # have been removed to save context space.
    #
    # It performs the following operations:
    # 1. Receives the number of conversation messages omitted.
    # 2. Creates a message with the "user" role.
    # 3. Adds a note indicating how many earlier messages
    #    were omitted from the conversation history.
    #
    # The returned message helps the LLM understand that
    # the conversation history is incomplete rather than
    # assuming that no earlier messages existed.
    #
    # The method is static because it does not access or modify
    # any instance variables belonging to ContextManager.

    @staticmethod
    def _omitted_note(count: int) -> Message:
        return {
            "role": "user",
            "content": f"[Note: {count} earlier messages were omitted to save context.]",
        }
