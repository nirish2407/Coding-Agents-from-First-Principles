"""
Configuration Management Module.

Responsibilities:
- Store and manage coding agent configuration.
- Load environment variables and API credentials securely.
- Configure LLM providers and model selection.
- Define API parameters such as temperature and token limits.
- Configure project directories and workspace paths.
- Set agent execution limits and timeout values.
- Configure logging, memory, and testing behavior.
- Provide centralized access to application settings.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------
# SECTION 1: DEFINE LANGUAGE MODEL CONFIGURATION
# ---------------------------------------------------------
# This dataclass stores all configuration settings related
# to the language model (LLM) used by the coding agent.
#
# It defines:
# - The LLM provider and model name.
# - The URL of the LLM server.
# - The API key required by providers that use authentication.
# - The temperature controlling the randomness of responses.
# - The maximum time allowed for an LLM request.
# - The context window size requested from Ollama.
#
# Default values are provided so the application can work
# without requiring every setting to be specified manually.

@dataclass
class LLMConfig:
    provider: str = "ollama"            # key in llm.PROVIDERS ("ollama", "custom", ...)
    model: str = "qwen2.5-coder:0.5b"
    base_url: str = "http://localhost:11434"
    api_key: str | None = None          # unused by Ollama, used by the custom API
    temperature: float = 0.1
    timeout: int = 300                  # seconds per request
    num_ctx: int = 8192                 # context window requested from Ollama

# ---------------------------------------------------------
# SECTION 2: DEFINE AGENT CONFIGURATION
# ---------------------------------------------------------
# This dataclass stores the settings that control the behavior
# and execution limits of the coding agent.
#
# It defines:
# - The maximum number of tool-call iterations allowed per task.
# - The maximum number of consecutive malformed LLM replies
#   the agent will tolerate before stopping.
# - Whether user confirmation is required before executing
#   potentially dangerous tools.
# - Whether detailed execution information should be displayed.
#
# These settings help control the agent's execution process
# and provide control over how it interacts with the user.

@dataclass
class AgentConfig:
    max_steps: int = 20                 # max tool-call iterations per task
    max_parse_retries: int = 3          # consecutive malformed replies tolerated
    require_confirmation: bool = False  # ask before running "dangerous" tools
    verbose: bool = True

# ---------------------------------------------------------
# SECTION 3: DEFINE TOOL CONFIGURATION
# ---------------------------------------------------------
# This dataclass stores the configuration settings for the
# tools that the coding agent can use to interact with the
# project workspace and execute development-related tasks.
#
# It defines:
# - The project directory in which the agent is allowed to work.
# - The maximum execution time for commands and Python scripts.
# - The maximum number of characters returned by a tool.
# - The maximum number of search results returned.
# - The list of terminal commands that the agent is allowed to run.
# - The directories that should be ignored during workspace searches.
#
# The workspace defaults to the current working directory.
# The ignored directories help prevent unnecessary files and
# generated data from being included in workspace operations.

@dataclass
class ToolConfig:
    workspace: Path = field(default_factory=lambda: Path.cwd())
    command_timeout: int = 60           # seconds for run_python / run_command
    max_output_chars: int = 6000        # cap on any single tool output
    max_search_results: int = 50
    allowed_commands: tuple[str, ...] = (
        "python", "python3", "pytest", "ruff", "black", "mypy", "flake8",
    )
    ignored_dirs: tuple[str, ...] = (
        ".git", "__pycache__", ".venv", "venv", "env", "node_modules",
        ".mypy_cache", ".pytest_cache", ".ruff_cache", ".agent_memory",
    )

# ---------------------------------------------------------
# SECTION 4: DEFINE CONTEXT CONFIGURATION
# ---------------------------------------------------------
# This dataclass stores the settings that control how much
# information is collected and provided to the language model.
#
# It defines:
# - The maximum number of characters allowed in the complete
#   context sent to the LLM.
# - The maximum number of characters retained from each tool
#   observation in the conversation history.
# - The maximum number of workspace entries included in the
#   project structure snapshot.
#
# These limits help prevent excessive context from being sent
# to the language model and keep the prompt within its available
# context window.

@dataclass
class ContextConfig:
    max_context_chars: int = 24000      # ~6k tokens; tune to your model's window
    max_observation_chars: int = 4000   # tool output kept in history
    tree_max_entries: int = 80          # files shown in the workspace snapshot

# ---------------------------------------------------------
# SECTION 5: DEFINE MEMORY CONFIGURATION
# ---------------------------------------------------------
# This dataclass stores the settings related to the coding
# agent's long-term memory and persistent notes.
#
# It defines:
# - Whether long-term memory should be saved between sessions.
# - The directory where memory files should be stored.
# - The maximum number of notes that can be retained.
#
# By default, memory persistence is enabled, and the memory
# directory is created as a hidden folder named ".agent_memory"
# inside the current working directory.
#
# Using a separate configuration class makes it easier to
# customize memory behavior without changing the agent logic.

@dataclass
class MemoryConfig:
    persist: bool = True
    memory_dir: Path = field(default_factory=lambda: Path.cwd() / ".agent_memory")
    max_notes: int = 50

# ---------------------------------------------------------
# SECTION 6: DEFINE THE MAIN APPLICATION CONFIGURATION
# ---------------------------------------------------------
# This dataclass combines all the individual configuration
# classes into one central configuration object.
#
# It groups the settings into five main categories:
# - llm: Language model and provider settings.
# - agent: Agent execution and behavior settings.
# - tools: Workspace and tool execution settings.
# - context: Context preparation and size limitations.
# - memory: Long-term memory and persistence settings.
#
# Each field uses default_factory to create a separate
# configuration object when a Config instance is initialized.
#
# This allows the rest of the application to access all
# configuration settings through a single Config instance.

@dataclass
class Config:
    llm: LLMConfig = field(default_factory=LLMConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    tools: ToolConfig = field(default_factory=ToolConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)

    @classmethod
    def from_env(cls) -> "Config":
        cfg = cls()
        env = os.environ.get

        cfg.llm.provider = env("AGENT_PROVIDER", cfg.llm.provider)
        cfg.llm.model = env("AGENT_MODEL", cfg.llm.model)
        cfg.llm.base_url = env("AGENT_BASE_URL", cfg.llm.base_url)
        cfg.llm.api_key = env("AGENT_API_KEY", cfg.llm.api_key)
        cfg.llm.temperature = float(env("AGENT_TEMPERATURE", cfg.llm.temperature))
        cfg.llm.num_ctx = int(env("AGENT_NUM_CTX", cfg.llm.num_ctx))

        cfg.agent.max_steps = int(env("AGENT_MAX_STEPS", cfg.agent.max_steps))

        workspace = env("AGENT_WORKSPACE")
        if workspace:
            cfg.set_workspace(Path(workspace))
        return cfg

    def set_workspace(self, path: Path) -> None:
        """Point the agent (and its memory directory) at a project folder."""
        path = path.expanduser().resolve()
        self.tools.workspace = path
        self.memory.memory_dir = path / ".agent_memory"