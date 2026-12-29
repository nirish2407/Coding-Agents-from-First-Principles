"""
Tool Definitions and Tool Registry Module.

Responsibilities:
- Define all tools available to the coding agent.
- Register tools and make them accessible to the agent.
- Provide tool descriptions and parameter schemas to the LLM.
- Include tools for file operations, code search, terminal commands,
  testing, and code analysis.
- Validate tool arguments before execution.
- Map tool names to their corresponding Python functions.
- Provide a centralized interface for managing available tools.
"""

from __future__ import annotations

import re
import ast
import shlex
import subprocess
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from config import ToolConfig
from memory import LongTermMemory
from skills import load_skill

# ---------------------------------------------------------
# SECTION 1: DEFINE TOOL ERRORS AND RESULTS
# ---------------------------------------------------------
# This section defines the basic error and result structures
# used by the tools throughout the application.
#
# It includes:
# - ToolError: A custom exception used to report expected,
#   user-fixable errors during tool execution.
# - ToolResult: A data class that stores the success status
#   and output returned by a tool.
#
# These structures provide a consistent way to handle
# errors and return execution results across different tools.

class ToolError(Exception):
    """Expected, user-fixable failure (bad path, no match, ...)."""

@dataclass
class ToolResult:
    success: bool
    output: str

# ---------------------------------------------------------
# SECTION 2: DEFINE BASE TOOL CLASSES
# ---------------------------------------------------------
# This section defines the abstract base classes that
# provide common functionality for all tools.
#
# It includes:
# - Tool: The common interface that every tool must follow.
# - WorkspaceTool: A specialized base class for tools that
#   operate on files and directories inside the workspace.
#
# The Tool class defines common attributes such as the tool
# name, description, parameters, and confirmation requirement.
# It also requires every tool to implement its own run() method.
#
# WorkspaceTool provides shared functionality for resolving
# paths, checking workspace boundaries, converting paths
# to relative paths, and identifying ignored directories.
#
# These base classes help maintain consistency and reduce
# code duplication across individual tool implementations.

class Tool(ABC):
    name: str = ""
    description: str = ""
    parameters: dict[str, str] = {}              # param name -> description
    optional_parameters: tuple[str, ...] = ()
    dangerous: bool = False                      # asks for confirmation if enabled

    @abstractmethod
    def run(self, **kwargs: Any) -> ToolResult: ...


class WorkspaceTool(Tool):
    """Tool that operates on files inside the workspace."""

    def __init__(self, config: ToolConfig) -> None:
        self.config = config
        self.root = config.workspace.resolve()

    def resolve(self, path: str) -> Path:
        """Resolve a user path and refuse anything outside the workspace."""
        p = (self.root / str(path)).resolve()
        if p != self.root and not p.is_relative_to(self.root):
            raise ToolError(f"Path '{path}' is outside the workspace.")
        return p

    def rel(self, p: Path) -> str:
        try:
            return str(p.relative_to(self.root)) or "."
        except ValueError:
            return str(p)

    def is_ignored(self, p: Path) -> bool:
        return any(part in self.config.ignored_dirs for part in p.relative_to(self.root).parts)

# ---------------------------------------------------------
# SECTION 3: DEFINE REUSABLE HELPER FUNCTIONS
# ---------------------------------------------------------
# This section contains helper functions that provide
# common functionality required by multiple tools.
#
# It includes:
# - _to_int(): Converts an input value into an integer
#   and handles empty or invalid values.
# - run_process(): Executes an external command as a
#   subprocess and captures its standard output and errors.
#
# The run_process() function also handles execution timeouts
# and missing commands, returning a ToolResult to indicate
# whether the process completed successfully.
#
# These helper functions avoid repeating common logic
# across different tool implementations.

def _to_int(value: Any, name: str) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ToolError(f"'{name}' must be an integer, got {value!r}.") from None


def run_process(cmd: list[str], cwd: Path, timeout: int) -> ToolResult:
    try:
        proc = subprocess.run(
            cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        return ToolResult(False, f"Command timed out after {timeout}s.")
    except FileNotFoundError:
        return ToolResult(False, f"Command not found: {cmd[0]}")

    out = ""
    if proc.stdout:
        out += f"[stdout]\n{proc.stdout}\n"
    if proc.stderr:
        out += f"[stderr]\n{proc.stderr}\n"
    out += f"[exit code: {proc.returncode}]"
    return ToolResult(proc.returncode == 0, out)

# ---------------------------------------------------------
# SECTION 4: IMPLEMENT FILE MANAGEMENT TOOLS
# ---------------------------------------------------------
# This section implements tools that allow the coding agent
# to explore, read, create, modify, and search files inside
# the configured workspace.
#
# All these tools inherit from WorkspaceTool and reuse its
# common functionality for path resolution and workspace checks.
#
# It includes:
# - ListDirectory: Lists files and folders in a directory.
# - ReadFile: Reads a text file and returns numbered lines.
# - WriteFile: Creates a new file or overwrites an existing file.
# - EditFile: Replaces one unique occurrence of specific text.
# - GetFileOutline: Extracts functions and classes from a Python file.
# - SearchCode: Searches Python files using regular expressions.
#
# These tools provide the coding agent with the basic file
# operations required to understand and modify a project.

class ListDirectory(WorkspaceTool):
    name = "list_dir"
    description = "List files and folders in a directory (folders end with '/')."
    parameters = {"path": "Directory relative to workspace (default '.')"}
    optional_parameters = ("path",)

    def run(self, path: str = ".") -> ToolResult:
        d = self.resolve(path)
        if not d.is_dir():
            raise ToolError(f"'{path}' is not a directory.")
        entries = sorted(d.iterdir(), key=lambda e: (not e.is_dir(), e.name.lower()))
        lines = [
            e.name + ("/" if e.is_dir() else "")
            for e in entries
            if e.name not in self.config.ignored_dirs
        ]
        return ToolResult(True, "\n".join(lines) or "(empty directory)")


class ReadFile(WorkspaceTool):
    name = "read_file"
    description = "Read a text file. Output is prefixed with line numbers."
    parameters = {
        "path": "File path relative to workspace",
        "start_line": "First line to read, 1-based (optional)",
        "end_line": "Last line to read, inclusive (optional)",
    }
    optional_parameters = ("start_line", "end_line")

    def run(self, path: str, start_line: Any = None, end_line: Any = None) -> ToolResult:
        f = self.resolve(path)
        if not f.is_file():
            raise ToolError(f"File not found: {path}")
        try:
            lines = f.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            raise ToolError(f"'{path}' is not a UTF-8 text file.") from None

        start = max(_to_int(start_line, "start_line") or 1, 1)
        end = _to_int(end_line, "end_line") or len(lines)
        selected = lines[start - 1:end]
        numbered = "\n".join(f"{i:4d} | {l}" for i, l in enumerate(selected, start))
        return ToolResult(True, numbered or "(empty file)")


class WriteFile(WorkspaceTool):
    name = "write_file"
    description = (
        "Create a file or overwrite it completely with the given content. "
        "Parent folders are created. Python files are syntax-checked."
    )
    parameters = {"path": "File path relative to workspace", "content": "Full file content"}
    dangerous = True

    def run(self, path: str, content: str) -> ToolResult:
        f = self.resolve(path)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(str(content), encoding="utf-8")
        msg = f"Wrote {len(str(content))} chars to {self.rel(f)}."
        if f.suffix == ".py":
            try:
                compile(str(content), str(f), "exec")
            except SyntaxError as e:
                return ToolResult(
                    False, f"{msg}\nWARNING: SyntaxError at line {e.lineno}: {e.msg}. Fix it."
                )
        return ToolResult(True, msg)


class EditFile(WorkspaceTool):
    name = "edit_file"
    description = (
        "Replace one exact occurrence of `old_text` with `new_text` in a file. "
        "`old_text` must match exactly (including whitespace) and be unique. "
        "Prefer this over write_file for small changes."
    )
    parameters = {
        "path": "File path relative to workspace",
        "old_text": "Exact text to find (must occur exactly once)",
        "new_text": "Replacement text",
    }
    dangerous = True

    def run(self, path: str, old_text: str, new_text: str) -> ToolResult:
        f = self.resolve(path)
        if not f.is_file():
            raise ToolError(f"File not found: {path}")
        text = f.read_text(encoding="utf-8")
        count = text.count(str(old_text))
        if count == 0:
            raise ToolError("old_text not found. Use read_file and copy the text exactly.")
        if count > 1:
            raise ToolError(f"old_text occurs {count} times; include more context to make it unique.")
        new = text.replace(str(old_text), str(new_text), 1)
        f.write_text(new, encoding="utf-8")
        msg = f"Edited {self.rel(f)}."
        if f.suffix == ".py":
            try:
                compile(new, str(f), "exec")
            except SyntaxError as e:
                return ToolResult(False, f"{msg}\nWARNING: SyntaxError at line {e.lineno}: {e.msg}.")
        return ToolResult(True, msg)


class GetFileOutline(WorkspaceTool):
    name = "get_file_outline"
    description = "Outline the classes and functions in a Python file, with line numbers."
    parameters = {"path": "Python file path relative to workspace"}

    def run(self, path: str) -> ToolResult:
        f = self.resolve(path)
        if not f.is_file():
            raise ToolError(f"File not found: {path}")
        try:
            tree = ast.parse(f.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError) as e:
            raise ToolError(f"Cannot parse '{path}': {e}") from None

        items: list[str] = []

        def visit(node: ast.AST, depth: int) -> None:
            for child in ast.iter_child_nodes(node):
                child_depth = depth
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    if isinstance(child, ast.ClassDef):
                        kind = "class"
                    elif isinstance(child, ast.AsyncFunctionDef):
                        kind = "async def"
                    else:
                        kind = "def"
                    items.append(f"{'  ' * depth}{kind} {child.name} (line {child.lineno})")
                    child_depth += 1
                visit(child, child_depth)

        visit(tree, 0)
        return ToolResult(True, "\n".join(items) or "No definitions found.")


class SearchCode(WorkspaceTool):
    name = "search_code"
    description = "Regex search across .py files. Returns 'file:line: text' matches."
    parameters = {
        "pattern": "Python regular expression",
        "path": "Directory or file to search (default '.')",
    }
    optional_parameters = ("path",)

    def run(self, pattern: str, path: str = ".") -> ToolResult:
        try:
            rx = re.compile(str(pattern))
        except re.error as e:
            raise ToolError(f"Invalid regex: {e}") from None
        base = self.resolve(path)
        files = [base] if base.is_file() else sorted(base.rglob("*.py"))

        results: list[str] = []
        for f in files:
            if self.is_ignored(f):
                continue
            try:
                for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
                    if rx.search(line):
                        results.append(f"{self.rel(f)}:{n}: {line.strip()}")
                        if len(results) >= self.config.max_search_results:
                            results.append("... (more matches truncated)")
                            return ToolResult(True, "\n".join(results))
            except (UnicodeDecodeError, OSError):
                continue
        return ToolResult(True, "\n".join(results) or "No matches.")


class FindReferences(WorkspaceTool):
    name = "find_references"
    description = (
        "Find lines in Python files that define, use or import a name "
        "(function, class, variable or attribute). Matches by name only, "
        "so unrelated items with the same name are included."
    )
    parameters = {
        "symbol": "Bare name, without dots or parentheses",
        "path": "Directory or file to search (default '.')",
    }
    optional_parameters = ("path",)

    def run(self, symbol: str, path: str = ".") -> ToolResult:
        symbol = str(symbol).strip()
        if not symbol.isidentifier():
            raise ToolError(f"'{symbol}' is not a valid Python name.")

        base = self.resolve(path)
        if not base.exists():
            raise ToolError(f"Path not found: {path}")
        if base.is_file() and base.suffix != ".py":
            raise ToolError(f"'{path}' is not a Python file.")
        files = [base] if base.is_file() else sorted(base.rglob("*.py"))

        results: list[str] = []
        skipped: list[str] = []
        limit = self.config.max_search_results

        for file in files:
            if self.is_ignored(file):
                continue
            try:
                source = file.read_text(encoding="utf-8")
                tree = ast.parse(source)
            except (OSError, ValueError, SyntaxError):
                skipped.append(self.rel(file))
                continue

            matched_lines: set[int] = set()
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    matched = node.name == symbol
                elif isinstance(node, ast.Name):
                    matched = node.id == symbol
                elif isinstance(node, ast.Attribute):
                    matched = node.attr == symbol
                elif isinstance(node, ast.alias):
                    matched = symbol in (node.name, node.asname)
                elif isinstance(node, ast.arg):
                    matched = node.arg == symbol
                else:
                    matched = False

                if matched:
                    matched_lines.add(node.lineno)

            source_lines = source.split("\n")
            for n in sorted(matched_lines):
                results.append(f"{self.rel(file)}:{n}: {source_lines[n - 1].strip()}")

            if len(results) > limit:
                results = results[:limit] + ["... (more matches truncated)"]
                break

        output = "\n".join(results) or f"No references found for '{symbol}'."
        if skipped:
            output += f"\nSkipped unparsable files: {', '.join(skipped)}"
        return ToolResult(True, output)


class GetProjectStructure(WorkspaceTool):
    name = "get_project_structure"
    description = "Generate a project directory tree showing files and folders."
    parameters = {
        "path": "Root directory relative to workspace (default '.')",
        "max_depth": "Maximum directory depth (default 4)",
    }
    optional_parameters = ("path", "max_depth")

    def run(self, path: str = ".", max_depth: Any = 4) -> ToolResult:
        root = self.resolve(path)
        if not root.is_dir():
            raise ToolError(f"'{path}' is not a directory.")

        depth_limit = _to_int(max_depth, "max_depth")
        if depth_limit is None:
            depth_limit = 4
        if depth_limit < 0:
            raise ToolError("max_depth cannot be negative.")

        lines = [root.name + "/"]

        def scan(directory: Path, prefix: str, depth: int) -> None:
            if depth >= depth_limit:
                return

            try:
                entries = sorted(
                    (e for e in directory.iterdir() if e.name not in self.config.ignored_dirs),
                    key=lambda e: (not e.is_dir(), e.name.lower()),
                )
            except OSError:
                lines.append(prefix + "└── [unreadable]")
                return

            for index, entry in enumerate(entries):
                is_last = index == len(entries) - 1
                connector = "└── " if is_last else "├── "
                is_link = entry.is_symlink()
                is_dir = entry.is_dir()
                suffix = "@" if is_link else "/" if is_dir else ""
                lines.append(prefix + connector + entry.name + suffix)

                if is_dir and not is_link:
                    extension = "    " if is_last else "│   "
                    scan(entry, prefix + extension, depth + 1)

        scan(root, "", 0)
        return ToolResult(True, "\n".join(lines))


# ---------------------------------------------------------
# SECTION 5: IMPLEMENT CODE EXECUTION TOOLS
# ---------------------------------------------------------
# This section implements tools that allow the coding agent
# to execute Python scripts and approved terminal commands
# inside the configured workspace.
#
# It includes:
# - RunPython: Executes a Python script using the current
#   Python interpreter and passes any supplied arguments.
# - RunCommand: Executes a command only if it is included
#   in the configured list of allowed commands.
#
# Both tools use the shared run_process() helper to execute
# commands, enforce execution timeouts, and capture output.
#
# These tools allow the agent to run scripts, execute tests,
# and perform approved development tasks.

class RunPython(WorkspaceTool):
    name = "run_python"
    description = "Run a Python script from the workspace and return its output."
    parameters = {
        "path": "Script path relative to workspace",
        "args": "Command-line arguments as one string (optional)",
    }
    optional_parameters = ("args",)
    dangerous = True

    def run(self, path: str, args: str = "") -> ToolResult:
        f = self.resolve(path)
        if not f.is_file():
            raise ToolError(f"File not found: {path}")
        cmd = [sys.executable, str(f), *shlex.split(str(args))]
        return run_process(cmd, self.root, self.config.command_timeout)


class RunCommand(WorkspaceTool):
    name = "run_command"
    description = (
        "Run an allow-listed command (e.g. `pytest -q`, `python -m unittest`, "
        "`ruff check .`, `mypy .`) in the workspace. No shell features (pipes, &&)."
    )
    parameters = {"command": "The command line to run"}
    dangerous = True

    def run(self, command: str) -> ToolResult:
        try:
            parts = shlex.split(str(command))
        except ValueError as e:
            raise ToolError(f"Could not parse command: {e}") from None
        if not parts:
            raise ToolError("Empty command.")
        if parts[0] not in self.config.allowed_commands:
            raise ToolError(
                f"'{parts[0]}' is not allowed. Allowed: {', '.join(self.config.allowed_commands)}"
            )
        if parts[0] in ("python", "python3"):
            parts[0] = sys.executable
        return run_process(parts, self.root, self.config.command_timeout)

# ---------------------------------------------------------
# SECTION 6: IMPLEMENT THE LONG-TERM MEMORY TOOL
# ---------------------------------------------------------
# This section implements a tool that allows the coding agent
# to save important project-related information in long-term memory.
#
# It uses the LongTermMemory class to store notes that remain
# available across different coding agent sessions.
#
# Examples of information that can be saved include:
# - Project-specific coding conventions.
# - Instructions for running tests.
# - Important implementation details.
# - Known issues or project-specific limitations.
#
# This allows the coding agent to retain useful project knowledge
# instead of having to rediscover the same information
# in every new conversation.

class LoadSkill(Tool):
    name = "load_skill"
    description = "Load the instructions for a relevant skill from the available skills list."
    parameters = {"name": "Skill name from the available skills list"}

    def run(self, name: str) -> ToolResult:
        try:
            return ToolResult(True, load_skill(name))
        except ValueError as exc:
            raise ToolError(str(exc)) from None


class Remember(Tool):
    name = "remember"
    description = (
        "Save a short, durable note about this project (conventions, how to run "
        "tests, gotchas). Notes persist across sessions."
    )
    parameters = {"note": "One concise sentence"}

    def __init__(self, long_term: LongTermMemory) -> None:
        self.long_term = long_term

    def run(self, note: str) -> ToolResult:
        self.long_term.add_note(str(note))
        return ToolResult(True, "Note saved.")

# ---------------------------------------------------------
# SECTION 7: IMPLEMENT THE TOOL REGISTRY
# ---------------------------------------------------------
# This section implements the ToolRegistry class, which acts
# as the central manager for all tools available to the
# coding agent.
#
# It is responsible for:
# - Registering tools and storing them by their names.
# - Retrieving tools using their registered names.
# - Providing a list of all available tool names.
# - Generating tool descriptions for the LLM system prompt.
# - Validating the arguments supplied when a tool is called.
# - Executing the requested tool and handling execution errors.
# - Limiting the amount of output returned by each tool.
#
# The registry provides a common interface through which
# the coding agent can discover and execute different tools.

class ToolRegistry:
    def __init__(self, config: ToolConfig) -> None:
        self.config = config
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    @property
    def names(self) -> list[str]:
        return sorted(self._tools)

    def describe(self) -> str:
        """Human/LLM-readable tool catalogue for the system prompt."""
        blocks = []
        for t in self._tools.values():
            params = ", ".join(
                p + ("?" if p in t.optional_parameters else "") for p in t.parameters
            )
            lines = [f"- {t.name}({params}): {t.description}"]
            lines += [f"    {p}: {d}" for p, d in t.parameters.items()]
            blocks.append("\n".join(lines))
        return "\n".join(blocks)

    def execute(self, name: str, args: dict[str, Any]) -> ToolResult:
        tool = self.get(name)
        if tool is None:
            return ToolResult(False, f"Unknown tool '{name}'. Available: {', '.join(self.names)}")

        missing = [
            p for p in tool.parameters
            if p not in tool.optional_parameters and p not in args
        ]
        unknown = [a for a in args if a not in tool.parameters]
        if missing or unknown:
            problems = []
            if missing:
                problems.append(f"missing arguments: {', '.join(missing)}")
            if unknown:
                problems.append(f"unknown arguments: {', '.join(unknown)}")
            return ToolResult(False, f"Bad call to {name}: {'; '.join(problems)}.")

        try:
            result = tool.run(**args)
        except ToolError as e:
            return ToolResult(False, f"Error: {e}")
        except Exception as e:  # never let a tool crash the agent loop
            return ToolResult(False, f"Unexpected {type(e).__name__}: {e}")

        limit = self.config.max_output_chars
        if len(result.output) > limit:
            half = limit // 2
            result.output = (
                result.output[:half]
                + f"\n... [{len(result.output) - limit} chars truncated] ...\n"
                + result.output[-half:]
            )
        return result

# ---------------------------------------------------------
# SECTION 8: BUILD THE DEFAULT TOOL REGISTRY
# ---------------------------------------------------------
# This function creates and initializes the default collection
# of tools that are available to the coding agent.
#
# It performs the following operations:
# 1. Creates a new ToolRegistry using the supplied configuration.
# 2. Initializes all built-in tools required by the coding agent.
# 3. Registers each tool in the registry.
# 4. Returns the completed registry.
#
# The default registry includes tools for:
# - Listing files and directories.
# - Reading file contents.
# - Creating and modifying files.
# - Searching Python source code.
# - Executing Python scripts.
# - Running approved terminal commands.
# - Saving important project information in long-term memory.
#
# This function acts as the central initialization point
# for making all default tools available to the coding agent.

def build_default_registry(config: ToolConfig, long_term: LongTermMemory) -> ToolRegistry:
    registry = ToolRegistry(config)
    for tool in (
        ListDirectory(config),
        ReadFile(config),
        WriteFile(config),
        EditFile(config),
        GetFileOutline(config),
        SearchCode(config),
        FindReferences(config),
        GetProjectStructure(config),
        RunPython(config),
        RunCommand(config),
        LoadSkill(),
        Remember(long_term),
    ):
        registry.register(tool)
    return registry