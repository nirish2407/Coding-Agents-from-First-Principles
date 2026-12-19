"""
Main Entry Point of the Coding Agent.

Responsibilities:
- Initialize the coding agent and its components.
- Load configuration and environment variables.
- Initialize the LLM client, memory, tools, and context manager.
- Accept user input through the command-line interface.
- Pass user requests to the agent for processing.
- Display the agent's responses and execution results.
- Handle application startup, shutdown, and unexpected errors.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from agent import Agent
from config import Config
from context import ContextManager
from llm import LLMError, create_llm_client
from memory import ConversationMemory, LongTermMemory
from tools import build_default_registry

# ---------------------------------------------------------
# SECTION 1: PARSE COMMAND-LINE ARGUMENTS
# ---------------------------------------------------------
# This function defines and parses the arguments that users
# can provide when starting the coding agent from the terminal.
# It allows users to customize the workspace, LLM provider,
# model, API settings, execution limits, and other options.

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Python coding agent")
    p.add_argument("-w", "--workspace", type=Path, help="project folder the agent works in")
    p.add_argument("-t", "--task", help="run a single task and exit")
    p.add_argument("--provider", help="LLM provider: ollama | custom")
    p.add_argument("--model", help="model name")
    p.add_argument("--base-url", help="LLM server URL")
    p.add_argument("--api-key", help="API key (custom provider)")
    p.add_argument("--max-steps", type=int, help="max tool calls per task")
    p.add_argument("--confirm", action="store_true",
                   help="ask before writing files or running code")
    p.add_argument("--no-persist", action="store_true", help="don't save long-term notes")
    p.add_argument("-q", "--quiet", action="store_true", help="only print the final answer")
    return p.parse_args()

# ---------------------------------------------------------
# SECTION 2: BUILD APPLICATION CONFIGURATION
# ---------------------------------------------------------
# This function creates the application's configuration.
# It first loads the default settings and environment variables,
# then overrides individual settings with values provided
# through command-line arguments.
#
# Only settings explicitly provided by the user are overridden.

def build_config(args: argparse.Namespace) -> Config:
    cfg = Config.from_env()
    if args.workspace:
        cfg.set_workspace(args.workspace)
    if args.provider:
        cfg.llm.provider = args.provider
    if args.model:
        cfg.llm.model = args.model
    if args.base_url:
        cfg.llm.base_url = args.base_url
    if args.api_key:
        cfg.llm.api_key = args.api_key
    if args.max_steps:
        cfg.agent.max_steps = args.max_steps
    if args.confirm:
        cfg.agent.require_confirmation = True
    if args.no_persist:
        cfg.memory.persist = False
    if args.quiet:
        cfg.agent.verbose = False
    return cfg

# ---------------------------------------------------------
# SECTION 3: CREATE THE EVENT PRINTER
# ---------------------------------------------------------
# This function creates an event handler that displays the
# agent's internal execution progress in the terminal.
#
# Depending on the event type, it displays:
# - The agent's current reasoning or thought.
# - The tool/action being executed and its arguments.
# - The output returned by the tool.
# - Parsing errors and execution errors.
#
# If verbose mode is disabled, no execution details are printed.

def make_event_printer(verbose: bool):
    def on_event(kind: str, data: dict[str, Any]) -> None:
        if not verbose:
            return
        if kind == "step":
            print(f"\n[{data['n']}] {data['thought']}")
            args = json.dumps(data["args"], ensure_ascii=False)
            print(f"    -> {data['action']}({args[:200]}{'...' if len(args) > 200 else ''})")
        elif kind == "observation":
            out = data["output"]
            preview = out if len(out) <= 600 else out[:600] + "\n    ..."
            mark = "ok" if data["success"] else "ERROR"
            print(f"    <- [{mark}] " + preview.replace("\n", "\n       "))
        elif kind == "parse_error":
            print(f"    !! invalid model reply ({data['error']}); retrying")
        elif kind == "error":
            print(f"    !! {data['message']}")
    return on_event

# ---------------------------------------------------------
# SECTION 4: REQUEST USER PERMISSION
# ---------------------------------------------------------
# This function asks the user for permission before the agent
# performs an action that requires confirmation.
#
# It displays the action name and its arguments, then waits
# for the user to enter 'y' or 'yes'.
# Any other response is treated as a denial.

def ask_permission(action: str, args: dict[str, Any]) -> bool:
    summary = json.dumps(args, ensure_ascii=False)
    answer = input(f"\nAllow {action}({summary[:300]})? [y/N] ").strip().lower()
    return answer in ("y", "yes")

# ---------------------------------------------------------
# SECTION 5: INITIALIZE AND BUILD THE CODING AGENT
# ---------------------------------------------------------
# This function creates and connects all the components
# required by the coding agent.
#
# It initializes:
# - Long-term memory for persistent notes.
# - Conversation memory for the current conversation.
# - The tool registry containing available tools.
# - The context manager that prepares information for the LLM.
# - The language model client.
# - The main Agent instance.
#
# Finally, it returns the agent and both memory objects.

def build_agent(cfg: Config) -> tuple[Agent, ConversationMemory, LongTermMemory]:
    long_term = LongTermMemory(cfg.memory)
    memory = ConversationMemory()
    tools = build_default_registry(cfg.tools, long_term)
    context = ContextManager(cfg.context, cfg.tools, memory, long_term, tools.describe())
    llm = create_llm_client(cfg.llm)
    agent = Agent(
        llm=llm,
        tools=tools,
        context=context,
        memory=memory,
        config=cfg.agent,
        confirm=ask_permission,
        on_event=make_event_printer(cfg.agent.verbose),
    )
    return agent, memory, long_term

# ---------------------------------------------------------
# SECTION 6: INTERACTIVE COMMAND-LINE INTERFACE (REPL)
# ---------------------------------------------------------
# This function starts the interactive terminal interface.
# REPL stands for Read-Eval-Print Loop.
#
# It continuously:
# 1. Reads a task entered by the user.
# 2. Checks whether the input is a special command.
# 3. Sends normal tasks to the coding agent.
# 4. Displays the agent's response.
#
# The user can also reset the conversation, view saved notes,
# or exit the interactive session.

def repl(agent: Agent, memory: ConversationMemory, long_term: LongTermMemory, cfg: Config) -> None:
    print(f"Coding agent | model: {cfg.llm.model} ({cfg.llm.provider}) | "
          f"workspace: {cfg.tools.workspace}")
    print("Commands: /reset  /notes  /exit\n")
    while True:
        try:
            task = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not task:
            continue
        if task in ("/exit", "/quit"):
            return
        if task == "/reset":
            memory.clear()
            print("Conversation cleared.")
            continue
        if task == "/notes":
            print(long_term.as_text())
            continue

        try:
            result = agent.run(task)
        except KeyboardInterrupt:
            print("\nInterrupted.")
            continue
        print(f"\nagent> {result.answer}\n")

# ---------------------------------------------------------
# SECTION 7: MAIN APPLICATION ENTRY POINT
# ---------------------------------------------------------
# This function controls the overall startup and execution
# of the coding agent.
#
# It performs the following operations:
# 1. Reads command-line arguments.
# 2. Builds the application configuration.
# 3. Checks whether the specified workspace exists.
# 4. Initializes the coding agent.
# 5. Runs a single task or starts interactive mode.
#
# It returns an exit code indicating whether the application
# completed successfully or encountered an error.

def main() -> int:
    args = parse_args()
    cfg = build_config(args)

    if not cfg.tools.workspace.is_dir():
        print(f"Workspace not found: {cfg.tools.workspace}", file=sys.stderr)
        return 1

    try:
        agent, memory, long_term = build_agent(cfg)
    except LLMError as e:
        print(e, file=sys.stderr)
        return 1

    if args.task:
        result = agent.run(args.task)
        print(result.answer)
        return 0 if result.success else 2

    repl(agent, memory, long_term, cfg)
    return 0

# ---------------------------------------------------------
# SECTION 8: SCRIPT EXECUTION
# ---------------------------------------------------------
# This condition checks whether the Python file is being
# executed directly or imported as a module by another file.
#
# If executed directly, it calls main() and passes its
# return value to sys.exit(), which terminates the program
# with the corresponding exit code.
#
# If imported by another module, main() is not automatically executed.

if __name__ == "__main__":
    sys.exit(main())