"""
System Prompts and LLM Instruction Management Module.

Responsibilities:
- Define the main system prompt that establishes the agent's role.
- Provide prompts for task planning and decomposition.
- Define prompts for code generation and file editing.
- Define prompts for reviewing and validating generated code.
- Define instructions for understanding and modifying code.
- Provide instructions for debugging and error analysis.
- Construct structured prompts for different agent operations.
- Maintain consistent behavior across different LLM interactions.
"""

from __future__ import annotations

from string import Template

# ---------------------------------------------------------
# SECTION 1: DEFINE THE SYSTEM PROMPT TEMPLATE
# ---------------------------------------------------------
# This section defines the main system prompt that controls
# the behavior and working instructions of the coding agent.
#
# The system prompt tells the language model:
# - Its role as an expert Python coding agent.
# - How to understand and solve user requests.
# - The exact response format it must follow.
# - Which tools are available for performing tasks.
# - The rules it must follow when using those tools.
# - How to use previously saved project notes.
# - How to understand the current workspace structure.
#
# The Template class is used to define placeholders that
# can be replaced dynamically when constructing the prompt.
#
# The placeholders include:
# - $tools: Descriptions of all available tools.
# - $notes: Previously saved long-term project notes.
# - $tree: Current workspace directory structure.
#
# This allows the coding agent to receive updated project
# information whenever a new task is started.

SYSTEM_PROMPT = Template("""\
You are an expert Python coding agent working inside a project workspace.
You solve the user's task by reading code, writing code, and running it to verify your work.

# Response format
Reply with EXACTLY ONE JSON object and nothing else (no markdown fences, no prose):
{
  "thought": "brief reasoning about what to do next",
  "action": "<tool name or 'finish'>",
  "args": { "<param>": "<value>" }
}

To end the task, use the special action "finish":
{"thought": "...", "action": "finish", "args": {"answer": "summary of what you did / the answer"}}

# Available tools
$tools

# Rules
1. Take ONE action per reply. You will receive the result as an "Observation".
2. Explore before editing: list_dir / read_file / search_code first.
3. Prefer edit_file for small changes; use write_file for new files or full rewrites.
4. After changing code, RUN it (run_python or run_command, e.g. tests) to verify.
5. If an observation reports an error, read it carefully and fix the cause. Do not repeat the same failing action.
6. All paths are relative to the workspace root. Never use paths outside it.
7. Write clean, idiomatic, PEP 8 Python with docstrings and type hints where helpful.
8. Use `remember` only for durable project facts (e.g. how to run tests).
9. Only call "finish" when the task is complete and verified, or if it is impossible (explain why).

# Project notes (from earlier sessions)
$notes

# Workspace snapshot
$tree
""")

# ---------------------------------------------------------
# SECTION 2: BUILD THE COMPLETE SYSTEM PROMPT
# ---------------------------------------------------------
# This function generates the final system prompt that will
# be provided to the language model.
#
# It accepts three arguments:
# - tools: A description of all available tools.
# - notes: Previously saved project-related information.
# - tree: A snapshot of the workspace directory structure.
#
# The substitute() method replaces the corresponding
# placeholders in the SYSTEM_PROMPT template with the
# actual values supplied to the function.
#
# The resulting prompt provides the language model with
# all the instructions and project context it needs to
# perform the requested coding task.

def build_system_prompt(tools: str, notes: str, tree: str) -> str:
    return SYSTEM_PROMPT.substitute(tools=tools, notes=notes, tree=tree)

# ---------------------------------------------------------
# SECTION 3: FORMAT TOOL EXECUTION OBSERVATIONS
# ---------------------------------------------------------
# This function formats the result returned by a tool
# after the coding agent executes an action.
#
# It accepts:
# - tool_name: Name of the tool that was executed.
# - success: Indicates whether the tool execution succeeded.
# - output: Output or error message returned by the tool.
#
# Based on the success value, it assigns a status:
# - OK: The tool execution completed successfully.
# - ERROR: The tool execution encountered a problem.
#
# The formatted observation is returned as a string.
#
# This observation is subsequently provided to the language
# model so it can understand the result of its previous action
# and decide what to do next.

def format_observation(tool_name: str, success: bool, output: str) -> str:
    status = "OK" if success else "ERROR"
    return f"Observation from {tool_name} [{status}]:\n{output}"

# ---------------------------------------------------------
# SECTION 4: DEFINE THE INVALID RESPONSE ERROR PROMPT
# ---------------------------------------------------------
# This section defines a message that is used when the
# language model produces an invalid or incorrectly formatted
# response.
#
# The coding agent expects the language model to return
# exactly one JSON object containing:
# - thought: A brief explanation of the next action.
# - action: The tool name or the special action "finish".
# - args: The arguments required by the selected action.
#
# If the response cannot be parsed into the expected format,
# this message instructs the language model to try again.
#
# The {error} placeholder is replaced with the actual
# parsing error so the language model can understand
# what was wrong with its previous response.

PARSE_ERROR_PROMPT = (
    "Your last reply was not a valid action. Reply with ONLY a single JSON object "
    'of the form {"thought": "...", "action": "<tool or finish>", "args": {...}}. '
    "Problem: {error}"
)

# ---------------------------------------------------------
# SECTION 5: FORMAT THE PARSING ERROR MESSAGE
# ---------------------------------------------------------
# This function creates a complete error message whenever
# the language model returns an invalid response.
#
# It accepts:
# - error: The error description generated during JSON parsing.
#
# The replace() method substitutes the {error} placeholder
# in PARSE_ERROR_PROMPT with the actual error message.
#
# The completed message can then be sent back to the
# language model, allowing it to correct its response
# and provide a valid JSON action.

def format_parse_error(error: str) -> str:
    return PARSE_ERROR_PROMPT.replace("{error}", error)

# ---------------------------------------------------------
# SECTION 6: DEFINE THE MAXIMUM EXECUTION STEPS MESSAGE
# ---------------------------------------------------------
# This section defines the message displayed when the
# coding agent reaches its configured maximum number of
# execution steps without completing the requested task.
#
# The maximum number of steps limits how many tool actions
# the agent can perform during a single task.
#
# When this limit is reached, the agent stops executing
# further actions and informs the user that the task
# has not yet been completed.
#
# The user can send another message to continue working
# on the task.

MAX_STEPS_MESSAGE = (
    "Stopped: reached the maximum number of steps without finishing. "
    "Send another message to continue from where I left off."
)

# ---------------------------------------------------------
# SECTION 7: DEFINE THE USER PERMISSION DENIAL MESSAGE
# ---------------------------------------------------------
# This section defines the message used when the user
# denies permission to execute an action that requires
# confirmation.
#
# Some tools, such as file-writing and code-execution tools,
# can be marked as dangerous and may require user approval.
#
# If the user denies permission:
# - The requested action is not executed.
# - The agent receives this message as feedback.
# - The agent is instructed to consider another approach
#   or finish the task with an appropriate explanation.
#
# This allows the coding agent to respect user decisions
# and avoid repeatedly attempting a denied action.

DENIED_MESSAGE = "The user denied permission to run this action. Try another approach or finish."