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