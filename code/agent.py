"""
Execution Loop of the Coding Agent.

Responsibilities:
- Coordinate all components of the coding agent.
- Receive and understand user requests.
- Communicate with the LLM to determine the next action.
- Decide when to plan, use tools, execute commands, or respond.
- Manage the agent's execution loop until the task is completed.
- Handle tool calls and pass results back to the LLM.
- Maintain the current task state and execution progress.
- Decide when the agent has completed a task.
"""