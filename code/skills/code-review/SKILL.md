---
name: code-review
description: Investigate bugs and review code for correctness, regressions, and security issues when the user asks for a code review or bug finding.
---

# Code review

Identify actionable defects in the requested scope. Base findings on implementation details and explain the conditions that trigger each defect.

## Review workflow

1. Identify the requested scope. For a change review, inspect the diff and relevant callers. For a project review, use the structure and file outlines to locate important behavior.
2. Read the relevant implementations and callers. Use line ranges or search when output is truncated. Track the files and ranges already inspected.
3. Trace inputs, state changes, error paths, and boundary cases. Check whether a suspected defect is reachable before reporting it.
4. Use available checks when appropriate and authorized. Record the command and result. If execution is unavailable, state the limits of the review.
5. Finish with findings ordered by impact. For each, include the file and line, triggering conditions, and likely effect. If no defects are confirmed, say what was reviewed and what remains uncertain.

If a duplicate read is skipped, use the earlier observation or request a specific missing range. Avoid repeating a blocked call. Treat tool errors as tool feedback until the code provides evidence of a defect.
