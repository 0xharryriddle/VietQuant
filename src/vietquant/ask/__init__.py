"""Ask a question, get a Research Card.

``plan_question`` turns a question (Vietnamese or English) into a pre-registered
:class:`ResearchPlan`: a falsifiable hypothesis, the rejection rule, the data, the tool steps and
the trial budget.  ``run_plan`` executes it through the MCP research session and a study and
returns an :class:`AskResult` whose card is sealed and reproducible; ``ask`` does both.
See ``docs/ask.md``.
"""

from vietquant.ask.plan import AskError, DataSpec, ResearchPlan, plan_command, plan_question
from vietquant.ask.run import AskResult, ask, run_plan

__all__ = [
    "AskError",
    "AskResult",
    "DataSpec",
    "ResearchPlan",
    "ask",
    "plan_command",
    "plan_question",
    "run_plan",
]
