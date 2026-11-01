"""LLM-as-judge evaluator using litellm (optional dependency).

Install with: pip install pyaigov[llm]
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from typing import Any

from pyaigov.exceptions import IntegrationError
from pyaigov.types import GovernanceResult

# Module-level sentinel so tests can patch it cleanly.
litellm_completion: Any = None


def _ensure_litellm() -> None:
    """Lazy-import litellm; raise IntegrationError if not available."""
    global litellm_completion  # noqa: PLW0603
    if litellm_completion is not None:
        return
    try:
        import litellm  # type: ignore[import]

        litellm_completion = litellm.completion
    except ImportError:
        raise IntegrationError(
            "litellm is required for LlmJudge. "
            "Install with: pip install pyaigov[llm]"
        )


@dataclass(frozen=True, slots=True)
class JudgeResult:
    """Result returned by LlmJudge.evaluate()."""

    score: float | None
    reasoning: str
    criteria_scores: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def to_markdown(self) -> str:
        lines = [
            "## Judge Result",
            "",
            f"- **Score:** {self.score}",
            f"- **Reasoning:** {self.reasoning}",
        ]
        if self.criteria_scores:
            lines.append("- **Criteria Scores:**")
            for k, v in self.criteria_scores.items():
                lines.append(f"  - {k}: {v:.3f}")
        return "\n".join(lines)


class LlmJudge:
    """Evaluates LLM answers using another LLM as judge.

    Requires litellm (``pip install pyaigov[llm]``).

    Args:
        model: LiteLLM model string (default ``"gpt-4o-mini"``).
        rubric: Mapping of criterion name to description. Defaults to a
            built-in rubric scoring relevance, accuracy, completeness, and
            coherence on a 1-5 scale.
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        rubric: dict[str, str] | None = None,
    ) -> None:
        _ensure_litellm()
        self.model = model
        self.rubric = rubric if rubric is not None else self._default_rubric()

    @staticmethod
    def _default_rubric() -> dict[str, str]:
        return {
            "relevance": "How relevant is the answer to the question? (1-5)",
            "accuracy": "How factually accurate is the answer? (1-5)",
            "completeness": "How complete is the answer? (1-5)",
            "coherence": "How coherent and well-structured is the answer? (1-5)",
        }

    def _build_prompt(
        self,
        question: str,
        answer: str,
        reference: str | None,
    ) -> str:
        rubric_text = "\n".join(
            f"- {k}: {v}" for k, v in self.rubric.items()
        )
        ref_section = (
            f"\nReference answer:\n{reference}" if reference else ""
        )
        criteria_keys = list(self.rubric.keys())
        example = {k: 4 for k in criteria_keys}
        example["reasoning"] = "Explanation of scores."
        return (
            f"You are an expert evaluator. Score the following answer "
            f"according to the rubric and return ONLY valid JSON.\n\n"
            f"Question:\n{question}\n\n"
            f"Answer:\n{answer}{ref_section}\n\n"
            f"Rubric:\n{rubric_text}\n\n"
            f"Return JSON with keys {criteria_keys + ['reasoning']}.\n"
            f"Example: {json.dumps(example)}"
        )

    def evaluate(
        self,
        question: str,
        answer: str,
        reference: str | None = None,
    ) -> JudgeResult:
        """Evaluate an answer using the configured LLM.

        Args:
            question: The original question.
            answer: The answer to evaluate.
            reference: Optional reference / ground-truth answer.

        Returns:
            JudgeResult with aggregated score, reasoning, and per-criterion
            scores. On API error, score is None and reasoning contains the
            error message.
        """
        prompt = self._build_prompt(question, answer, reference)
        try:
            response = litellm_completion(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = response.choices[0].message.content
            data = json.loads(raw)
        except Exception as exc:  # noqa: BLE001
            return JudgeResult(
                score=None,
                reasoning=f"Evaluation failed: {exc}",
                criteria_scores={},
            )

        criteria_keys = list(self.rubric.keys())
        raw_scores: dict[str, float] = {}
        for k in criteria_keys:
            try:
                raw_scores[k] = float(data[k])
            except (KeyError, TypeError, ValueError):
                raw_scores[k] = 0.0

        # Normalise from 1-5 to 0-1
        criteria_scores = {k: (v - 1) / 4 for k, v in raw_scores.items()}
        avg_score = (
            sum(criteria_scores.values()) / len(criteria_scores)
            if criteria_scores
            else 0.0
        )
        reasoning = data.get("reasoning", "")

        return JudgeResult(
            score=round(avg_score, 4),
            reasoning=reasoning,
            criteria_scores={k: round(v, 4) for k, v in criteria_scores.items()},
        )
