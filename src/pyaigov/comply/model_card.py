"""Model Card documentation for AI governance.

Provides a structured, machine-readable and human-readable representation
of a model's purpose, performance, limitations, and fairness characteristics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ModelCard:
    """A structured model card for AI governance and transparency.

    Not frozen: users build model cards incrementally by setting fields
    after construction (e.g., ``card.fairness_results = report``).

    Attributes
    ----------
    name:
        Model name.
    description:
        Short description of the model.
    version:
        Model version string.
    metrics:
        Dictionary of evaluation metric names to values.
    limitations:
        Known limitations of the model.
    fairness_results:
        Optional fairness evaluation result.  Duck-typed: any object with
        ``to_markdown() -> str`` and ``to_dict() -> dict`` methods works
        (e.g., ``FairnessReport``).  Falls back to ``str()`` if the
        protocol is not satisfied.
    intended_use:
        Description of intended use cases.
    out_of_scope:
        Description of out-of-scope use cases.
    training_data:
        Description of training data.
    eval_data:
        Description of evaluation data.
    """

    name: str
    description: str
    version: str = ""
    metrics: dict[str, float] = field(default_factory=dict)
    limitations: list[str] = field(default_factory=list)
    fairness_results: Any | None = None
    intended_use: str = ""
    out_of_scope: str = ""
    training_data: str = ""
    eval_data: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return a dictionary representation of the model card."""
        d: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "version": self.version,
            "metrics": dict(self.metrics),
            "limitations": list(self.limitations),
            "intended_use": self.intended_use,
            "out_of_scope": self.out_of_scope,
            "training_data": self.training_data,
            "eval_data": self.eval_data,
            "fairness_results": None,
        }
        if self.fairness_results is not None:
            try:
                d["fairness_results"] = self.fairness_results.to_dict()
            except AttributeError:
                d["fairness_results"] = str(self.fairness_results)
        return d

    def to_markdown(self) -> str:
        """Render the model card as a Markdown document."""
        lines: list[str] = [
            f"# Model Card: {self.name}",
            "",
            "## Model Details",
            "",
            f"**Description:** {self.description}",
        ]
        if self.version:
            lines.append(f"**Version:** {self.version}")
        lines.append("")

        if self.intended_use or self.out_of_scope:
            lines.append("## Intended Use")
            lines.append("")
            if self.intended_use:
                lines.append(f"**Intended use:** {self.intended_use}")
            if self.out_of_scope:
                lines.append(f"**Out of scope:** {self.out_of_scope}")
            lines.append("")

        if self.metrics:
            lines.append("## Metrics")
            lines.append("")
            for metric, value in self.metrics.items():
                lines.append(f"- **{metric}:** {value}")
            lines.append("")

        if self.limitations:
            lines.append("## Limitations")
            lines.append("")
            for limitation in self.limitations:
                lines.append(f"- {limitation}")
            lines.append("")

        if self.fairness_results is not None:
            lines.append("## Fairness")
            lines.append("")
            try:
                lines.append(self.fairness_results.to_markdown())
            except AttributeError:
                lines.append(str(self.fairness_results))
            lines.append("")

        if self.training_data:
            lines.append("## Training Data")
            lines.append("")
            lines.append(self.training_data)
            lines.append("")

        if self.eval_data:
            lines.append("## Evaluation Data")
            lines.append("")
            lines.append(self.eval_data)
            lines.append("")

        return "\n".join(lines)

    def save(self, path: str) -> None:
        """Write the model card as Markdown to the given file path."""
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(self.to_markdown())
