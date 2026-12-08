"""Data Sheet documentation for AI governance.

Provides a structured, machine-readable and human-readable representation
of a dataset's provenance, composition, collection, and ethical considerations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class DataSheet:
    """A structured data sheet for AI dataset governance and transparency.

    Not frozen: users build data sheets incrementally by setting fields
    after construction (e.g., ``ds.source = "Kaggle"``).

    Attributes
    ----------
    name:
        Dataset name.
    description:
        Short description of the dataset.
    source:
        Origin or provider of the dataset.
    size:
        Number of samples in the dataset.
    features:
        List of feature/column names.
    collection_method:
        How the data was collected.
    preprocessing:
        Preprocessing steps applied to the data.
    known_biases:
        Known biases present in the dataset.
    retention_policy:
        Data retention policy.
    """

    name: str
    description: str
    source: str = ""
    size: int = 0
    features: list[str] = field(default_factory=list)
    collection_method: str = ""
    preprocessing: str = ""
    known_biases: list[str] = field(default_factory=list)
    retention_policy: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return a dictionary representation of the data sheet."""
        return {
            "name": self.name,
            "description": self.description,
            "source": self.source,
            "size": self.size,
            "features": list(self.features),
            "collection_method": self.collection_method,
            "preprocessing": self.preprocessing,
            "known_biases": list(self.known_biases),
            "retention_policy": self.retention_policy,
        }

    def to_markdown(self) -> str:
        """Render the data sheet as a Markdown document."""
        lines: list[str] = [
            f"# Data Sheet: {self.name}",
            "",
            "## Dataset Details",
            "",
            f"**Description:** {self.description}",
        ]
        if self.source:
            lines.append(f"**Source:** {self.source}")
        if self.size:
            lines.append(f"**Size:** {self.size} samples")
        lines.append("")

        if self.features:
            lines.append("## Features")
            lines.append("")
            for feature in self.features:
                lines.append(f"- {feature}")
            lines.append("")

        if self.collection_method:
            lines.append("## Collection Method")
            lines.append("")
            lines.append(self.collection_method)
            lines.append("")

        if self.preprocessing:
            lines.append("## Preprocessing")
            lines.append("")
            lines.append(self.preprocessing)
            lines.append("")

        if self.known_biases:
            lines.append("## Known Biases")
            lines.append("")
            for bias in self.known_biases:
                lines.append(f"- {bias}")
            lines.append("")

        if self.retention_policy:
            lines.append("## Retention Policy")
            lines.append("")
            lines.append(self.retention_policy)
            lines.append("")

        return "\n".join(lines)

    def save(self, path: str) -> None:
        """Write the data sheet as Markdown to the given file path."""
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(self.to_markdown())
