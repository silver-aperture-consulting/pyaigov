"""HuggingFace integration — evaluation helpers for HuggingFace models.

Lazy-imports ``transformers``; raises ``IntegrationError`` if absent.

Install with::

    pip install pyaigov[huggingface]
"""
from __future__ import annotations

from typing import Any


def _require_transformers() -> Any:
    """Return the ``transformers`` module or raise ``IntegrationError``."""
    try:
        import transformers  # type: ignore[import]

        return transformers
    except (ImportError, ModuleNotFoundError):
        from pyaigov.exceptions import IntegrationError

        raise IntegrationError(
            "transformers is not installed. "
            "Install with: pip install pyaigov[huggingface]"
        )


def evaluate_model(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    *,
    max_new_tokens: int = 128,
    guardrails: Any | None = None,
    cost_tracker: Any | None = None,
    feature: str = "huggingface",
) -> list[dict[str, Any]]:
    """Run *prompts* through a HuggingFace text-generation model with governance.

    Parameters
    ----------
    model:
        A HuggingFace ``PreTrainedModel`` (or pipeline).
    tokenizer:
        The corresponding tokenizer.
    prompts:
        List of input prompt strings.
    max_new_tokens:
        Maximum tokens to generate per prompt.
    guardrails:
        Optional ``GuardrailPipeline`` applied to each prompt before inference.
    cost_tracker:
        Optional ``CostTracker`` — records approximate token counts per call.
    feature:
        Label for cost-tracking entries.

    Returns
    -------
    list[dict]
        One entry per prompt with keys ``prompt``, ``output``, ``blocked``.

    Raises
    ------
    IntegrationError
        If ``transformers`` is not installed.
    """
    _require_transformers()
    import torch  # type: ignore[import]

    results: list[dict[str, Any]] = []

    for prompt in prompts:
        blocked = False

        if guardrails is not None:
            gr = guardrails.check_input(prompt)
            if not gr.passed:
                results.append({"prompt": prompt, "output": None, "blocked": True})
                continue

        inputs = tokenizer(prompt, return_tensors="pt")
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.eos_token_id,
            )

        generated = tokenizer.decode(output_ids[0], skip_special_tokens=True)

        if cost_tracker is not None:
            prompt_tokens = inputs["input_ids"].shape[-1]
            completion_tokens = output_ids.shape[-1] - prompt_tokens
            cost_tracker.track(
                model=getattr(model, "name_or_path", "hf-model"),
                prompt_tokens=prompt_tokens,
                completion_tokens=max(0, completion_tokens),
                feature=feature,
            )

        results.append({"prompt": prompt, "output": generated, "blocked": blocked})

    return results
