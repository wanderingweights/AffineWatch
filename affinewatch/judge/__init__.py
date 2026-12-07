"""LLM judging: two open-model judges rule on test questions, suspect keys, passes that differ from the key in form,
and training files. Their verdicts are published as ``Core.judge`` beside the mechanical metrics, never mixed into them.

``schema`` holds the published data models and imports nothing else from the package (``affinewatch.models`` imports
it), so importing this package stays cheap and free of cycles. Run: ``python3 -m affinewatch judge``.
"""
