"""ai-intelligibility: the linguistic features of Clark, Martin & Mahowald (2026),
"Why is AI-generated language so hard to understand?", for your own corpus.

    import ai_intelligibility as aii
    cfg = aii.Config.from_yaml("ai-intelligibility.yaml")
    result = aii.run(cfg)
    result.summary(by="model")
    result.round_trip_contrast(by="model")
"""
__version__ = "0.1.0"

from .config import Config  # noqa: E402
from .io.readers import Document  # noqa: E402
from .result import Result  # noqa: E402
from .runner import GateError, Run, merge_shards, run  # noqa: E402
from .sample import sample_config  # noqa: E402

__all__ = ["Config", "Document", "GateError", "Result", "Run", "merge_shards", "run",
           "sample_config", "__version__"]
