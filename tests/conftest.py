import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))


def pytest_collection_modifyitems(config, items):
    from ai_intelligibility import resources as R
    lex = R.lexicons_ok()
    for it in items:
        if "lexicons" in it.keywords and not lex:
            it.add_marker(pytest.mark.skip(reason="WordNet/VerbNet not downloaded "
                                                  "(ai-intelligibility download lexicons)"))
