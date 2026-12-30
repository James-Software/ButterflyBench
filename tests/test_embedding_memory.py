"""How much memory the local embedding model needs for long texts.

Downloads the model (0.7 GB), so it runs only with BUTTERFLYBENCH_MODEL_TESTS=1.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.skipif(not os.environ.get("BUTTERFLYBENCH_MODEL_TESTS"), reason="needs the embedding model")

LIMIT_GB = 8  # half of a GitHub-hosted machine

SCRIPT = """
import resource, sys
from butterflybench.adapters.langmem_adapter import LangMemAdapter

embed = LangMemAdapter(llm="openrouter:none")._embed_fn()
unit = 2**30 if sys.platform == "darwin" else 2**20
for words in (10, 1000, 2000, 4000, 100_000):
    vectors = embed(["memory " * words] * 2)
    assert len(vectors) == 2 and len(vectors[0]) == 1024
    print(words, round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / unit, 2), flush=True)
"""


def test_langmem_embeds_a_very_long_memory_within_the_machine():
    out = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, timeout=900)
    print("words, peak GB:", out.stdout.replace("\n", "; "))
    assert out.returncode == 0, out.stderr[-2000:]
    assert float(out.stdout.split()[-1]) < LIMIT_GB
