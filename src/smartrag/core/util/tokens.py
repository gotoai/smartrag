"""Token counts, estimated until the embedding model's own tokenizer is available.

Japanese characters count 1/1.5 token each and other characters 1/4, which errs towards
smaller chunks. `TOKEN_ESTIMATOR` is part of the pipeline version hash.
"""

from __future__ import annotations

import math
import re

TOKEN_ESTIMATOR = "chars-v1"
_CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿豈-﫿＀-￯]")


def estimate_tokens(text: str) -> int:
    cjk = len(_CJK.findall(text))
    return max(1, math.ceil(cjk / 1.5 + (len(text) - cjk) / 4))
