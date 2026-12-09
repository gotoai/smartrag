from __future__ import annotations

import urllib.error
import urllib.request

import pytest


def test_tests_cannot_reach_other_hosts():
    with pytest.raises(urllib.error.URLError):
        urllib.request.urlopen("https://embed.api.gotoai.com/v1/models", timeout=5)
