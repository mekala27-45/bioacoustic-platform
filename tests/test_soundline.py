"""Rebuild the portable editor and exercise the actual shipped audio code."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from soundline.build import build

ROOT = Path(__file__).resolve().parents[1]
CI = os.environ.get("GITHUB_ACTIONS") == "true"


def node(*args, source=None):
    if not CI and not shutil.which("node"):
        pytest.skip("Node 20+ is required for the audio suite")
    return subprocess.run(["node", *args], input=source, cwd=ROOT, check=True, encoding="utf-8",
                          stdout=subprocess.PIPE, timeout=60).stdout


def test_portable_build(tmp_path):
    dest = tmp_path / "Soundline.html"
    build(dest)
    page = dest.read_text(encoding="utf-8")
    assert 'worker-src blob:' in page and "connect-src 'none'" in page
    assert "<script src=" not in page and "/* SCRIPT */" not in page
    node("--check", "-", source=page.split("<script>")[1].split("</script>")[0])


def test_audio_suite():
    node("--test", "soundline/check.mjs")


def test_benchmark():
    result = json.loads(node("soundline/benchmark.mjs"))
    assert len(result["runs"]) == 64
    overall = result["overall"]
    assert (overall["tp"], overall["fp"], overall["fn"]) == (172, 9, 20)
    assert result["conditions"]["background"]["recall"] is None


def test_streamlit_download():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    page = AppTest.from_file(str(ROOT / "pages" / "Soundline.py"), default_timeout=30).run()
    assert not page.exception, page.exception
    assert page.title[0].value == "Soundline"


@pytest.mark.skipif(not CI, reason="Uses the hosted Linux image's Chrome and matching ChromeDriver")
def test_editor_in_chrome(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "soundline" / "browser_check.py"),
                    str(tmp_path / "Soundline.html")], cwd=ROOT, check=True, timeout=120)
