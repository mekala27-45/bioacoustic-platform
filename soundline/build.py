"""Bundle a single offline HTML file from the same modules exercised by Node."""

import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent


def read(name):
    return (HERE / name).read_text(encoding="utf-8")


def script(name):
    return re.sub(r"^export (?=function |const |class )", "", read(name), flags=re.M)


def render():
    worker = script("spectrum.mjs") + """
onmessage = ({data}) => {
  const result = analyze(data);
  postMessage(result, [result.pixels.buffer]);
};
"""
    embed = json.dumps(worker).replace("<", r"\u003c")
    bundle = "\n".join([
        "(() => {", "'use strict';", "const workerSource = " + embed + ";",
        script("audio.mjs"), script("review.mjs"), script("editor.js"), "})();",
    ])
    if "</script" in bundle.lower():
        raise ValueError("Unexpected script terminator")
    return read("editor.html").replace("/* STYLE */", read("editor.css")).replace("/* SCRIPT */", bundle)


def build(dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(render(), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    build(Path(sys.argv[1] if len(sys.argv) > 1 else "Soundline.html"))
