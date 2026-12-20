"""Exercise the offline audio editor in an isolated Chrome session on a hosted CI runner."""

from contextlib import contextmanager
from pathlib import Path
import base64
import io
import math
import struct
import wave
import shutil
import socket
import subprocess
import sys
import time

import requests

from build import build


def until(condition, reason):
    deadline = time.monotonic() + 18
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.1)
    raise AssertionError(reason)


@contextmanager
def chrome():
    # Use the local WebDriver shipped on GitHub's Linux image. No downloaded browser packages.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    root = f"http://127.0.0.1:{port}"
    with requests.Session() as http:
        http.trust_env = False
        driver = subprocess.Popen([shutil.which("chromedriver"), f"--port={port}"])
        session = None
        try:
            def ready():
                try:
                    return http.get(root + "/status", timeout=1).ok
                except requests.ConnectionError:
                    return False

            until(ready, "ChromeDriver did not start")
            caps = {"browserName": "chrome", "goog:chromeOptions": {
                "args": ["--headless=new", "--disable-background-networking", "--no-first-run"]
            }}
            response = http.post(root + "/session", json={"capabilities": {"alwaysMatch": caps}},
                                 timeout=40).json()["value"]
            if "sessionId" not in response:
                raise RuntimeError(response.get("message", "Could not open a test browser"))
            session = root + "/session/" + response["sessionId"]

            def post(route, **request):
                result = http.post(session + "/" + route, json=request, timeout=15)
                value = result.json()["value"]
                if not result.ok:
                    raise AssertionError(str(value)[:450])
                return value

            yield post
        finally:
            if session:
                http.delete(session, timeout=10)
            driver.terminate()
            driver.wait(timeout=10)


def stereo():
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setparams((2, 2, 8000, 0, "NONE", "NONE"))
        for i in range(8013):
            value = round(14000*math.sin(i*math.pi/4)) if i >= 6000 else 0
            wav.writeframesraw(struct.pack("<hh", 0, value))
    return base64.b64encode(out.getvalue()).decode()


def exercise(page):
    with chrome() as post:
        def js(source, *args):
            return post("execute/sync", script="const get=id=>document.getElementById(id);" + source,
                        args=list(args))

        def press(key):
            post("actions", actions=[{"type": "key", "id": "keyboard", "actions": [
                {"type": "keyDown", "value": key}, {"type": "keyUp", "value": key}
            ]}])

        post("window/rect", width=1440, height=1024)
        for width in [1366, 360]:
            # A real frame fixes the CSS viewport even on Chrome builds with minimum window widths.
            wrapper = page.with_name(f"viewport-{width}.html")
            wrapper.write_text(f'<iframe width="{width}" height="880" src="{page.name}"></iframe>',
                               encoding="utf-8")
            post("url", url=wrapper.as_uri())
            post("frame", id=0)
            until(lambda: js("return get('count').textContent === '09' || !!get('error').textContent"),
                  "Demo failed to load")
            assert not js("return get('error').textContent"), js("return get('error').textContent")
            assert js("return innerWidth") == width
            assert js("return document.documentElement.scrollWidth <= innerWidth+1")
            assert js("return get('surface').getBoundingClientRect().height >= 220")
            assert js("return get('surface').getContext('2d').getImageData(0,0,200,200).data.some(x=>x>0)")
            assert js("return get('message').getAttribute('aria-live') === 'polite'")
            if width == 360:
                assert js("return ['prev','keep','skip','play','add','split'].every(i=>get(i).offsetHeight>=44)")
            # Use real keyboard input in the frame. Keep the focus on a reachable control.
            js("get('next').focus()")
            press("k")
            press("a")
            assert js("return get('which').textContent.includes('02 · kept')")
            js("get('loop').click();get('play').click()")
            until(lambda: js("return get('play').getAttribute('aria-label') === 'Stop playback'"), "Playback failed")
            js("get('skip').click();get('undo').click()")
            assert js("return get('play').getAttribute('aria-label') === 'Play region' && get('which').textContent.endsWith('kept')")
            js("get('split').click();get('applyCut').click()")
            assert js("return get('count').textContent==='10'")
            js("get('undo').click();get('plus').click()")
            assert js("return get('count').textContent==='09' && get('fit').textContent==='2×'")
            # Capture the actual download blobs inside this temporary test document.
            js("""
                window.saved = {};
                const urls = new Map(), create = URL.createObjectURL.bind(URL);
                URL.createObjectURL = blob => {const url = create(blob); urls.set(url,blob); return url};
                HTMLAnchorElement.prototype.click = function(){saved[this.download]=urls.get(this.href)};
                window.loadFile = (id,name,blob) => {
                  const files=new DataTransfer();
                  files.items.add(new File([blob],name));
                  get(id).files=files.files;
                  get(id).dispatchEvent(new Event('change'));
                };
                get('save').click(); get('export').click();
                loadFile('json','review.json',saved['Soundline-review.json']);
            """)
            until(lambda: js("return get('message').textContent.startsWith('Review loaded')"),
                  "JSON import failed")
            assert js("return saved['Soundline-kept.csv'].size>60 && get('progress').textContent.startsWith('1 kept')")
            js("""
                const wav = Uint8Array.from(atob(arguments[0]), c=>c.charCodeAt(0));
                loadFile('wav','first.wav',wav);
                loadFile('wav','right.wav',wav);
            """, stereo())
            until(lambda: js("return get('title').textContent==='right.wav'"), "Stale analysis replaced new file")
            assert js("return get('count').textContent==='01' && get('format').textContent.includes('Stereo')")
            js("""
                get('clip').click();
                loadFile('json','wrong.json',saved['Soundline-review.json']);
            """)
            until(lambda: js("return get('error').textContent.includes('identical WAV')"), "Wrong source accepted")
            assert js("""return get('count').textContent==='01' &&
                saved['Soundline-clip-01.wav'].size===44+4*(8013-Math.round(8000*get('start').value))""")
            assert not js("return performance.getEntriesByType('resource').some(e=>e.name.startsWith('http'))")
            print("Soundline passed at", width, "CSS pixels")
            post("frame/parent")


if __name__ == "__main__":
    dest = Path(sys.argv[1]).resolve()
    build(dest)
    exercise(dest)
