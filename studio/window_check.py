"""Open the built app with a small local model file, call its server and take screenshots."""
from pathlib import Path
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request

PORT = 18642


def fixture(path):
    def string(value):
        return struct.pack("<Q", len(value)) + value.encode()
    data = struct.pack("<4sIQQ", b"GGUF", 3, 1, 5)
    data += string("general.architecture") + struct.pack("<I", 8) + string("llama")
    for key, value in [("context_length", 2048), ("attention.head_count", 8),
                       ("embedding_length", 128), ("block_count", 1)]:
        data += string("llama." + key) + struct.pack("<II", 4, value)
    data += string("fixture.weight") + struct.pack("<IQIQ", 1, 1, 0, 0)
    path.write_bytes(data + bytes(-len(data) % 32) + struct.pack("<f", 1.0))


def capture(path):
    if sys.platform == "win32":
        script = ("Add-Type -AssemblyName System.Windows.Forms,System.Drawing;"
                  "$b=[Windows.Forms.SystemInformation]::VirtualScreen;"
                  "$i=New-Object Drawing.Bitmap $b.Width,$b.Height;"
                  "[Drawing.Graphics]::FromImage($i).CopyFromScreen($b.Location,[Drawing.Point]::Empty,$b.Size);"
                  f"$i.Save('{path}')")
        command = ["powershell", "-NoProfile", "-Command", script]
    elif sys.platform == "darwin":
        command = ["screencapture", "-x", path]
    else:
        command = ["import", "-window", "root", path]
    subprocess.run(command, check=True)


def models():
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=5) as reply:
        return [m["id"] for m in json.load(reply)["data"]]


def check(app, out, name, theme, maximized):
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        model = home / "local fixture.gguf"
        fixture(model)
        (home / "library.json").write_text(json.dumps(dict(
            models=[], threads=[], trials=[], theme=theme, light=theme == "light",
            no_motion=True, folded=False, updates=dict(disabled=True, reminder=0, checked=0),
            server=dict(on=True, port=PORT))))
        (home / "window.json").write_text(json.dumps(dict(width=900, height=640, maximized=maximized)))
        with (out / (name + ".log")).open("wb") as log:
            process = subprocess.Popen([app, model], env=dict(os.environ, MOSAIC_HOME=tmp),
                                       stdout=log, stderr=log)
            try:
                found, deadline = None, time.monotonic() + 60
                # The page starts the server and imports the file, so this covers both.
                while not found and time.monotonic() < deadline and process.poll() is None:
                    time.sleep(1)
                    try:
                        found = models()
                    except OSError:
                        pass
                time.sleep(2)
                capture(out / (name + ".png"))
                assert found == ["local-fixture"], (found, process.poll())
                if sys.platform == "win32":
                    # Sends WM_CLOSE, like the close button.
                    subprocess.run(["taskkill", "/PID", str(process.pid)], check=True)
                    assert process.wait(timeout=20) == 0
                    assert json.loads((home / "window.json").read_text())["maximized"] == maximized
            finally:
                if process.poll() is None:
                    process.kill()
                process.wait()
    print(name, "opened, imported the model and served", found)


if __name__ == "__main__":
    app, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    check(app, out, "light", "light", False)
    check(app, out, "maximized", "dark", True)
