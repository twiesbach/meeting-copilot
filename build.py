r"""
Builds a shareable Meeting Copilot package:  dist\Meeting Copilot\  +  dist\Meeting-Copilot-<version>.zip

    .venv\Scripts\python.exe build.py

Needs: pip install pyinstaller
One package for everyone. It contains no API key and no models: on first start the app asks
whether the user has a Claude or OpenAI key (or none: transcript only) and offers the model downloads.
"""
import datetime as dt
import re
import shutil
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import meeting_copilot as mc  # noqa: E402

NAME = "Meeting Copilot"
BUILD = HERE / "build"
DIST = HERE / "dist"


def make_ico(path):
    """ICO with embedded PNGs (supported since Windows Vista)."""
    sizes = [256, 64, 48, 32, 16]
    pngs = [mc.make_logo(s) for s in sizes]
    header = struct.pack("<HHH", 0, 1, len(sizes))
    offset = 6 + 16 * len(sizes)
    entries, data = b"", b""
    for s, png in zip(sizes, pngs):
        entries += struct.pack("<BBBBHHII", s % 256, s % 256, 0, 0, 1, 32, len(png), offset + len(data))
        data += png
    path.write_bytes(header + entries + data)


def main():
    BUILD.mkdir(exist_ok=True)
    ico = BUILD / "logo.ico"
    make_ico(ico)
    cmd = [
        sys.executable, "-m", "PyInstaller", str(HERE / "meeting_copilot.py"),
        "--name", NAME, "--windowed", "--noconfirm", "--clean",
        "--icon", str(ico),
        "--distpath", str(DIST), "--workpath", str(BUILD / "pyi"), "--specpath", str(BUILD),
        "--collect-all", "transcribe_cpp", "--collect-all", "transcribe_cpp_native",
        "--copy-metadata", "transcribe-cpp", "--copy-metadata", "transcribe-cpp-native",
        "--collect-data", "soundcard", "--collect-data", "docx",
        "--collect-all", "sherpa_onnx",          # voice profile (speaker embedding, brings its own onnxruntime.dll)
        "--hidden-import", "truststore", "--hidden-import", "openai", "--hidden-import", "anthropic",
        # the ONNX fallback isn't needed in the package (Parakeet Ultra also runs on CPU)
        "--exclude-module", "onnx_asr", "--exclude-module", "onnxruntime",
        "--exclude-module", "matplotlib", "--exclude-module", "PIL",
    ]
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)

    app_dir = DIST / NAME
    shutil.copy(HERE / "README.md", app_dir / "README.md")
    shutil.copy(HERE / "LICENSE", app_dir / "LICENSE.txt")
    version = re.search(r'APP_VERSION = "([^"]+)"', (HERE / "meeting_copilot.py").read_text(encoding="utf-8")).group(1)
    zip_path = DIST / f"Meeting-Copilot-{version}.zip"   # upload to a GitHub release tagged v<version>
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in app_dir.rglob("*"):
            z.write(f, Path(NAME) / f.relative_to(app_dir))
    print(f"\nPackage: {zip_path}  ({zip_path.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
