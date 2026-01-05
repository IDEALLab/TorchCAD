"""Download the Switzer font of the landing page into docs/templates/landing/fonts/.

Run this once before `zensical build`. The licence of Switzer allows us to serve the font from our own site,
but not to distribute it in a repository, so the files are in .gitignore.
"""

import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://api.fontshare.com/v2/fonts/download/switzer/zip"
FONTS = Path(__file__).parent / "templates" / "landing" / "fonts"
FONT = FONTS / "Switzer-Variable.woff2"
SHA256 = "d1bf801ffb1a6096def70a7c532255722ad87d948b13a8a586e342f7091f8ee4"


def is_expected(data: bytes) -> bool:
    return hashlib.sha256(data).hexdigest() == SHA256


def main() -> None:
    if FONT.exists() and is_expected(FONT.read_bytes()):
        print(f"{FONT.name} is already there")
        return
    try:
        with urllib.request.urlopen(URL, timeout=60) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        font = archive.read("Switzer_Complete/Fonts/WEB/fonts/Switzer-Variable.woff2")
        license_text = archive.read("Switzer_Complete/License/FFL.txt")
    except (OSError, zipfile.BadZipFile, KeyError) as error:
        sys.exit(
            f"ERROR: could not download the Switzer font from {URL}: {error}\n"
            "Without it, the landing page falls back to Arial. Do not deploy such a build."
        )
    if not is_expected(font):
        sys.exit(
            "ERROR: Fontshare serves a different Switzer file. Check the landing page with it, then update SHA256."
        )
    FONTS.mkdir(parents=True, exist_ok=True)
    (FONTS / "Switzer-LICENSE-FFL.txt").write_bytes(license_text)
    FONT.write_bytes(font)
    print(f"Downloaded {FONT.name}")


if __name__ == "__main__":
    main()
