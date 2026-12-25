#!/usr/bin/env python3
"""Pack the engine code (src/) into build/moe.pk3. Model weights live in their own pk3."""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    out = ROOT / "build" / "moe.pk3"
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w") as z:
        for p in sorted((ROOT / "src").iterdir()):
            if p.is_file():
                z.write(p, p.name, compress_type=zipfile.ZIP_DEFLATED)
    print(out)


if __name__ == "__main__":
    main()
