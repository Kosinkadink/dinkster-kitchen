"""Check the single wheel produced by one Kitchen build before upload."""

import re
import sys
import zipfile
from email.parser import BytesParser
from pathlib import Path

directory, platform = sys.argv[1:]
wheels = list(Path(directory).glob("*.whl"))
if len(wheels) != 1:
    raise SystemExit(f"Expected one wheel in {directory}, found {wheels}")
wheel = wheels[0]
cpu = platform == "any"
abi = "py3-none" if cpu else "cp312-abi3"
platforms = wheel.stem.split("-")[-1].split(".")
for tag in platforms:
    if platform.startswith("manylinux_"):
        if not tag.startswith("manylinux") or not tag.endswith(platform.removeprefix("manylinux")):
            raise SystemExit(f"{wheel.name}: expected {platform}")
    elif tag != platform:
        raise SystemExit(f"{wheel.name}: expected {platform}")
if "-".join(wheel.stem.split("-")[-3:-1]) != abi:
    raise SystemExit(f"{wheel.name}: expected {abi}")

with zipfile.ZipFile(wheel) as archive:
    names = archive.namelist()
    (metadata,) = [n for n in names if n.endswith(".dist-info/METADATA")]
    (info,) = [n for n in names if n.endswith(".dist-info/WHEEL")]
    if BytesParser().parsebytes(archive.read(metadata))["Requires-Python"] != ">=3.12":
        raise SystemExit(f"{wheel.name}: expected Requires-Python >=3.12")
    tags = BytesParser().parsebytes(archive.read(info)).get_all("Tag", [])
    if set(tags) != {f"{abi}-{tag}" for tag in platforms}:
        raise SystemExit(f"{wheel.name}: inconsistent WHEEL tags {tags}")

    modules = [n for n in names if n.endswith((".so", ".pyd"))]
    suffix = "pyd" if platform.startswith("win_") else "so"
    expected = [] if cpu else [f"dinkster_kitchen/backends/cuda/_C.abi3.{suffix}"]
    if modules != expected:
        raise SystemExit(f"{wheel.name}: expected {expected}, got {modules}")
    if suffix == "pyd":
        import pefile

        pe = pefile.PE(data=archive.read(modules[0]))
        imports = {
            entry.dll.decode().lower() for entry in getattr(pe, "DIRECTORY_ENTRY_IMPORT", [])
        }
        if "python3.dll" not in imports or any(
            re.fullmatch(r"python3\d+\.dll", d) for d in imports
        ):
            raise SystemExit(f"{wheel.name}: expected stable python3.dll linkage, got {imports}")

print(f"Verified {wheel.name}")
