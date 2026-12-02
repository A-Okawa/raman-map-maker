"""The PC bundle holds every file the app imports, and nothing else.  Run:  python tests/test_bundle.py"""
import io
import os
import re
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from build_bundle import BUNDLE_FILES, BUNDLE_ROOT, create_bundle_bytes


def test_bundle_is_complete():
    names = set(zipfile.ZipFile(io.BytesIO(create_bundle_bytes())).namelist())
    assert names == {f"{BUNDLE_ROOT}/{n}" for n in BUNDLE_FILES} | {f"{BUNDLE_ROOT}/BUNDLE_MANIFEST.json"}
    local = {f[:-3] for f in os.listdir(ROOT) if f.endswith(".py")}
    for source in ("app.py", "rmap_core.py", "rmap_figure.py", "rmap_qc.py", "figure_style.py"):
        text = open(os.path.join(ROOT, source), encoding="utf8").read()
        for module in re.findall(r"^\s*(?:import|from)\s+([A-Za-z_][\w]*)", text, flags=re.M):
            if module in local:
                assert f"{module}.py" in BUNDLE_FILES, (source, module)
    assert not any(n.endswith((".wdf", ".toml")) for n in names)


if __name__ == "__main__":
    test_bundle_is_complete()
    print("ok test_bundle_is_complete")
