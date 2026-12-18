import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture
def load_script(monkeypatch):
    """Import ``projects/<project>/<script>.py`` under a unique name, with its folder on sys.path."""

    def _load(project: str, script: str):
        folder = next((ROOT / "projects").glob(f"{project}*"))
        monkeypatch.syspath_prepend(str(folder))
        path = folder / f"{script}.py"
        spec = importlib.util.spec_from_file_location(f"{folder.name.replace('-', '_')}_{script}", path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, module)  # needed by dataclasses and pickling
        spec.loader.exec_module(module)
        return module

    return _load
