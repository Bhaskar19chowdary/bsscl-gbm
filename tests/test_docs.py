"""Every Python example of the README and the tutorial runs, and the version is the same everywhere."""
import pathlib
import re

import pytest

import bsscl_gbm

ROOT = pathlib.Path(__file__).parents[1]


@pytest.mark.parametrize("name", ["README.md", "docs/TUTORIAL.md"])
def test_examples_run(name, tmp_path, monkeypatch, capsys):
    pytest.importorskip("pandas")
    monkeypatch.chdir(tmp_path)
    blocks = re.findall(r"```python\n(.*?)```", (ROOT / name).read_text(encoding="utf-8"), re.S)
    assert blocks
    space = {}
    for code in blocks:
        exec(compile(code, name, "exec"), space)


def test_one_version_number():
    v = bsscl_gbm.__version__
    assert f'version = "{v}"' in (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert f"version: {v}\n" in (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert f"## [{v}]" in (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
