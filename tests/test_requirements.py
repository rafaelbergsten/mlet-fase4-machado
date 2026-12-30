import importlib.metadata
import re
from pathlib import Path

REQUIREMENTS = Path(__file__).resolve().parent.parent / "requirements.txt"


def pinned_versions() -> dict[str, set[str]]:
    versions: dict[str, set[str]] = {}
    for line in REQUIREMENTS.read_text().splitlines():
        match = re.match(r"([A-Za-z0-9_.-]+)\s*(?:==\s*([^\s;]+)|@\s*\S*?-(\d[^-]*?)%2B)", line)
        if match:
            versions.setdefault(match.group(1).lower(), set()).add(match.group(2) or match.group(3))
    return versions


def test_cloud_requirements_match_the_training_environment():
    for package, versions in pinned_versions().items():
        assert versions == {importlib.metadata.version(package)}, package


def test_cloud_installs_the_cpu_build_of_torch():
    torch_lines = [
        line for line in REQUIREMENTS.read_text().splitlines() if line.startswith("torch")
    ]

    assert any("whl/cpu" in line and "x86_64" in line for line in torch_lines)
    assert not any("nvidia" in line for line in REQUIREMENTS.read_text().splitlines())


def test_app_requirements_do_not_pull_training_only_packages():
    assert {"datasets", "accelerate"}.isdisjoint(pinned_versions())
