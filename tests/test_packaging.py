"""acceptance #7: packaging deps, PEP 420 namespace, mapping files."""

import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN = (
    "fastapi",
    "uvicorn",
    "python-decouple",
    "opentelemetry",
    "agno",
    "sqlalchemy",
    "faker",
    "python-multipart",
    "openai",
    "python-dotenv",
)


def _dep_name(spec: str) -> str:
    name = spec
    for sep in ("[", ">", "<", "=", "!", "~", " "):
        name = name.split(sep, 1)[0]
    return name


class PackagingTests(unittest.TestCase):
    def test_pyproject_deps(self):
        # acceptance #7
        data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        deps = data["project"]["dependencies"]
        names = [_dep_name(dep) for dep in deps]
        for forbidden in FORBIDDEN:
            self.assertFalse(
                any(name == forbidden or name.startswith(forbidden + "-") for name in names),
                forbidden,
            )
        self.assertEqual(deps, ["elasticsearch>=9,<10", "requests"])

    def test_namespace_packages(self):
        # acceptance #7
        self.assertFalse((ROOT / "atlas" / "__init__.py").exists())
        self.assertFalse((ROOT / "atlas" / "memory" / "__init__.py").exists())
        import atlas
        import atlas.memory

        self.assertIsNone(atlas.__file__)
        self.assertIsNone(atlas.memory.__file__)

    def test_mapping_files(self):
        # acceptance #7
        mappings = ROOT / "atlas" / "memory" / "mappings"
        for name in ("episodic.json", "semantic.json", "procedural.json", "state.json"):
            self.assertTrue((mappings / name).is_file(), name)
        self.assertFalse((mappings / "catalog.json").exists())
