"""The model catalog needs no inference runtime, network or downloaded weights."""

import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "src" / "models"
FORBIDDEN = {"transformers", "torch", "accelerate", "huggingface_hub", "requests", "urllib3",
             "httpx", "aiohttp", "socket", "http", "urllib", "ftplib", "subprocess", "vllm"}
ALLOWED_THIRD_PARTY = {"yaml"}


def imported_modules(path: Path):
    modules = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            modules.append(("." * node.level) + (node.module or ""))
    return modules


def test_package_imports_only_contracts_stdlib_and_pyyaml():
    for path in PACKAGE.glob("*.py"):
        for module in imported_modules(path):
            root = module.lstrip(".").split(".")[0]
            assert root not in FORBIDDEN, f"{path.name} imports {module}"
            if module.startswith("."):
                continue  # Relative imports: checked below by their target package.
            assert root in sys.stdlib_module_names or root in ALLOWED_THIRD_PARTY, (
                f"{path.name} imports {module}"
            )
        for module in imported_modules(path):
            if module.startswith(".."):
                assert module.lstrip(".").split(".")[0] == "contracts", (
                    f"{path.name} imports {module}"
                )


def test_only_configuration_imports_pyyaml_and_contracts_do_not_import_models():
    for path in PACKAGE.glob("*.py"):
        uses_yaml = "yaml" in imported_modules(path)
        assert uses_yaml == (path.name == "configuration.py")
    for path in (ROOT / "src" / "contracts").rglob("*.py"):
        for module in imported_modules(path):
            assert not module.startswith("src.models"), f"{path} imports {module}"


def test_loading_and_resolving_import_no_inference_runtime():
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from pathlib import Path\n"
        "from src.models import load_model_catalog\n"
        f"catalog = load_model_catalog(Path({str(ROOT / 'config' / 'models.yaml')!r}))\n"
        "assert len(catalog.entries) == 3\n"
        "banned = {'transformers', 'torch', 'accelerate', 'huggingface_hub', 'vllm', 'socket'}\n"
        "loaded = banned & set(sys.modules)\n"
        "assert not loaded, loaded\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
