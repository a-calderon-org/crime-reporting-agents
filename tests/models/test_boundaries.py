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
# The only module allowed to import the inference runtime, and only lazily
# (inside a function), never at module level.
RUNTIME_MODULE = "provider.py"
RUNTIME_IMPORTS = {"transformers", "torch"}
# Narrow exception: the provider may lazily read the effective Hub offline flag.
PROVIDER_EXTRA_IMPORTS = {"huggingface_hub"}


def imported_modules(path: Path):
    modules = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            modules.append(("." * node.level) + (node.module or ""))
    return modules


def module_level_imports(path: Path):
    """Imports executed when the module is imported (not inside functions)."""
    modules = []

    def visit(nodes):
        for node in nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                continue
            if isinstance(node, ast.Import):
                modules.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                modules.append(("." * node.level) + (node.module or ""))
            visit(ast.iter_child_nodes(node))

    visit(ast.parse(path.read_text(encoding="utf-8")).body)
    return modules


def test_package_imports_only_contracts_stdlib_and_pyyaml():
    for path in PACKAGE.glob("*.py"):
        allowed_runtime = (
            RUNTIME_IMPORTS | PROVIDER_EXTRA_IMPORTS if path.name == RUNTIME_MODULE else set()
        )
        for module in imported_modules(path):
            root = module.lstrip(".").split(".")[0]
            if root in allowed_runtime:
                continue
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


def test_only_the_provider_imports_the_runtime_and_only_lazily():
    importers = {
        path.name
        for path in PACKAGE.glob("*.py")
        if RUNTIME_IMPORTS & {m.split(".")[0] for m in imported_modules(path)}
    }
    assert importers == {RUNTIME_MODULE}
    for path in PACKAGE.glob("*.py"):
        top = {m.split(".")[0] for m in module_level_imports(path)}
        assert not ((RUNTIME_IMPORTS | PROVIDER_EXTRA_IMPORTS) & top), (
            f"{path.name} imports the runtime at module level"
        )
    others = {
        m.split(".")[0]
        for path in PACKAGE.glob("*.py")
        if path.name != RUNTIME_MODULE
        for m in imported_modules(path)
    }
    assert not (PROVIDER_EXTRA_IMPORTS & others)


def test_no_runtime_or_network_imports_outside_models_package():
    for root in ("contracts", "domain"):
        for path in (ROOT / "src" / root).rglob("*.py"):
            top = {m.split(".")[0] for m in imported_modules(path)}
            assert not (top & (RUNTIME_IMPORTS | {"accelerate", "huggingface_hub"})), path


def test_importing_and_constructing_the_provider_imports_no_runtime():
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from pathlib import Path\n"
        "from src.models import (AttentionImplementation, LocalExecutionConfig,\n"
        "                        LocalModelProvider, Precision, load_model_catalog)\n"
        f"catalog = load_model_catalog(Path({str(ROOT / 'config' / 'models.yaml')!r}))\n"
        "LocalModelProvider(catalog, LocalExecutionConfig(Path('cache'), 'cuda:0', Precision.BF16,\n"
        "                                          AttentionImplementation.EAGER))\n"
        "banned = {'transformers', 'torch', 'accelerate', 'huggingface_hub', 'vllm', 'socket'}\n"
        "loaded = banned & set(sys.modules)\n"
        "assert not loaded, loaded\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
