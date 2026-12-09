import ast
import importlib
import importlib.util
from pathlib import Path
import sys
import types


ROOT = Path(__file__).resolve().parents[1]


def test_all_project_python_files_parse():
    python_files = [ROOT / "app.py", *sorted((ROOT / "src").glob("*.py")), *sorted((ROOT / "pages").glob("*.py"))]
    for path in python_files:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def test_each_streamlit_page_exposes_render_function():
    for path in (ROOT / "pages").glob("*.py"):
        if path.name == "__init__.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        functions = {node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
        assert "render" in functions, f"{path.name} is missing render()"


def test_core_modules_and_pages_import_without_streamlit_install():
    if importlib.util.find_spec("streamlit") is None:
        stub = types.ModuleType("streamlit")
        sys.modules["streamlit"] = stub
    for module_name in [
        "src.data_loader",
        "src.preprocessing",
        "src.signal_features",
        "src.feature_extraction",
        "src.evaluation",
        "src.model_training",
        "src.prediction",
        "src.visualization",
        "src.demo_data",
        "pages.overview",
        "pages.dataset_explorer",
        "pages.signal_analysis",
        "pages.feature_engineering",
        "pages.model_training",
        "pages.model_evaluation",
        "pages.fault_detection",
        "pages.methodology",
    ]:
        importlib.import_module(module_name)
