"""Safe static project inspector (no arbitrary code execution during loading)."""

from __future__ import annotations

import ast
import importlib.util
import sys
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class DependencyStatus:
    """Status of one declared project dependency."""

    name: str
    spec: str
    installed: bool


@dataclass(frozen=True)
class ModuleInspection:
    """AST-extracted classes and functions from a Python module."""

    filename: str
    classes: tuple[str, ...]
    functions: tuple[str, ...]
    has_main_guard: bool


@dataclass
class IntegrationConfig:
    """User-configurable options for running the loaded HCD1 project."""

    enable_csv_logging: bool = False
    use_demo_autopilot_for_motion: bool = True
    python_executable: str = sys.executable


@dataclass
class ProjectInspectionReport:
    """Complete static inspection report for a user-selected Python project."""

    project_dir: Path
    exists: bool
    python_version: str
    python_compatible: bool
    python_files: tuple[str, ...] = ()
    entry_point: str | None = None
    dependencies: tuple[DependencyStatus, ...] = ()
    modules: dict[str, ModuleInspection] = field(default_factory=dict)
    hcd1_compatible: bool = False
    integration_status: str = "INCOMPATIBLE"  # "READY", "PARTIAL", "INCOMPATIBLE"
    detected_interfaces: tuple[str, ...] = ()
    missing_interfaces: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()


def _parse_requirements(req_path: Path) -> list[DependencyStatus]:
    if not req_path.is_file():
        return []
    results: list[DependencyStatus] = []
    for raw_line in req_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        # Extract package name before version specifiers
        pkg = line
        for sep in ("==", ">=", "<=", "~=", "!=", ">", "<", "["):
            if sep in pkg:
                pkg = pkg.split(sep, 1)[0].strip()
        mod_name = pkg.replace("-", "_")
        installed = importlib.util.find_spec(mod_name) is not None
        results.append(DependencyStatus(name=pkg, spec=line, installed=installed))
    return results


def _inspect_ast(py_file: Path) -> ModuleInspection | None:
    try:
        source = py_file.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(source, filename=str(py_file))
    except SyntaxError:
        return None

    classes: list[str] = []
    functions: list[str] = []
    has_main_guard = False

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            classes.append(node.name)
        elif isinstance(node, ast.FunctionDef):
            functions.append(node.name)
        elif isinstance(node, ast.If):
            # Check for if __name__ == "__main__":
            test = node.test
            if (
                isinstance(test, ast.Compare)
                and isinstance(test.left, ast.Name)
                and test.left.id == "__name__"
            ):
                has_main_guard = True

    return ModuleInspection(
        filename=py_file.name,
        classes=tuple(classes),
        functions=tuple(functions),
        has_main_guard=has_main_guard,
    )


def inspect_project(project_dir: str | Path) -> ProjectInspectionReport:
    """Inspect a Python project folder statically without executing any files."""
    root = Path(project_dir).resolve()
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    py_ok = sys.version_info >= (3, 12)

    if not root.is_dir():
        return ProjectInspectionReport(
            project_dir=root,
            exists=False,
            python_version=py_ver,
            python_compatible=py_ok,
            errors=(f"Directory does not exist: {root}",),
        )

    # Ignore simulator directory itself or hidden/venv/cache folders
    ignored_dirs = {"__pycache__", ".git", ".venv", "venv", "hcd1_simulator", "logs", "tests"}
    py_files: list[Path] = []
    ignored_files = {"fix_imports.py"}
    for item in sorted(root.iterdir()):
        if item.is_file() and item.suffix == ".py":
            if item.name not in ignored_files:
                py_files.append(item)

    if not py_files:
        # Fallback: check one level down excluding ignored dirs
        for item in sorted(root.iterdir()):
            if item.is_dir() and item.name not in ignored_dirs and not item.name.startswith("."):
                for sub in sorted(item.glob("*.py")):
                    py_files.append(sub)

    modules: dict[str, ModuleInspection] = {}
    errors: list[str] = []
    entry_point: str | None = None

    for py_file in py_files:
        rel = py_file.relative_to(root).as_posix()
        info = _inspect_ast(py_file)
        if info is None:
            errors.append(f"SyntaxError while parsing {rel}")
            continue
        modules[rel] = info
        if py_file.name == "main.py":
            entry_point = rel
        elif info.has_main_guard and entry_point is None:
            entry_point = rel

    deps = tuple(_parse_requirements(root / "requirements.txt"))

    # Check HCD1 interfaces
    detected: list[str] = []
    missing: list[str] = []
    limitations: list[str] = []

    sensors_mod = modules.get("sensors.py")
    if sensors_mod and {"SensorProvider", "SensorSystem", "SensorSnapshot"}.issubset(set(sensors_mod.classes)):
        detected.append("sensors.py (SensorProvider, SensorSystem, SensorSnapshot)")
    else:
        missing.append("sensors.py with SensorProvider / SensorSystem / SensorSnapshot")

    fusion_mod = modules.get("sensor_fusion.py")
    if fusion_mod and "SensorFusion" in fusion_mod.classes:
        detected.append("sensor_fusion.py (SensorFusion)")
    else:
        missing.append("sensor_fusion.py with SensorFusion")

    nav_mod = modules.get("navigation.py")
    if nav_mod and {"NavigationEstimator", "NavigationState"}.issubset(set(nav_mod.classes)):
        detected.append("navigation.py (NavigationEstimator, NavigationState)")
    else:
        missing.append("navigation.py with NavigationEstimator / NavigationState")

    for optional_mod in (
        "config.py",
        "sensor_validation.py",
        "sensor_logging.py",
        "communication.py",
        "calibration.py",
        "ekf_navigation.py",
        "waypoint_manager.py",
    ):
        if optional_mod in modules:
            detected.append(optional_mod)

    # Check for flight controller / actuator output
    fc_mod = modules.get("flight_controller.py")
    has_flight_controller = bool(
        fc_mod and {"FlightController", "FlightMode", "MotorCommandOutput"}.issubset(set(fc_mod.classes))
    )
    if has_flight_controller:
        detected.append("flight_controller.py (FlightController, FlightMode, MotorCommandOutput)")
    else:
        limitations.append(
            "No flight-controller or actuator-output module detected; simulator autopilot "
            "can drive 3D drone motion while HCD1 processes live simulated sensors."
        )

    if sensors_mod and fusion_mod and nav_mod and not has_flight_controller:
        limitations.append(
            "HCD1 SensorSnapshot accepts accelerometer, gyroscope, ultrasonic distance, "
            "temperature, humidity, and light; barometer pressure and GPS are not yet in SensorSnapshot."
        )

    hcd1_ok = len(missing) == 0
    if hcd1_ok and not errors:
        status = "READY"
    elif detected:
        status = "PARTIAL"
    else:
        status = "INCOMPATIBLE"

    if not py_ok:
        limitations.append(f"Python {py_ver} detected; Python 3.12+ is recommended.")

    uninstalled_deps = [d.name for d in deps if not d.installed]
    if uninstalled_deps:
        errors.append(f"Missing dependencies: {', '.join(uninstalled_deps)}")

    return ProjectInspectionReport(
        project_dir=root,
        exists=True,
        python_version=py_ver,
        python_compatible=py_ok,
        python_files=tuple(modules.keys()),
        entry_point=entry_point,
        dependencies=deps,
        modules=modules,
        hcd1_compatible=hcd1_ok,
        integration_status=status,
        detected_interfaces=tuple(detected),
        missing_interfaces=tuple(missing),
        limitations=tuple(limitations),
        errors=tuple(errors),
    )
