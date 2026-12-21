"""Project inspection and explicit user confirmation dialog."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QLabel,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from integration.project_loader import IntegrationConfig, ProjectInspectionReport


class ProjectInspectionDialog(QDialog):
    """Displays static inspection results and requires explicit user confirmation."""

    def __init__(
        self,
        report: ProjectInspectionReport,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("HCD1 Project Inspection & Integration Confirmation")
        self.resize(640, 500)

        layout = QVBoxLayout(self)

        header = QLabel(
            f"<b>Project:</b> {report.project_dir}<br>"
            f"<b>Integration Status:</b> {report.integration_status} | "
            f"<b>Python:</b> {report.python_version} "
            f"({'Compatible' if report.python_compatible else 'Warning'}) | "
            f"<b>Entry Point:</b> {report.entry_point or 'Not found'}"
        )
        header.setWordWrap(True)
        layout.addWidget(header)

        details = QTextEdit()
        details.setReadOnly(True)
        lines: list[str] = []
        lines.append(f"Discovered Python files ({len(report.python_files)}):")
        for f in report.python_files:
            lines.append(f"  - {f}")

        lines.append("\nDetected HCD1 Interfaces:")
        if report.detected_interfaces:
            for item in report.detected_interfaces:
                lines.append(f"  [OK] {item}")
        else:
            lines.append("  (none)")

        if report.missing_interfaces:
            lines.append("\nMissing Interfaces:")
            for item in report.missing_interfaces:
                lines.append(f"  [MISSING] {item}")

        lines.append("\nDependencies:")
        if report.dependencies:
            for dep in report.dependencies:
                state = "installed" if dep.installed else "MISSING"
                lines.append(f"  - {dep.spec} [{state}]")
        else:
            lines.append("  (stdlib only / no requirements.txt entries)")

        if report.limitations:
            lines.append("\nIdentified Technical Limitations:")
            for lim in report.limitations:
                lines.append(f"  ! {lim}")

        if report.errors:
            lines.append("\nErrors:")
            for err in report.errors:
                lines.append(f"  [ERROR] {err}")

        lines.append(
            "\nSafety Note: No project files have been executed yet. "
            "Confirming below allows the simulator to launch your HCD1 project in an "
            "isolated Python subprocess when you press Start."
        )
        details.setPlainText("\n".join(lines))
        layout.addWidget(details)

        self.chk_csv_logging = QCheckBox("Enable HCD1 CSV Sensor Logging (writes to HCD1 logs/)")
        self.chk_csv_logging.setChecked(False)
        layout.addWidget(self.chk_csv_logging)

        self.chk_demo_motion = QCheckBox("Use simulator autopilot for 3D motion (recommended when HCD1 has no flight controller)")
        self.chk_demo_motion.setChecked(True)
        layout.addWidget(self.chk_demo_motion)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        ok_btn = buttons.button(QDialogButtonBox.StandardButton.Ok)
        if ok_btn is not None:
            ok_btn.setText("Confirm & Load Project")
            ok_btn.setEnabled(report.hcd1_compatible)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def integration_config(self) -> IntegrationConfig:
        return IntegrationConfig(
            enable_csv_logging=self.chk_csv_logging.isChecked(),
            use_demo_autopilot_for_motion=self.chk_demo_motion.isChecked(),
        )
