import logging
from typing import Callable, List, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QButtonGroup, QFrame, QHBoxLayout, QMessageBox, QPushButton, QVBoxLayout, QWidget

from vocalance.app.events.mark_events import MarkData
from vocalance.app.services.storage.storage_models import MARK_ACTION_CLICK, MARK_ACTION_HOVER, MarkAction
from vocalance.app.ui.components.buttons import DangerButton, DeleteButton, PrimaryButton
from vocalance.app.ui.components.dialogs import askyesno
from vocalance.app.ui.components.labels import BodyLabel, SmallLabel
from vocalance.app.ui.components.layouts import ScrollableContainer, TransparentBox, TwoColumnLayout
from vocalance.app.ui.components.tile import Tile
from vocalance.app.ui.qt_theme import theme

TOGGLE_BORDER_PX = 1
TOGGLE_MARGIN_PX = 2
TOGGLE_SPACING_PX = 2
TOGGLE_PADDING_X_PX = 10
CLICK_OPTION_LABEL = "Click"
HOVER_OPTION_LABEL = "Hover"


class MarkActionToggle(QFrame):
    """Compact pill toggle switching a mark's action between 'click' and 'hover'."""

    def __init__(
        self,
        action: MarkAction,
        on_changed: Callable[[MarkAction], None],
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.current_action: MarkAction = action
        self.on_changed = on_changed

        height = theme.config.components.button_height
        radius = height // 2
        btn_height = max(height - (2 * (TOGGLE_MARGIN_PX + TOGGLE_BORDER_PX)), 1)
        btn_radius = btn_height // 2
        self.setFixedHeight(height)
        self.setObjectName("MarkActionToggle")
        self.setStyleSheet(f"""
            QFrame#MarkActionToggle {{
                background-color: {theme.config.shapes.dark};
                border: {TOGGLE_BORDER_PX}px solid {theme.config.shapes.light};
                border-radius: {radius}px;
            }}
        """)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(TOGGLE_MARGIN_PX, TOGGLE_MARGIN_PX, TOGGLE_MARGIN_PX, TOGGLE_MARGIN_PX)
        layout.setSpacing(TOGGLE_SPACING_PX)

        self.group = QButtonGroup(self)
        self.group.setExclusive(True)

        self.click_btn = self.create_option_button(
            label=CLICK_OPTION_LABEL,
            action=MARK_ACTION_CLICK,
            btn_height=btn_height,
            radius=btn_radius,
        )
        self.hover_btn = self.create_option_button(
            label=HOVER_OPTION_LABEL,
            action=MARK_ACTION_HOVER,
            btn_height=btn_height,
            radius=btn_radius,
        )

        layout.addWidget(self.click_btn)
        layout.addWidget(self.hover_btn)

        self.set_action(action)

    def create_option_button(self, label: str, action: MarkAction, btn_height: int, radius: int) -> QPushButton:
        btn = QPushButton(label, self)
        btn.setCheckable(True)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setFont(theme.get_font("small", "semibold", display=True))
        btn.setFixedHeight(btn_height)
        btn.setStyleSheet(f"""
            QPushButton {{
                background-color: transparent;
                color: {theme.config.text.medium};
                border: none;
                border-radius: {radius}px;
                padding: 0px {TOGGLE_PADDING_X_PX}px;
            }}
            QPushButton:hover {{
                color: {theme.config.text.light};
            }}
            QPushButton:checked {{
                background-color: {theme.config.shapes.medium};
                color: {theme.config.blue.blue_2};
                border-radius: {radius}px;
            }}
        """)
        btn.clicked.connect(lambda checked=False, target_action=action: self.handle_clicked(target_action))
        self.group.addButton(btn)
        return btn

    def handle_clicked(self, action: MarkAction) -> None:
        if action == self.current_action:
            return
        self.current_action = action
        self.on_changed(action)

    def set_action(self, action: MarkAction) -> None:
        self.current_action = action
        self.click_btn.setChecked(action == MARK_ACTION_CLICK)
        self.hover_btn.setChecked(action == MARK_ACTION_HOVER)


class QtMarksView(QWidget):
    """Marks management panel: instructions, list, overlay trigger, and reset.

    Updates react to ``QtMarksController`` signals.
    """

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)

        self.logger = logging.getLogger(self.__class__.__name__)
        self.controller = None
        self.marks_list: List[MarkData] = []

        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(0, 0, 0, 0)
        self.main_layout.setSpacing(0)

        self.setup_ui()
        self.logger.debug("QtMarksView initialized")

    def set_controller(self, controller) -> None:
        """Wire signals and request the initial marks list."""
        self.controller = controller

        self.controller.marks_loaded.connect(self.on_marks_loaded)
        self.controller.operation_error.connect(self.on_error)

        self.logger.info("Loading marks from controller")
        self.controller.refresh_marks()

    def setup_ui(self) -> None:
        self.layout = TwoColumnLayout("Instructions", "Manage Marks", self)
        self.main_layout.addWidget(self.layout, stretch=1)

        self.setup_instructions_panel()
        self.setup_marks_panel()

    def setup_instructions_panel(self) -> None:
        content = self.layout.left_content

        content.add(Tile("Create Mark", "Say 'Mark [name]' to create a mark\nat the current cursor position"), stretch=1)
        content.add(Tile("Navigate", "Say the mark's [name] to click or hover\nat that position"), stretch=1)
        content.add(
            Tile(
                "Manage Marks",
                "Use the right panel to toggle click/hover actions, visualize,\nand delete marks, or say 'show marks' to see them on screen",
            ),
            stretch=1,
        )

    def setup_marks_panel(self) -> None:
        content = self.layout.right_content

        self.marks_scroll = ScrollableContainer()
        content.add(self.marks_scroll, stretch=1)

        button_box = TransparentBox(layout="horizontal", spacing=theme.config.spacing.small)

        self.show_overlay_btn = PrimaryButton(text="Show Marks", command=self.on_show_overlay_clicked)
        button_box.add(self.show_overlay_btn)

        self.delete_all_btn = DangerButton(text="Reset", command=self.on_delete_all_clicked)
        button_box.add(self.delete_all_btn)

        content.add(button_box)

    def display_marks(self, marks: List[MarkData]) -> None:
        layout = self.marks_scroll.content_layout

        while layout.count():
            item = layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        if not marks:
            empty_label = BodyLabel(
                "No available marks.\nRead left panel to create marks.",
                align="center",
                color=theme.config.text.medium,
            )
            self.marks_scroll.add(empty_label)
        else:
            for mark in marks:
                self.marks_scroll.add(self.create_mark_widget(mark))

        self.marks_scroll.add_stretch()

    def create_mark_widget(self, mark: MarkData) -> QWidget:
        row = TransparentBox(layout="horizontal", spacing=theme.config.spacing.small)

        label = SmallLabel(f"{mark.name}", color=theme.config.text.medium)
        row.add(label, stretch=1)

        action_toggle = MarkActionToggle(
            action=mark.action,
            on_changed=lambda new_action, name=mark.name: self.on_set_mark_action(name, new_action),
            parent=row,
        )
        row.add(action_toggle)

        delete_btn = DeleteButton(command=lambda checked=False, name=mark.name: self.on_delete_mark(name))
        row.add(delete_btn)

        return row

    def on_show_overlay_clicked(self) -> None:
        if self.controller:
            self.controller.show_mark_overlay()

    def on_delete_all_clicked(self) -> None:
        if not self.marks_list:
            return

        confirmed = askyesno("Are you sure you want to delete all marks?", parent=self)

        if confirmed and self.controller:
            self.controller.delete_all_marks()

    def on_set_mark_action(self, mark_name: str, action: MarkAction) -> None:
        if self.controller:
            self.controller.set_mark_action(mark_name, action)

    def on_delete_mark(self, mark_name: str) -> None:
        if self.controller:
            self.controller.delete_mark(mark_name)

    def on_marks_loaded(self, marks_list: List[MarkData]) -> None:
        self.marks_list = marks_list
        self.display_marks(marks_list)
        self.logger.info("Marks loaded: %s total", len(marks_list))

    def on_error(self, error_message: str) -> None:
        self.logger.error("Controller error: %s", error_message)
        self.show_error_message(error_message)

    def show_error_message(self, message: str) -> None:
        QMessageBox.critical(self, "Error", message)
