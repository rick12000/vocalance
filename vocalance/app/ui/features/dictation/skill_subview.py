import logging
from typing import Any, Dict, List, Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QDialog, QHBoxLayout, QMessageBox, QStackedWidget, QVBoxLayout, QWidget

from vocalance.app.services.dictation_flow.llm.amend_skills import (
    SKILL_FORMAT_HINT,
    SKILL_PLACEHOLDER_EXAMPLE,
    SkillParseError,
    format_skill_document,
    parse_skill_document,
)
from vocalance.app.ui.components.buttons import DeleteButton, PrimaryButton
from vocalance.app.ui.components.dialogs import BaseDialog
from vocalance.app.ui.components.inputs import ExpandableTextArea
from vocalance.app.ui.components.labels import BodyLabel, SmallLabel
from vocalance.app.ui.components.layouts import (
    BaseContainer,
    Box,
    ScrollableContainer,
    TransparentWidget,
    TwoColumnLayout,
)
from vocalance.app.ui.components.tile import Tile
from vocalance.app.ui.qt_theme import theme


class SkillEditDialog(BaseDialog):
    """Dialog for editing an existing Amend skill in YAML-frontmatter markdown format."""

    def __init__(self, skill_data: Dict[str, Any], parent: Optional[QWidget] = None) -> None:
        super().__init__(
            parent=parent,
            title=f"Edit Skill: {skill_data.get('name', 'Skill')}",
            min_width=560,
            min_height=420,
        )
        self.skill_data = skill_data
        self.result_saved = False
        self.new_raw_text: Optional[str] = None
        self.setup_dialog_ui()

    def setup_dialog_ui(self) -> None:
        palette = self.palette()
        palette.setColor(QPalette.ColorRole.Window, QColor(theme.config.shapes.darkest))
        self.setPalette(palette)
        self.setAutoFillBackground(True)

        editor_frame = Box()
        editor_frame._layout.setSpacing(theme.config.spacing.medium)

        header = QVBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(theme.config.spacing.tiny)
        header.addWidget(BodyLabel("Skill:"))
        hint = SmallLabel(
            "YAML frontmatter (name + description), then instructions.",
            color=theme.config.text.medium,
        )
        hint.setWordWrap(True)
        header.addWidget(hint)
        editor_frame._layout.addLayout(header)

        self.skill_entry = ExpandableTextArea(
            placeholder=SKILL_PLACEHOLDER_EXAMPLE,
            clear_placeholder_on_focus=True,
        )
        self.skill_entry.setText(
            format_skill_document(
                str(self.skill_data.get("name", "")),
                str(self.skill_data.get("description", "")),
                str(self.skill_data.get("content", "")),
            )
        )
        self.skill_entry._min_height_lines = 6
        self.skill_entry._calculate_height_from_placeholder()
        editor_frame.add(self.skill_entry, stretch=1)
        self._main_layout.addWidget(editor_frame, stretch=1)

        button_layout = QHBoxLayout()
        button_layout.setSpacing(theme.config.spacing.medium)

        save_btn = PrimaryButton(text="Save Changes")
        save_btn.clicked.connect(self.on_save)
        button_layout.addWidget(save_btn)

        cancel_btn = PrimaryButton(text="Cancel")
        cancel_btn.clicked.connect(self.reject)
        button_layout.addWidget(cancel_btn)

        self._main_layout.addLayout(button_layout)
        self.skill_entry.setFocus()

    def on_save(self) -> None:
        raw_text = self.skill_entry.text().strip()
        try:
            parse_skill_document(raw_text)
        except SkillParseError as exc:
            QMessageBox.warning(self, "Validation Error", str(exc))
            return

        self.result_saved = True
        self.new_raw_text = raw_text
        self.accept()


class QtSkillsSubView(QWidget):
    """Sub-view for managing Amend-only skills when using a local OpenAI-compatible endpoint."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.logger = logging.getLogger(self.__class__.__name__)
        self.controller: Any = None
        self.skills: List[Dict[str, Any]] = []
        self.setup_ui()

    def set_controller(self, controller: Any) -> None:
        self.controller = controller
        self.controller.skills_loaded.connect(self.on_skills_loaded)
        self.controller.local_endpoint_state_changed.connect(self.on_local_endpoint_state_changed)
        self.controller.operation_error.connect(self.show_error)

        self.on_local_endpoint_state_changed(self.controller.is_local_endpoint_enabled())
        self.controller.refresh_skills()

    def setup_ui(self) -> None:
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        self.mode_stack = QStackedWidget(self)
        main_layout.addWidget(self.mode_stack, stretch=1)

        self.disabled_panel = self._build_disabled_panel()
        self.editor_panel = self._build_editor_panel()

        self.mode_stack.addWidget(self.disabled_panel)
        self.mode_stack.addWidget(self.editor_panel)
        self.mode_stack.setCurrentWidget(self.disabled_panel)

    def _build_disabled_panel(self) -> QWidget:
        wrapper = TransparentWidget()
        layout = QVBoxLayout(wrapper)
        layout.setContentsMargins(
            theme.config.spacing.large,
            theme.config.spacing.large,
            theme.config.spacing.large,
            theme.config.spacing.large,
        )
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        card = BaseContainer(
            layout="vertical",
            bg_color="transparent",
            border_color=theme.config.shapes.light,
            border_radius=theme.config.radius.rounded,
        )
        card.setMaximumWidth(560)
        card_layout = card.layout()
        card_layout.setContentsMargins(
            theme.config.spacing.large,
            theme.config.spacing.large,
            theme.config.spacing.large,
            theme.config.spacing.large,
        )
        card_layout.setSpacing(theme.config.spacing.medium)

        card.add(
            Tile(
                "Local Endpoint Required",
                "Skills are only available in Amend mode when using your own local\n"
                "OpenAI-compatible endpoint. They are disabled for shipped on-device\n"
                "models to avoid overloading their fixed context windows.",
            )
        )

        redirect_btn = PrimaryButton(text="Open Settings")
        redirect_btn.clicked.connect(self.on_open_settings_clicked)
        card_layout.addWidget(redirect_btn, alignment=Qt.AlignmentFlag.AlignCenter)

        layout.addWidget(card)
        return wrapper

    def _build_editor_panel(self) -> QWidget:
        panel = TwoColumnLayout("Add Skill", "Manage Skills", self)
        self.setup_add_skill_form(panel.left_content)
        self.setup_manage_skills_panel(panel.right_content)
        return panel

    def setup_add_skill_form(self, content: Any) -> None:
        content._layout.setSpacing(theme.config.spacing.medium)

        header = QVBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(theme.config.spacing.tiny)
        header.addWidget(BodyLabel("Skill:"))
        hint = SmallLabel(SKILL_FORMAT_HINT, color=theme.config.text.medium)
        hint.setWordWrap(True)
        header.addWidget(hint)
        content._layout.addLayout(header)

        self.skill_entry = ExpandableTextArea(
            placeholder=SKILL_PLACEHOLDER_EXAMPLE,
            clear_placeholder_on_focus=True,
        )
        self.skill_entry._min_height_lines = 6
        self.skill_entry._calculate_height_from_placeholder()
        content.add(self.skill_entry, stretch=1)

        self.add_skill_btn = PrimaryButton(text="Add Skill")
        self.add_skill_btn.clicked.connect(self.on_add_skill_clicked)
        content.add(self.add_skill_btn)

    def setup_manage_skills_panel(self, content: Any) -> None:
        self.skills_list_widget = TransparentWidget()
        self.skills_list_layout = QVBoxLayout(self.skills_list_widget)
        self.skills_list_layout.setSpacing(theme.config.container.list_item_spacing)
        self.skills_list_layout.setContentsMargins(0, 0, theme.config.spacing.small, 0)

        scroll_area = ScrollableContainer()
        scroll_area.content_layout.addWidget(self.skills_list_widget)
        content.add(scroll_area, stretch=1)

    def on_local_endpoint_state_changed(self, enabled: bool) -> None:
        self.mode_stack.setCurrentWidget(self.editor_panel if enabled else self.disabled_panel)

    def on_open_settings_clicked(self) -> None:
        if self.controller is not None:
            self.controller.open_settings()

    def on_skills_loaded(self, skills: List[Dict[str, Any]]) -> None:
        self.skills = list(skills)
        self.display_skills(self.skills)
        self.logger.info("Skills loaded: %s total", len(self.skills))

    def display_skills(self, skills: List[Dict[str, Any]]) -> None:
        while self.skills_list_layout.count():
            item = self.skills_list_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        if not skills:
            empty_label = BodyLabel(
                "No skills yet.\nAdd a skill in the left panel to use it in Amend mode.",
                align="center",
                color=theme.config.text.medium,
            )
            self.skills_list_layout.addWidget(empty_label)
        else:
            for skill in skills:
                self.create_skill_item(skill)

        self.skills_list_layout.addStretch()

    def create_skill_item(self, skill_data: Dict[str, Any]) -> None:
        item_widget = TransparentWidget()
        item_widget.setProperty("itemType", "list_item")
        item_layout = QHBoxLayout(item_widget)
        item_layout.setContentsMargins(
            0,
            theme.config.container.list_item_padding_vertical,
            0,
            theme.config.container.list_item_padding_vertical,
        )
        item_layout.setSpacing(theme.config.spacing.small)

        name_label = SmallLabel(str(skill_data.get("name", "Unnamed")), color=theme.config.text.medium)
        item_layout.addWidget(name_label, stretch=1)

        edit_btn = PrimaryButton(text="Edit")
        edit_btn.setFixedWidth(theme.config.components.button_action_width - 10)
        edit_btn.clicked.connect(lambda checked=False, s=skill_data: self.on_edit_skill(s))
        item_layout.addWidget(edit_btn)

        delete_btn = DeleteButton(command=lambda checked=False, sid=skill_data.get("id", ""): self.on_delete_skill(sid))
        item_layout.addWidget(delete_btn)

        self.skills_list_layout.insertWidget(self.skills_list_layout.count() - 1, item_widget)

    def on_add_skill_clicked(self) -> None:
        raw_text = self.skill_entry.text().strip()
        if not self.controller:
            self.show_error("Controller not initialized.")
            return

        if self.controller.add_skill(raw_text):
            self.skill_entry.clear()

    def on_edit_skill(self, skill_data: Dict[str, Any]) -> None:
        if not self.controller:
            self.show_error("Controller not initialized.")
            return
        dialog = SkillEditDialog(skill_data, self)
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.result_saved and dialog.new_raw_text:
            self.controller.update_skill(skill_data["id"], dialog.new_raw_text)

    def on_delete_skill(self, skill_id: str) -> None:
        if self.controller and skill_id:
            self.controller.delete_skill(skill_id)

    def show_error(self, message: str) -> None:
        QMessageBox.critical(self, "Skills", message)
