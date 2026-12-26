import logging
from typing import Any, Dict, List, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QHBoxLayout, QMessageBox, QPushButton, QRadioButton, QStackedWidget, QVBoxLayout, QWidget

from vocalance.app.ui.components.buttons import DeleteButton, PrimaryButton
from vocalance.app.ui.components.dialogs import PromptEditDialog, PromptStepsEditor
from vocalance.app.ui.components.inputs import TextInput
from vocalance.app.ui.components.labels import BodyLabel, SmallLabel
from vocalance.app.ui.components.layouts import (
    BaseContainer,
    ScrollableContainer,
    TransparentBox,
    TransparentWidget,
    TwoColumnLayout,
)
from vocalance.app.ui.features.dictation.alias_subview import QtDictationAliasSubView
from vocalance.app.ui.features.dictation.hotword_subview import QtHotwordSubView
from vocalance.app.ui.features.dictation.skill_subview import QtSkillsSubView
from vocalance.app.ui.qt_theme import theme
from vocalance.app.utils.llm_dep_check import llm_deps_available


class TabButton(QPushButton):
    """Styled pill-shaped tab button for horizontal menu navigation."""

    def __init__(self, text: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(text, parent)
        self.chosen = False
        self.setMinimumHeight(32)
        self.setMinimumWidth(90)

        # Set font directly - use display font with medium size
        self.setFont(theme.get_font(size="medium", weight="semibold", display=True))

        self.apply_style()

    def apply_style(self) -> None:
        """Apply styling based on selection state - pill-shaped buttons."""
        if self.chosen:
            # Selected state: dark background with full styling
            self.setStyleSheet(f"""
                TabButton {{
                    background-color: {theme.config.shapes.dark};
                    color: {theme.config.text.light};
                    border: none;
                    border-radius: 16px;
                    padding: 4px 16px;
                }}
                TabButton:hover {{
                    background-color: {theme.config.shapes.dark};
                }}
                """)
        else:
            # Unselected state: transparent background
            self.setStyleSheet(f"""
                TabButton {{
                    background-color: transparent;
                    color: {theme.config.text.medium};
                    border: none;
                    border-radius: 16px;
                    padding: 4px 16px;
                }}
                TabButton:hover {{
                    background-color: {theme.config.shapes.dark};
                    color: {theme.config.text.light};
                }}
                """)

    def set_selected(self, selected: bool) -> None:
        """Set the selection state of the button."""
        self.chosen = selected
        self.apply_style()

    def is_selected(self) -> bool:
        """Check if the button is selected."""
        return self.chosen


class QtPromptsSubView(QWidget):
    """Sub-view for managing dictation prompts.

    This is the original prompts management functionality extracted as a sub-view.
    """

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        """Initialize prompts sub-view."""
        super().__init__(parent)

        self.logger = logging.getLogger(self.__class__.__name__)
        self.controller = None
        self.prompts_list: List[Dict[str, Any]] = []
        self.current_prompt_id = None
        self.prompt_radio_buttons = {}

        self.setup_ui()

    def set_controller(self, controller: Any) -> None:
        self.controller = controller

        self.controller.prompts_loaded.connect(self.on_prompts_loaded)
        self.controller.current_prompt_updated.connect(self.on_current_prompt_updated)
        self.controller.operation_error.connect(self.on_error)
        self.controller.status_updated.connect(self.on_status_updated)

        self.logger.info("Loading prompts from controller")
        self.controller.refresh_prompts()

    def setup_ui(self) -> None:
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        self.layout_widget = TwoColumnLayout("Add Custom Instruction", "Manage Instructions", self)
        main_layout.addWidget(self.layout_widget, stretch=1)

        # Setup panels
        self.setup_add_prompt_form()
        self.setup_manage_prompts_panel()

    def setup_add_prompt_form(self) -> None:
        content = self.layout_widget.left_content

        # Instruction title input
        prompt_title_label = BodyLabel("Instruction Title:")
        content.add(prompt_title_label)
        self.title_entry = TextInput(placeholder="e.g. Email Formatting")
        content.add(self.title_entry)

        # Sequential prompt steps
        prompt_instructions_label = BodyLabel("Sequential Prompts:")
        content.add(prompt_instructions_label)

        self.steps_editor = PromptStepsEditor(
            placeholder="e.g. Fix transcription errors, punctuation, and capitalization. Keep original wording."
        )
        content.add(self.steps_editor, stretch=1)

        # Add button
        self.add_prompt_btn = PrimaryButton(text="Add Instruction")
        self.add_prompt_btn.clicked.connect(self.on_add_prompt_clicked)
        content.add(self.add_prompt_btn)

    def setup_manage_prompts_panel(self) -> None:
        content = self.layout_widget.right_content

        # Prompts list widget
        self.prompts_list_widget = TransparentWidget()
        self.prompts_list_layout = QVBoxLayout(self.prompts_list_widget)
        self.prompts_list_layout.setSpacing(theme.config.container.list_item_spacing)
        self.prompts_list_layout.setContentsMargins(0, 0, theme.config.spacing.small, 0)

        # Scroll area for prompts
        scroll_area = ScrollableContainer()
        scroll_area.content_layout.addWidget(self.prompts_list_widget)
        content.add(scroll_area, stretch=1)

    def on_prompts_loaded(self, prompts: List[Dict[str, Any]]) -> None:
        self.prompts_list = prompts
        self.current_prompt_id = self.controller.get_current_prompt_id() if self.controller else None
        self.display_prompts(prompts)
        self.logger.info("Prompts loaded: %s total", len(prompts))

    def on_current_prompt_updated(self, prompt_id: str) -> None:
        self.current_prompt_id = prompt_id
        if prompt_id in self.prompt_radio_buttons:
            self.prompt_radio_buttons[prompt_id].setChecked(True)
        self.logger.info("Current prompt updated: %s", prompt_id)

    def on_status_updated(self, message: str, is_error: bool) -> None:
        if is_error:
            self.show_error(message)

    def on_error(self, error_msg: str) -> None:
        self.show_error(error_msg)

    def display_prompts(self, prompts: List[Dict[str, Any]]) -> None:
        # Clear existing items
        while self.prompts_list_layout.count():
            item = self.prompts_list_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        self.prompt_radio_buttons.clear()

        if not prompts:
            empty_label = BodyLabel("No prompts available.", align="center", color=theme.config.text.medium)
            self.prompts_list_layout.addWidget(empty_label)
        else:
            for prompt in prompts:
                self.create_prompt_item(prompt)

        self.prompts_list_layout.addStretch()

    @staticmethod
    def prompt_steps_for_display(prompt_data: Dict[str, Any]) -> List[str]:
        steps = prompt_data.get("steps")
        if isinstance(steps, list):
            cleaned = [str(step).strip() for step in steps if str(step).strip()]
            if cleaned:
                return cleaned
        text = str(prompt_data.get("text", "")).strip()
        return [text] if text else []

    def create_prompt_item(self, prompt_data: Dict[str, Any]) -> None:
        # Create item widget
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

        # Radio button
        radio = QRadioButton()
        prompt_id = prompt_data.get("id", "")
        is_current = prompt_data.get("is_current", False) or (prompt_id == self.current_prompt_id)
        radio.setChecked(is_current)
        radio.toggled.connect(lambda checked, pid=prompt_id: self.on_radio_selected(pid, checked))
        self.prompt_radio_buttons[prompt_id] = radio
        item_layout.addWidget(radio)

        # Instruction name + sequential step summary
        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(2)

        name_label = SmallLabel(prompt_data.get("name", "Unnamed"), color=theme.config.text.medium)
        text_col.addWidget(name_label)

        steps = self.prompt_steps_for_display(prompt_data)
        step_count = len(steps) if steps else 1
        step_text = "1 step" if step_count == 1 else f"{step_count} steps"
        step_count_label = SmallLabel(step_text, color=theme.config.text.medium)
        text_col.addWidget(step_count_label)

        item_layout.addLayout(text_col, 1)

        # Edit / View button
        is_default = bool(prompt_data.get("is_default", False))
        edit_btn = PrimaryButton(text="View" if is_default else "Edit")
        edit_btn.setFixedWidth(theme.config.components.button_action_width - 10)
        edit_btn.clicked.connect(lambda checked, p=prompt_data: self.on_edit_prompt(p))
        item_layout.addWidget(edit_btn)

        # Delete button
        is_protected = is_default or bool(prompt_data.get("system_key"))
        delete_btn = DeleteButton(
            command=lambda checked, pid=prompt_data.get("id"): self.on_delete_prompt(pid) if not is_protected else None
        )
        delete_btn.setEnabled(not is_protected)
        item_layout.addWidget(delete_btn)

        self.prompts_list_layout.insertWidget(self.prompts_list_layout.count() - 1, item_widget)

    def on_radio_selected(self, prompt_id: str, checked: bool) -> None:
        if checked and self.controller:
            self.controller.select_prompt(prompt_id)

    def on_add_prompt_clicked(self) -> None:
        title = self.title_entry.text().strip()
        steps = self.steps_editor.get_steps()

        if not title:
            QMessageBox.warning(self, "Validation Error", "Please enter a title for the instruction.")
            return

        if not steps:
            QMessageBox.warning(self, "Validation Error", "Please enter at least one prompt step.")
            return

        if not self.controller:
            QMessageBox.critical(self, "Error", "Controller not initialized.")
            return

        if self.controller.add_prompt(title, steps=steps):
            self.title_entry.clear()
            self.steps_editor.clear()

    def on_edit_prompt(self, prompt_data: Dict[str, Any]) -> None:
        if not self.controller:
            self.show_error("Controller not initialized.")
            return

        is_default = bool(prompt_data.get("is_default", False))
        dialog = PromptEditDialog(prompt_data, self, read_only=is_default)
        if dialog.exec() == QDialog.DialogCode.Accepted and not is_default:
            if dialog.result_saved:
                self.controller.edit_prompt(
                    prompt_data["id"],
                    dialog.new_name,
                    text=dialog.new_text or "",
                    steps=dialog.new_steps,
                )
                self.logger.info("Edited instruction: %s", prompt_data["id"])

    def on_delete_prompt(self, prompt_id: str) -> None:
        if self.controller and self.controller.is_protected_prompt(prompt_id):
            QMessageBox.information(self, "Cannot Delete Prompt", "This prompt cannot be deleted.")
            return

        if self.controller:
            self.controller.delete_prompt(prompt_id)

    def show_error(self, message: str) -> None:
        QMessageBox.critical(self, "Error", message)


class QtDictationView(QWidget):
    """Qt-based dictation view with tabbed sub-views.

    Features:
    - Horizontal menu with tab buttons (Prompts, Aliases, Hot Words)
    - Stacked widget to switch between sub-views
    - Prompts sub-view: Add/edit/delete/select prompts
    - Aliases sub-view: Add/edit/delete alias substitutions
    - Hot Words sub-view: edit the spellings biased on the next dictation session
    - Real-time updates from controllers
    """

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        """Initialize dictation view."""
        super().__init__(parent)

        self.logger = logging.getLogger(self.__class__.__name__)
        self.llm_enabled = llm_deps_available()
        self.dictation_controller = None
        self.alias_controller = None
        self.hotword_controller = None
        self.skill_controller = None
        self.tab_buttons: Dict[str, TabButton] = {}

        self.setup_main_ui()
        self.logger.debug("QtDictationView initialized")

    def set_controller(self, controller: Any) -> None:
        """Set the dictation controller and connect to prompts sub-view."""
        self.dictation_controller = controller
        if self.prompts_sub_view is not None:
            self.prompts_sub_view.set_controller(controller)

    def set_alias_controller(self, controller: Any) -> None:
        """Set the alias controller and connect to aliases sub-view."""
        self.alias_controller = controller
        self.aliases_sub_view.set_controller(controller)

    def set_hotword_controller(self, controller: Any) -> None:
        """Set the hotword controller and connect to the hot words sub-view."""
        self.hotword_controller = controller
        self.hotwords_sub_view.set_controller(controller)

    def set_skill_controller(self, controller: Any) -> None:
        """Set the skill controller and connect to the skills sub-view."""
        self.skill_controller = controller
        if self.skills_sub_view is not None:
            self.skills_sub_view.set_controller(controller)

    def setup_main_ui(self) -> None:
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        self.prompts_sub_view: Optional[QtPromptsSubView] = QtPromptsSubView() if self.llm_enabled else None
        self.aliases_sub_view = QtDictationAliasSubView()
        self.hotwords_sub_view = QtHotwordSubView()
        self.skills_sub_view: Optional[QtSkillsSubView] = QtSkillsSubView() if self.llm_enabled else None

        self.setup_tab_menu()
        main_layout.addWidget(self.tab_menu_widget)
        main_layout.addSpacing(theme.config.spacing.medium)

        self.stacked_widget = QStackedWidget()
        main_layout.addWidget(self.stacked_widget, stretch=1)

        if self.prompts_sub_view is not None:
            self.stacked_widget.addWidget(self.prompts_sub_view)
        self.stacked_widget.addWidget(self.aliases_sub_view)
        self.stacked_widget.addWidget(self.hotwords_sub_view)
        if self.skills_sub_view is not None:
            self.stacked_widget.addWidget(self.skills_sub_view)
        self.select_tab("Prompts" if self.llm_enabled else "Aliases")

    def setup_tab_menu(self) -> None:
        wrapper = TransparentBox(layout="horizontal", spacing=0)
        wrapper_layout = wrapper.layout()
        wrapper_layout.setContentsMargins(0, 0, 0, 0)
        wrapper_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        outer_container = BaseContainer(
            layout="horizontal",
            bg_color="transparent",
            border_color=theme.config.shapes.medium,
            border_radius=20,
        )
        outer_container.setMaximumWidth(720)

        outer_layout = outer_container.layout()
        outer_layout.setContentsMargins(8, 4, 8, 4)
        outer_layout.setSpacing(theme.config.spacing.medium)
        outer_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        tab_names = ["Aliases", "Hot Words"]
        if self.llm_enabled:
            tab_names.insert(0, "Prompts")
            tab_names.append("Skills")
        for tab_name in tab_names:
            btn = TabButton(tab_name)
            btn.clicked.connect(lambda checked, name=tab_name: self.select_tab(name))
            self.tab_buttons[tab_name] = btn
            outer_layout.addWidget(btn)

        wrapper_layout.addStretch()
        wrapper_layout.addWidget(outer_container)
        wrapper_layout.addStretch()

        self.tab_menu_widget = wrapper

    def select_tab(self, tab_name: str) -> None:
        for name, btn in self.tab_buttons.items():
            btn.set_selected(name == tab_name)

        if tab_name == "Prompts" and self.prompts_sub_view is not None:
            self.stacked_widget.setCurrentWidget(self.prompts_sub_view)
        elif tab_name == "Aliases":
            self.stacked_widget.setCurrentWidget(self.aliases_sub_view)
        elif tab_name == "Hot Words":
            self.stacked_widget.setCurrentWidget(self.hotwords_sub_view)
        elif tab_name == "Skills" and self.skills_sub_view is not None:
            self.stacked_widget.setCurrentWidget(self.skills_sub_view)

        self.logger.debug(f"Selected tab: {tab_name}")

    def show_main_error(self, message: str) -> None:
        QMessageBox.critical(self, "Error", message)
