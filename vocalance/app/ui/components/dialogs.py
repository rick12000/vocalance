from typing import Any, Callable, Dict, List, Optional, Tuple

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QDialog, QHBoxLayout, QMessageBox, QVBoxLayout, QWidget

from vocalance.app.ui.components.buttons import DangerButton, DeleteButton, PrimaryButton
from vocalance.app.ui.components.inputs import ExpandableTextArea, TextInput
from vocalance.app.ui.components.labels import BodyLabel, SectionTitle, SmallLabel
from vocalance.app.ui.qt_theme import theme


def _get_main_window(widget: Optional[QWidget]) -> Optional[QWidget]:
    """Return the nearest ``QMainWindow`` ancestor of ``widget``, if any."""
    from PySide6.QtWidgets import QMainWindow

    current = widget
    while current is not None:
        if isinstance(current, QMainWindow):
            return current
        current = current.parentWidget()
    return None


def _center_on_parent(dialog: QDialog, parent: Optional[QWidget] = None) -> None:
    """Center ``dialog`` on the main window, parent geometry, or the screen."""
    main_window = _get_main_window(parent)
    center_on = main_window if main_window else parent

    if center_on:
        parent_rect = center_on.geometry()
        dialog_size = dialog.size()
        x = parent_rect.x() + (parent_rect.width() - dialog_size.width()) // 2
        y = parent_rect.y() + (parent_rect.height() - dialog_size.height()) // 2
        dialog.move(x, y)
    else:
        screen = dialog.screen()
        if screen:
            screen_geometry = screen.availableGeometry()
            x = (screen_geometry.width() - dialog.width()) // 2
            y = (screen_geometry.height() - dialog.height()) // 2
            dialog.move(x, y)


class BaseDialog(QDialog):
    """Base dialog class with consistent styling and centering.

    Provides common dialog setup including:
    - Consistent window flags
    - Modal behavior
    - Automatic centering on parent
    - Themed background from QSS
    """

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        title: str = "",
        min_width: Optional[int] = None,
        min_height: Optional[int] = None,
    ) -> None:
        super().__init__(parent)

        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.WindowTitleHint | Qt.WindowType.WindowCloseButtonHint)
        self.setModal(True)

        if title:
            self.setWindowTitle(title)

        if min_width is None:
            min_width = theme.config.components.dialog_width
        if min_height is None:
            min_height = theme.config.components.dialog_min_height

        self.setMinimumWidth(min_width)
        self.setMinimumHeight(min_height)

        self._main_layout = QVBoxLayout(self)
        self._main_layout.setContentsMargins(
            theme.config.container.box_padding,
            theme.config.container.box_padding,
            theme.config.container.box_padding,
            theme.config.container.box_padding,
        )
        self._main_layout.setSpacing(theme.config.container.box_spacing_between)

    def exec(self) -> int:
        """Show centered on the main window (or parent), then run the modal loop."""
        self.adjustSize()
        _center_on_parent(self, self.parent())
        return super().exec()


class CommandEditDialog(BaseDialog):
    """Dialog for editing command phrases.

    Provides interface to:
    - View command description
    - Edit command phrase
    - Delete custom commands
    """

    def __init__(self, command, parent: Optional[QWidget] = None) -> None:
        """Initialize command edit dialog.

        Args:
            command: AutomationCommand instance to edit.
            parent: Parent widget.
        """
        super().__init__(
            parent=parent,
            title=f"Edit Command: {command.command_key}",
            min_width=500,
        )

        self.command = command
        self.result_action = None
        self.new_phrase_value = None

        self._setup_ui()

    def _setup_ui(self) -> None:
        """Build the dialog UI."""
        from PySide6.QtGui import QColor, QPalette

        from vocalance.app.ui.components.layouts import Box

        palette = self.palette()
        palette.setColor(QPalette.ColorRole.Window, QColor(theme.config.shapes.darkest))
        self.setPalette(palette)
        self.setAutoFillBackground(True)

        desc_frame = Box()
        desc_title = SectionTitle("Description")
        desc_frame.add(desc_title)

        desc_text = self._get_command_description()
        desc_label = BodyLabel(desc_text)
        desc_label.setWordWrap(True)
        desc_frame.add(desc_label)

        self._main_layout.addWidget(desc_frame)

        edit_frame = Box()

        edit_title = SmallLabel("Edit Command Phrase:", color=theme.config.text.medium)
        edit_frame.add(edit_title)

        self.entry = TextInput()
        self.entry.setText(self.command.command_key)
        self.entry.selectAll()
        edit_frame.add(self.entry)

        save_btn = PrimaryButton(text="Save Changes")
        save_btn.clicked.connect(self._on_save)
        edit_frame.add(save_btn)

        self._main_layout.addWidget(edit_frame)

        delete_frame = Box()
        delete_title = SectionTitle("Delete Command")
        delete_frame.add(delete_title)

        if self.command.is_custom:
            delete_desc = BodyLabel("This is a custom command and can be safely deleted.")
            delete_desc.setWordWrap(True)
            delete_frame.add(delete_desc)

            delete_btn = DangerButton(text="Delete Command")
            delete_btn.clicked.connect(self._on_delete)
            delete_frame.add(delete_btn)
        else:
            delete_desc = BodyLabel("This is a built-in command and cannot be deleted.")
            delete_desc.setWordWrap(True)
            delete_frame.add(delete_desc)

        self._main_layout.addWidget(delete_frame)

        self.entry.setFocus()

    def _get_command_description(self) -> str:
        """Get a detailed description of what the command does."""
        if self.command.long_description:
            return self.command.long_description

        action_descriptions = {
            "hotkey": f"Triggers hotkey: {self.command.action_value or 'Not set'}",
            "key": f"Simulates pressing the key: {self.command.action_value or 'Not set'}",
            "key_sequence": f"Executes key sequence: {self.command.action_value or 'Not set'}",
            "click": f"Performs a mouse click action: {self.command.action_value or 'Left click'}",
            "scroll": f"Performs a scroll action: {self.command.action_value or 'Scroll'}",
            "type": f"Types the text: {self.command.action_value or 'No text set'}",
        }
        return action_descriptions.get(
            self.command.action_type,
            f"Custom action: {self.command.action_value or 'No action defined'}",
        )

    def _on_save(self) -> None:
        """Handle save button click."""
        new_phrase = self.entry.text().strip()
        if new_phrase and new_phrase != self.command.command_key:
            self.result_action = "save"
            self.new_phrase_value = new_phrase
            self.accept()
        else:
            self.reject()

    def _on_delete(self) -> None:
        """Handle delete button click."""
        if not self.command.is_custom:
            return

        self.result_action = "delete"
        self.new_phrase_value = None
        self.accept()

    def get_result(self) -> Tuple[Optional[str], Optional[str]]:
        """Get the dialog result.

        Returns:
            Tuple of (action, new_phrase) where action is 'save', 'delete', or None.
        """
        return self.result_action, self.new_phrase_value


class PromptStepsEditor(QWidget):
    """Editable or read-only ordered list of prompt steps executed sequentially."""

    steps_count_changed = Signal(int)

    def __init__(
        self,
        steps: Optional[List[str]] = None,
        read_only: bool = False,
        placeholder: str = "Enter prompt instructions for this step...",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        from vocalance.app.ui.components.layouts import ScrollableContainer

        self._read_only = read_only
        self._placeholder = placeholder
        self._step_editors: List[ExpandableTextArea] = []

        self._root_layout = QVBoxLayout(self)
        self._root_layout.setContentsMargins(0, 0, 0, 0)
        self._root_layout.setSpacing(theme.config.spacing.small)

        self._scroll_area = ScrollableContainer()
        self._steps_container = QVBoxLayout()
        self._steps_container.setContentsMargins(0, 0, theme.config.spacing.small, 0)
        self._steps_container.setSpacing(theme.config.spacing.tiny)
        self._scroll_area.content_layout.addLayout(self._steps_container)
        self._scroll_area.content_layout.addStretch()
        self._root_layout.addWidget(self._scroll_area, stretch=1)

        self._add_step_btn: Optional[PrimaryButton] = None
        if not self._read_only:
            self._add_step_btn = PrimaryButton(text="+ Add Step")
            self._add_step_btn.clicked.connect(self._on_add_step)
            self._root_layout.addWidget(self._add_step_btn)

        self.set_steps(steps if steps else [""])

    def _clear_layout(self) -> None:
        while self._steps_container.count():
            item = self._steps_container.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._step_editors.clear()

    def _sync_current_texts(self) -> List[str]:
        return [editor.text() for editor in self._step_editors]

    def _on_add_step(self) -> None:
        current = self._sync_current_texts()
        current.append("")
        self.set_steps(current)
        QTimer.singleShot(0, self._scroll_to_bottom)

    def _scroll_to_bottom(self) -> None:
        bar = self._scroll_area.verticalScrollBar()
        if bar is not None:
            bar.setValue(bar.maximum())

    def _on_remove_step(self, index: int) -> None:
        current = self._sync_current_texts()
        if len(current) <= 1 or index < 0 or index >= len(current):
            return
        current.pop(index)
        self.set_steps(current)

    def set_steps(self, steps: List[str]) -> None:
        from vocalance.app.ui.components.layouts import BaseContainer

        values = list(steps) if steps else [""]
        self._clear_layout()

        total = len(values)
        for index, value in enumerate(values):
            if index > 0:
                arrow = SmallLabel("↓  then", align="center", color=theme.config.text.medium)
                self._steps_container.addWidget(arrow)

            card = BaseContainer(
                layout="vertical",
                bg_color=theme.config.shapes.darkest,
                border_color=theme.config.shapes.medium,
                border_radius=theme.config.radius.small,
            )
            card_layout = card.layout()
            card_layout.setContentsMargins(
                theme.config.spacing.small,
                theme.config.spacing.small,
                theme.config.spacing.small,
                theme.config.spacing.small,
            )
            card_layout.setSpacing(theme.config.spacing.tiny)

            header = QHBoxLayout()
            header.setContentsMargins(0, 0, 0, 0)
            header.setSpacing(theme.config.spacing.tiny)

            step_label = SmallLabel(f"Step {index + 1} of {total}", color=theme.config.text.light)
            header.addWidget(step_label, 1)

            if not self._read_only:
                remove_btn = DeleteButton(command=lambda _checked=False, idx=index: self._on_remove_step(idx))
                remove_btn.setEnabled(total > 1)
                remove_btn.setToolTip("Remove step")
                header.addWidget(remove_btn)

            card_layout.addLayout(header)

            step_placeholder = (
                self._placeholder if index == 0 else "e.g. Convert numbers to digits and break long text into paragraphs."
            )
            editor = ExpandableTextArea(placeholder=step_placeholder)
            editor.setText(value)
            if self._read_only:
                editor.setReadOnly(True)
            card_layout.addWidget(editor)

            self._step_editors.append(editor)
            self._steps_container.addWidget(card)

        self.steps_count_changed.emit(total)

    def get_steps(self) -> List[str]:
        return [editor.text().strip() for editor in self._step_editors if editor.text().strip()]

    def clear(self) -> None:
        self.set_steps([""])


class PromptEditDialog(BaseDialog):
    """Dialog for viewing or editing multi-step dictation instructions."""

    def __init__(self, prompt_data: Dict[str, Any], parent: Optional[QWidget] = None, read_only: bool = False) -> None:
        """Initialize instruction edit/view dialog.

        Args:
            prompt_data: Dictionary containing instruction 'name', 'steps', and/or 'text'.
            parent: Parent widget.
            read_only: If True, displays the sequential prompts without allowing edits.
        """
        title_prefix = "View" if read_only else "Edit"
        super().__init__(
            parent=parent,
            title=f"{title_prefix}: {prompt_data.get('name', 'Unnamed')}",
            min_width=560,
            min_height=480,
        )

        self.prompt_data = prompt_data
        self.read_only = read_only
        self.result_saved = False
        self.new_name: Optional[str] = None
        self.new_text: Optional[str] = None
        self.new_steps: List[str] = []

        self._setup_ui()

    def _initial_steps(self) -> List[str]:
        steps = self.prompt_data.get("steps")
        if isinstance(steps, list):
            cleaned = [str(step).strip() for step in steps if str(step).strip()]
            if cleaned:
                return cleaned
        text = str(self.prompt_data.get("text", "")).strip()
        return [text] if text else [""]

    def _format_steps_label(self, count: int) -> str:
        noun = "step" if count == 1 else "steps"
        mode_note = " (read-only built-in sequence)" if self.read_only else ""
        return f"Sequential Prompts ({count} {noun}){mode_note}:"

    def _on_steps_count_changed(self, count: int) -> None:
        self._instructions_label.setText(self._format_steps_label(count))

    def _setup_ui(self) -> None:
        """Build the dialog UI."""
        from PySide6.QtGui import QColor, QPalette

        from vocalance.app.ui.components.layouts import BaseContainer

        palette = self.palette()
        palette.setColor(QPalette.ColorRole.Window, QColor(theme.config.shapes.darkest))
        self.setPalette(palette)
        self.setAutoFillBackground(True)

        # Single container for all content
        main_container = BaseContainer(
            layout="vertical",
            bg_color=theme.config.shapes.dark,
            border_radius=theme.config.radius.rounded,
        )
        container_layout = main_container.layout()
        container_layout.setContentsMargins(
            theme.config.container.box_padding,
            theme.config.container.box_padding,
            theme.config.container.box_padding,
            theme.config.container.box_padding,
        )
        container_layout.setSpacing(theme.config.spacing.medium)

        title_label = SmallLabel("Instruction Title:", color=theme.config.text.medium)
        container_layout.addWidget(title_label)

        self.title_entry = TextInput()
        self.title_entry.setText(self.prompt_data.get("name", ""))
        if self.read_only:
            self.title_entry.setReadOnly(True)
        container_layout.addWidget(self.title_entry)

        initial_steps = self._initial_steps()
        self._instructions_label = SmallLabel(
            self._format_steps_label(len(initial_steps)),
            color=theme.config.text.medium,
        )
        container_layout.addWidget(self._instructions_label)

        self.steps_editor = PromptStepsEditor(
            steps=initial_steps,
            read_only=self.read_only,
        )
        self.steps_editor.steps_count_changed.connect(self._on_steps_count_changed)
        container_layout.addWidget(self.steps_editor, 1)

        button_layout = QHBoxLayout()
        button_layout.setSpacing(theme.config.spacing.medium)

        if self.read_only:
            close_btn = PrimaryButton(text="Close")
            close_btn.clicked.connect(self.reject)
            button_layout.addWidget(close_btn)
        else:
            save_btn = PrimaryButton(text="Save Changes")
            save_btn.clicked.connect(self._on_save)
            button_layout.addWidget(save_btn)

            cancel_btn = DangerButton(text="Cancel")
            cancel_btn.clicked.connect(self.reject)
            button_layout.addWidget(cancel_btn)

        container_layout.addLayout(button_layout)

        self._main_layout.addWidget(main_container)

    def _on_save(self) -> None:
        """Handle save button click."""
        new_name = self.title_entry.text().strip()
        new_steps = self.steps_editor.get_steps()

        if not new_name:
            QMessageBox.warning(self, "Validation Error", "Please enter a title for the instruction.")
            return

        if not new_steps:
            QMessageBox.warning(self, "Validation Error", "Please enter at least one prompt step.")
            return

        self.result_saved = True
        self.new_name = new_name
        self.new_steps = new_steps
        self.new_text = "\n\n".join(new_steps)
        self.accept()


def _create_dialog_base(
    message: str,
    parent: Optional[QWidget] = None,
    button_configs: Optional[list[tuple[str, str, Callable[[], Any]]]] = None,
) -> Any:
    """Build a small ``BaseDialog`` with a message and optional button row; return the clicked callback result."""
    result: list[Any] = [None]

    dialog = BaseDialog(parent=parent)

    message_label = BodyLabel(message, align="center")
    message_label.setWordWrap(True)
    message_label.setMaximumWidth(theme.config.components.dialog_message_max_width)
    dialog._main_layout.addWidget(message_label)

    if button_configs:
        button_layout = QHBoxLayout()
        button_layout.setSpacing(theme.config.spacing.medium)

        for btn_text, btn_type, btn_callback in button_configs:
            if btn_type == "danger":
                btn = DangerButton(text=btn_text)
            else:
                btn = PrimaryButton(text=btn_text)

            def on_click(*args, callback=btn_callback):
                if callable(callback):
                    result[0] = callback()
                else:
                    result[0] = callback
                dialog.accept()

            btn.clicked.connect(on_click)
            button_layout.addWidget(btn)

        dialog._main_layout.addLayout(button_layout)

    dialog.exec()
    return result[0]


def askokcancel(message: str, parent: Optional[QWidget] = None) -> bool:
    """Show a themed OK/Cancel dialog."""
    result = _create_dialog_base(
        message=message,
        parent=parent,
        button_configs=[
            ("OK", "primary", lambda: True),
            ("Cancel", "primary", lambda: False),
        ],
    )
    return result if result is not None else False


def askyesno(message: str, parent: Optional[QWidget] = None) -> bool:
    """Show a themed Yes/No dialog."""
    result = _create_dialog_base(
        message=message,
        parent=parent,
        button_configs=[
            ("Yes", "danger", lambda: True),
            ("No", "primary", lambda: False),
        ],
    )
    return result if result is not None else False


def showinfo(message: str, parent: Optional[QWidget] = None) -> None:
    """Show a themed info dialog."""
    _create_dialog_base(
        message=message,
        parent=parent,
        button_configs=[
            ("OK", "primary", lambda: None),
        ],
    )


def showerror(message: str, parent: Optional[QWidget] = None) -> None:
    """Show a themed error dialog."""
    _create_dialog_base(
        message=message,
        parent=parent,
        button_configs=[
            ("OK", "primary", lambda: None),
        ],
    )


def showwarning(message: str, parent: Optional[QWidget] = None) -> None:
    """Show a themed warning dialog."""
    _create_dialog_base(
        message=message,
        parent=parent,
        button_configs=[
            ("OK", "primary", lambda: None),
        ],
    )


def qt_showinfo(message: str, title: str = "Information", parent: Optional[QWidget] = None) -> None:
    """Show a native Qt info message box."""
    QMessageBox.information(parent, title, message)


def qt_showerror(message: str, title: str = "Error", parent: Optional[QWidget] = None) -> None:
    """Show a native Qt error message box."""
    QMessageBox.critical(parent, title, message)


def qt_showwarning(message: str, title: str = "Warning", parent: Optional[QWidget] = None) -> None:
    """Show a native Qt warning message box."""
    QMessageBox.warning(parent, title, message)


def qt_askyesno(message: str, title: str = "Question", parent: Optional[QWidget] = None) -> bool:
    """Show a native Qt yes/no dialog."""
    reply = QMessageBox.question(
        parent,
        title,
        message,
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        QMessageBox.StandardButton.No,
    )
    return reply == QMessageBox.StandardButton.Yes


def qt_askokcancel(message: str, title: str = "Confirm", parent: Optional[QWidget] = None) -> bool:
    """Show a native Qt ok/cancel dialog."""
    reply = QMessageBox.question(
        parent,
        title,
        message,
        QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
        QMessageBox.StandardButton.Cancel,
    )
    return reply == QMessageBox.StandardButton.Ok
