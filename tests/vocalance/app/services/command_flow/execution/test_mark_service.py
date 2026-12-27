from unittest.mock import AsyncMock, patch

import pytest
from conftest import skip_if_headless

skip_if_headless()

from vocalance.app.config.command_types import MarkCreateCommand, MarkDeleteCommand, MarkExecuteCommand
from vocalance.app.events.command_events import MarkCommandParsedEvent
from vocalance.app.events.mark_events import MarkUiRequestEvent


@pytest.mark.asyncio
async def test_add_mark_persists_normalized_label(mark_service):
    created, _ = await mark_service.add_mark("Home", 10, 20)
    assert created is True
    assert await mark_service.get_mark_coordinates_internal("home") == (10, 20)


@pytest.mark.asyncio
async def test_add_mark_rejects_protected_label(mark_service, mock_protected_terms_validator):
    mock_protected_terms_validator.validate_term.return_value = (False, "protected")
    created, msg = await mark_service.add_mark("show grid", 1, 2)
    assert created is False
    assert msg == "protected"
    mark_service.storage.write.assert_not_called()


@pytest.mark.asyncio
async def test_add_mark_overwrites_existing_label_silently(mark_service, mock_protected_terms_validator) -> None:
    await mark_service.add_mark("home", 1, 2)
    await mark_service.set_mark_action("home", "hover")
    mock_protected_terms_validator.validate_term.return_value = (False, "protected")

    created, create_msg = await mark_service.add_mark("Home", 3, 4)

    assert created is True
    assert create_msg
    assert await mark_service.get_mark_coordinates_internal("home") == (3, 4)
    all_marks = await mark_service.get_all_marks()
    assert all_marks["home"].action == "hover"


@pytest.mark.asyncio
async def test_execute_mark_hover_moves_without_clicking(mark_service) -> None:
    await mark_service.add_mark("home", 30, 40)
    assert await mark_service.set_mark_action("home", "hover") is True
    with patch("pyautogui.click") as mock_click, patch("pyautogui.moveTo") as mock_move:
        result = await mark_service.execute_mark("home")
    assert result is True
    mock_move.assert_called_once_with(30, 40)
    mock_click.assert_not_called()


@pytest.mark.asyncio
async def test_handle_execute_command_respects_hover_action(mark_service) -> None:
    await mark_service.add_mark("home", 15, 25)
    await mark_service.set_mark_action("home", "hover")
    command = MarkExecuteCommand(label="home")
    with patch("pyautogui.click") as mock_click, patch("pyautogui.moveTo") as mock_move:
        await mark_service.handle_mark_command_parsed(MarkCommandParsedEvent(command=command, source="speech"))
    mock_move.assert_called_once_with(15, 25)
    mock_click.assert_not_called()


@pytest.mark.asyncio
async def test_set_mark_action_reset_to_click_clears_override(mark_service) -> None:
    await mark_service.add_mark("home", 10, 20)
    await mark_service.set_mark_action("home", "hover")
    assert await mark_service.set_mark_action("home", "click") is True
    all_marks = await mark_service.get_all_marks()
    assert all_marks["home"].action == "click"
    with patch("pyautogui.click") as mock_click, patch("pyautogui.moveTo") as mock_move:
        await mark_service.execute_mark("home")
    mock_click.assert_called_once_with(10, 20)
    mock_move.assert_not_called()


@pytest.mark.asyncio
async def test_set_mark_action_missing_mark_returns_false(mark_service) -> None:
    assert await mark_service.set_mark_action("ghost", "hover") is False


@pytest.mark.asyncio
async def test_handle_ui_request_set_action_updates_mark(mark_service) -> None:
    await mark_service.add_mark("home", 5, 6)
    await mark_service.handle_mark_ui_request(MarkUiRequestEvent(op="set_action", mark_name="home", action="hover"))
    all_marks = await mark_service.get_all_marks()
    assert all_marks["home"].action == "hover"


@pytest.mark.asyncio
async def test_remove_mark_clears_action_override(mark_service) -> None:
    await mark_service.add_mark("home", 1, 2)
    await mark_service.set_mark_action("home", "hover")
    await mark_service.remove_mark("home")
    await mark_service.add_mark("home", 7, 8)
    all_marks = await mark_service.get_all_marks()
    assert all_marks["home"].action == "click"


@pytest.mark.asyncio
async def test_remove_mark_deletes_existing(mark_service):
    await mark_service.add_mark("home", 1, 2)
    assert await mark_service.remove_mark("home") is True
    assert await mark_service.get_mark_coordinates_internal("home") is None


@pytest.mark.asyncio
async def test_remove_mark_missing_reports_success(mark_service):
    assert await mark_service.remove_mark("ghost") is True


@pytest.mark.asyncio
async def test_execute_mark_clicks_stored_coordinates(mark_service):
    await mark_service.add_mark("home", 30, 40)
    with patch("pyautogui.click") as mock_click:
        result = await mark_service.execute_mark("home")
    assert result is True
    mock_click.assert_called_once_with(30, 40)


@pytest.mark.asyncio
async def test_execute_mark_missing_returns_false_without_click(mark_service):
    with patch("pyautogui.click") as mock_click:
        result = await mark_service.execute_mark("ghost")
    assert result is False
    mock_click.assert_not_called()


@pytest.mark.asyncio
async def test_reset_all_marks_returns_count_and_clears(mark_service):
    await mark_service.add_mark("a", 1, 1)
    await mark_service.add_mark("b", 2, 2)
    assert await mark_service.reset_all_marks() == 2
    assert await mark_service.get_all_marks_internal() == {}


@pytest.mark.asyncio
async def test_handle_create_command_persists_rounded_coordinates(mark_service):
    command = MarkCreateCommand(label="home", x=100.4, y=200.6)
    await mark_service.handle_mark_command_parsed(MarkCommandParsedEvent(command=command, source="speech"))
    assert await mark_service.get_mark_coordinates_internal("home") == (100, 201)


@pytest.mark.asyncio
async def test_handle_delete_command_removes_mark(mark_service):
    await mark_service.add_mark("home", 1, 2)
    command = MarkDeleteCommand(label="home")
    await mark_service.handle_mark_command_parsed(MarkCommandParsedEvent(command=command, source="speech"))
    assert await mark_service.get_mark_coordinates_internal("home") is None


@pytest.mark.asyncio
async def test_handle_execute_command_ignores_unknown_mark(mark_service):
    command = MarkExecuteCommand(label="ghost")
    with patch("pyautogui.click") as mock_click:
        await mark_service.handle_mark_command_parsed(MarkCommandParsedEvent(command=command, source="speech"))
    mock_click.assert_not_called()


@pytest.mark.parametrize("show", [True, False])
@pytest.mark.asyncio
async def test_set_visualization_includes_marks_only_when_shown(mark_service, show):
    await mark_service.add_mark("home", 1, 2)
    mark_service.event_bus = AsyncMock()
    await mark_service.set_visualization(show)
    published = mark_service.event_bus.publish.call_args.args[0]
    assert published.is_visible is show
    if show:
        assert "home" in published.marks
    else:
        assert published.marks is None


@pytest.mark.asyncio
async def test_handle_ui_request_create_persists_mark(mark_service):
    await mark_service.handle_mark_ui_request(MarkUiRequestEvent(op="create", name="home", x=5, y=6))
    assert await mark_service.get_mark_coordinates_internal("home") == (5, 6)
