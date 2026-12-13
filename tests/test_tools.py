"""Інструменти: стандартний JSON-формат {status, data/error}, обробка помилок, ризиковий tool і preview."""

import json

import inventory as inv
from conftest import UPGRADE_ARGS
from langgraph.prebuilt.tool_node import ToolInvocationError
from pydantic import ValidationError
from tools import (
    check_lifecycle,
    get_device_details,
    get_subnet_usage,
    handle_tool_error,
    preview_firmware_upgrade,
    run_tool,
    schedule_firmware_upgrade,
    search_devices,
    tool_status,
)


def parse(output: str) -> dict:
    data = json.loads(output)
    assert data["status"] in ("ok", "error")
    assert ("data" in data) if data["status"] == "ok" else ("error" in data and "code" in data)
    return data


def test_search_devices_ok_format():
    data = parse(search_devices.invoke({"site": "LVIV-DC1", "device_type": "switch"}))
    assert data["status"] == "ok"
    assert data["data"]["count"] == len(data["data"]["devices"]) > 0
    assert all(d["site"] == "LVIV-DC1" and d["device_type"] == "switch" for d in data["data"]["devices"])


def test_search_devices_unknown_site_is_error_with_hint():
    data = parse(search_devices.invoke({"site": "KHARKIV-DC1"}))
    assert data["code"] == "not_found"
    assert {s["code"] for s in data["known_sites"]} == {"KYIV-DC1", "LVIV-DC1", "ODESA-OF1"}


def test_get_device_details_and_not_found_suggestions():
    card = parse(get_device_details.invoke({"hostname": "kyiv-core-sw01"}))["data"]
    assert card["mgmt_ip"] and card["mgmt_subnet"] and "neighbors" in card
    missing = parse(get_device_details.invoke({"hostname": "kyiv-core-sw1"}))
    assert missing["code"] == "not_found" and "kyiv-core-sw01" in missing["similar_hostnames"]


def test_get_subnet_usage_free_addresses():
    data = parse(get_subnet_usage.invoke({"site": "ODESA-OF1", "show_free": 3}))["data"]
    assert data["cidr"] == "10.30.0.0/27"
    assert len(data["first_free"]) == 3 and data["free"] + data["used"] == data["total_usable"]


def test_check_lifecycle_reports_outdated_firmware():
    data = parse(check_lifecycle.invoke({"hostnames": ["odesa-core-sw01"]}))["data"]
    report = data["devices"][0]
    assert report["firmware"] == {"current": "17.9.4a", "recommended": "17.12.4", "status": "outdated"}


def test_check_lifecycle_all_unknown_is_error():
    assert parse(check_lifecycle.invoke({"hostnames": ["nope-sw99"]}))["code"] == "not_found"


def test_run_tool_turns_validation_error_into_json():
    data = parse(run_tool(get_device_details, {"hostname": "10.10.0.21"}))
    assert data["code"] == "validation_error" and "IP-адреса" in data["error"]


def test_handle_tool_error_for_tool_node():
    try:
        get_device_details.invoke({"hostname": "bad host"})
    except ValidationError as e:
        wrapped = ToolInvocationError("get_device_details", e, {"hostname": "bad host"})
    data = parse(handle_tool_error(wrapped))
    assert data["code"] == "validation_error" and "get_device_details" in data["error"]
    assert parse(handle_tool_error(RuntimeError("disk")))["code"] == "internal_error"


def test_tool_status_helper():
    assert tool_status('{"status": "ok", "data": {}}') == "ok"
    assert tool_status('{"status": "error", "code": "not_found", "error": "x"}') == "not_found"


def test_preview_accepts_valid_upgrade_and_builds_card():
    check = preview_firmware_upgrade(UPGRADE_ARGS)
    assert check["ok"]
    assert check["details"]["current_version"] == "17.9.4a" and check["details"]["risk"] == "високий"


def test_preview_rejects_wrong_version_window_and_up_to_date():
    assert "не затверджена" in preview_firmware_upgrade({**UPGRADE_ARGS, "target_version": "17.15.1"})["error"]
    assert "не входить у вікно" in preview_firmware_upgrade({**UPGRADE_ARGS, "window_start": "2026-12-16 12:00"})["error"]
    assert "мораторій" in preview_firmware_upgrade({**UPGRADE_ARGS, "window_start": "2026-12-26 22:00"})["error"]


def test_schedule_creates_change_request(change_log):
    data = parse(schedule_firmware_upgrade.invoke(UPGRADE_ARGS))
    assert data["status"] == "ok"
    assert data["data"]["change_request"]["id"].startswith("CHG-2026-")
    assert inv.find_scheduled_change("odesa-core-sw01")["status"] == "scheduled"
    # повторне планування того самого пристрою відхиляється системою
    assert parse(schedule_firmware_upgrade.invoke(UPGRADE_ARGS))["code"] == "rejected_by_system"
