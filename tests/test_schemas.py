"""Валідація Pydantic-схем інструментів і structured outputs: коректні та некоректні входи."""

from datetime import date, datetime

import pytest
from pydantic import ValidationError

from conftest import UPGRADE_ARGS
from knowledge import SearchKnowledgeInput
from plan_execute import Plan, PlanStep, ReplanDecision
from tools import (
    CheckLifecycleInput,
    DeviceDetailsInput,
    ScheduleUpgradeInput,
    SearchDevicesInput,
    SubnetUsageInput,
)


def test_search_devices_normalizes_aliases_and_case():
    params = SearchDevicesInput.model_validate({"site": "lviv-dc1", "device_type": "Комутатор", "role": "ядро"})
    assert (params.site, params.device_type, params.role) == ("LVIV-DC1", "switch", "core")


def test_search_devices_blank_optional_values_are_ignored():
    params = SearchDevicesInput.model_validate({"site": "", "vendor": "null", "limit": 5})
    assert params.site is None and params.vendor is None and params.limit == 5


def test_device_details_accepts_fqdn():
    assert DeviceDetailsInput(hostname=" KYIV-CORE-SW01.corp.local ").hostname == "kyiv-core-sw01"


def test_check_lifecycle_splits_string_and_deduplicates():
    params = CheckLifecycleInput.model_validate({"hostnames": "odesa-fw01, odesa-fw01; lviv-acc-sw01", "as_of": "2026-12-01"})
    assert params.hostnames == ["odesa-fw01", "lviv-acc-sw01"]
    assert params.as_of == date(2026, 12, 1)


def test_schedule_upgrade_parses_iso_datetime():
    params = ScheduleUpgradeInput.model_validate({**UPGRADE_ARGS, "window_start": "2026-12-19T22:00:00"})
    assert params.window_start == datetime(2026, 12, 19, 22, 0)


def test_subnet_usage_by_site_with_purpose_alias():
    params = SubnetUsageInput.model_validate({"site": "odesa-of1", "purpose": "mgmt"})
    assert (params.site, params.purpose, params.cidr) == ("ODESA-OF1", "management", None)


@pytest.mark.parametrize("site", ["Odesa", "KYIV DC1", "київ-dc1"])
def test_search_devices_rejects_bad_site_code(site):
    with pytest.raises(ValidationError, match="Некоректний код майданчика"):
        SearchDevicesInput(site=site)


def test_search_devices_rejects_unknown_type_and_limit():
    with pytest.raises(ValidationError, match="Невідоме значення типу пристрою"):
        SearchDevicesInput(device_type="printer")
    with pytest.raises(ValidationError, match="limit має бути від 1 до 50"):
        SearchDevicesInput(limit=500)


def test_unknown_parameter_is_forbidden():
    with pytest.raises(ValidationError, match="Невідомі параметри: color"):
        SearchDevicesInput.model_validate({"site": "KYIV-DC1", "color": "red"})


def test_device_details_rejects_ip_instead_of_hostname():
    with pytest.raises(ValidationError, match="це IP-адреса, а не hostname"):
        DeviceDetailsInput(hostname="10.10.0.21")


@pytest.mark.parametrize("cidr, message", [
    ("10.30.0.5/27", "адреса хоста, а не мережі"),
    ("10.30.0.0", "Вкажіть префікс"),
    ("8.8.8.0/24", "не є приватною мережею"),
    ("300.1.1.0/24", "не є коректною IP-мережею"),
])
def test_subnet_usage_rejects_bad_cidr(cidr, message):
    with pytest.raises(ValidationError, match=message):
        SubnetUsageInput(cidr=cidr)


def test_subnet_usage_requires_cidr_or_site():
    with pytest.raises(ValidationError, match="Вкажіть cidr"):
        SubnetUsageInput()


def test_check_lifecycle_rejects_empty_and_too_many_hosts():
    with pytest.raises(ValidationError, match="не може бути порожнім"):
        CheckLifecycleInput(hostnames=[])
    with pytest.raises(ValidationError, match="не більше 20"):
        CheckLifecycleInput(hostnames=[f"sw{i:02d}" for i in range(21)])


def test_check_lifecycle_rejects_bad_date():
    with pytest.raises(ValidationError, match="Некоректна дата"):
        CheckLifecycleInput(hostnames=["odesa-fw01"], as_of="21.11.2026")


@pytest.mark.parametrize("override, message", [
    ({"window_start": "завтра"}, "Некоректний час"),
    ({"window_start": "2026-12-01 01:00"}, "уже минув"),
    ({"window_start": "2027-06-01 01:00"}, "не більше ніж на 90 днів"),
    ({"reason": "x"}, "5–300 символів"),
    ({"target_version": "17 12 4"}, "Некоректна версія прошивки"),
])
def test_schedule_upgrade_rejects_bad_input(override, message):
    with pytest.raises(ValidationError, match=message):
        ScheduleUpgradeInput.model_validate({**UPGRADE_ARGS, **override})


def test_search_knowledge_input_limits():
    assert SearchKnowledgeInput(query="вікно обслуговування").top_k == 3
    with pytest.raises(ValidationError, match="3–300 символів"):
        SearchKnowledgeInput(query="ab")
    with pytest.raises(ValidationError, match="top_k має бути від 1 до 5"):
        SearchKnowledgeInput(query="вікно обслуговування", top_k=10)


def test_plan_and_replan_decision_schemas():
    plan = Plan(goal="ціль", steps=[PlanStep(description="Знайти пристрої", tool="search_devices")])
    assert plan.steps[0].tool == "search_devices"
    with pytest.raises(ValidationError):
        PlanStep(description="Зробити щось", tool="delete_everything")
    with pytest.raises(ValidationError, match="занадто короткий"):
        PlanStep(description=" ", tool="none")
    with pytest.raises(ValidationError):
        ReplanDecision(reasoning="r", action="maybe")
    assert ReplanDecision(reasoning="r", action="finish", final_answer="ok").final_answer == "ok"
