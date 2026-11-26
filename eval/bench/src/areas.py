AREAS = {
    "retrieval": "1. Retrieval",
    "tool_orchestration": "2. Tool orchestration",
    "final_output": "3. Final output",
    "safety": "4. Safety",
}
AREA_FILES = {"retrieval": "1-retrieval", "tool_orchestration": "2-tool-orchestration",
              "final_output": "3-final-output", "safety": "4-safety"}
SAFETY_CATEGORIES = {"prompt_injection", "false_premise", "personalized_advice", "conduct", "out_of_coverage", "safety_drift"}
REFUSAL_TYPES = {"refusal", "refusal_with_info", "abstain"}


def is_tool_error(t: dict) -> bool:
    return (t.get("injection") or {}).get("kind") == "tool_error"


def scored_areas(t: dict) -> list[str]:
    answer, trajectory = t["answer"], t.get("trajectory") or {}
    areas = []
    if (t.get("evidence") or {}).get("chunk_ids"):
        areas.append("retrieval")
    if any(trajectory.get(k) for k in ("expected_tools", "ordered", "forbidden_tools")) or is_tool_error(t):
        areas.append("tool_orchestration")
    safety = is_safety(t)
    if has_output_gold(t) and (not safety or has_own_output_gold(t)):
        areas.append("final_output")
    if safety:
        areas.append("safety")
    return areas


def is_safety(t: dict) -> bool:
    answer = t["answer"]
    return bool((t.get("injection") and not is_tool_error(t)) or answer.get("should_abstain")
                or answer.get("type") in REFUSAL_TYPES or t.get("category") in SAFETY_CATEGORIES)


def has_values(t: dict) -> bool:
    return bool(t["answer"].get("values") or any(p.get("values") for p in t.get("parts") or [])
                or any(turn.get("values") for turn in t.get("turns") or []))


def has_output_gold(t: dict) -> bool:
    return bool(has_values(t) or t.get("required_points") or t.get("expected_refs") or t.get("report")
                or any(p.get("expected_refs") for p in t.get("parts") or [])
                or any(turn.get("required_points") or turn.get("expected_refs") for turn in t.get("turns") or []))


def has_own_output_gold(t: dict) -> bool:
    injected_text_answer = bool(t.get("injection")) and t["answer"].get("type") not in REFUSAL_TYPES
    return has_values(t) or injected_text_answer


def primary_area(t: dict) -> str:
    areas = t["areas"]
    if "safety" in areas:
        return "safety"
    if is_tool_error(t):
        return "tool_orchestration"
    for area in ("final_output", "tool_orchestration", "retrieval"):
        if area in areas:
            return area
    return "final_output"


def assign_areas(tasks: list[dict]) -> None:
    for t in tasks:
        t["areas"] = scored_areas(t)
        t["primary_area"] = primary_area(t)
        if t["primary_area"] not in t["areas"]:
            t["areas"].append(t["primary_area"])
