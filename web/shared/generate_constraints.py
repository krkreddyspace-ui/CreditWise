"""Generate web/shared/openapi-constraints.ts directly from FastAPI OpenAPI schema and config."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_PATH = Path(__file__).resolve().parent / "openapi-constraints.ts"


def _extract_property_meta(prop: dict[str, Any], is_required: bool) -> dict[str, Any]:
    """Normalize flat or anyOf nullable JSON Schema property into TypeScript metadata."""
    nullable = False
    value_type = prop.get("type", "number")
    minimum = prop.get("minimum")
    maximum = prop.get("maximum")

    if "anyOf" in prop:
        for branch in prop["anyOf"]:
            if branch.get("type") == "null":
                nullable = True
            else:
                value_type = branch.get("type", value_type)
                if "minimum" in branch:
                    minimum = branch["minimum"]
                if "maximum" in branch:
                    maximum = branch["maximum"]

    return {
        "type": "integer" if value_type == "integer" else "number",
        "required": is_required,
        "nullable": nullable,
        "default": prop.get("default") if "default" in prop else None,
        "min": minimum,
        "max": maximum,
    }


def main() -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    from src.api import app
    from src.config import APP_DISCLAIMER, MAX_BATCH_SIZE, PSI_ALERT_THRESHOLD, PSI_WARN_THRESHOLD

    schema = app.openapi()["components"]["schemas"]["ApplicantProfile"]
    required_set = set(schema.get("required", []))
    props: dict[str, Any] = schema.get("properties", {})

    fields: dict[str, Any] = {}
    ordered_keys: list[str] = []
    for key, prop in props.items():
        ordered_keys.append(key)
        fields[key] = _extract_property_meta(prop, key in required_set)

    payload = (
        "// Auto-generated from FastAPI OpenAPI ApplicantProfile schema and src/config.py.\n"
        "// Re-run: python web/shared/generate_constraints.py\n\n"
        "export interface OpenApiFieldConstraint {\n"
        '  readonly type: "integer" | "number";\n'
        "  readonly required: boolean;\n"
        "  readonly nullable: boolean;\n"
        "  readonly default: number | null;\n"
        "  readonly min: number | null;\n"
        "  readonly max: number | null;\n"
        "}\n\n"
        f"export const APPLICANT_FIELD_ORDER = {json.dumps(ordered_keys, indent=2)} as const;\n\n"
        f"export const APPLICANT_CONSTRAINTS = {json.dumps(fields, indent=2)} as const;\n\n"
        f"export const MAX_BATCH_SIZE = {int(MAX_BATCH_SIZE)} as const;\n"
        f"export const PSI_WARN_THRESHOLD = {float(PSI_WARN_THRESHOLD)} as const;\n"
        f"export const PSI_ALERT_THRESHOLD = {float(PSI_ALERT_THRESHOLD)} as const;\n"
        f"export const API_APP_DISCLAIMER = {json.dumps(APP_DISCLAIMER)} as const;\n"
    )
    OUT_PATH.write_text(payload, encoding="utf-8")
    print(f"Wrote {OUT_PATH.relative_to(Path(__file__).resolve().parent.parent.parent)}")


if __name__ == "__main__":
    main()
