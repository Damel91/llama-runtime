"""Shared local handling of structured (JSON) chat output.

Runtimes differ in whether they enforce a declared schema, so every backend that
offers structured output needs the same two things: the request-side
``response_format`` shape for a declared schema, and a local check of the
completed answer before the adapter reports a success terminal.

The declared identifiers keep the names the project published first, so existing
callers keep matching the same failures when a backend changes.
"""

from __future__ import annotations

from copy import deepcopy
import json
from typing import Any, Callable, Dict, Mapping, Optional

from runtime_llama.errors import LLMBackendError

#: The fixed response-schema name this project sends for a declared schema.
SCHEMA_RESPONSE_NAME = "runtime_llama_response"


def json_schema_response_format(
    schema: Optional[Dict[str, Any]], *, include_strict: bool = True
) -> Dict[str, Any]:
    """The ``response_format`` body for a structured request.

    Without a schema the request only asks for JSON. With one, the schema is sent
    in the ``json_schema`` spelling, which is the only spelling observed to be
    enforced by a grammar. ``include_strict`` keeps the ``strict`` field for a
    runtime whose request shape declares it; a runtime that never reads it is
    sent the shape that was actually observed.
    """
    if schema is None:
        return {"type": "json_object"}
    declared: Dict[str, Any] = {
        "name": SCHEMA_RESPONSE_NAME,
        "schema": deepcopy(schema),
    }
    if include_strict:
        declared["strict"] = True
    return {"type": "json_schema", "json_schema": declared}


def structured_response_validator(
    body: Mapping[str, Any],
) -> Optional[Callable[[str], None]]:
    """Optional provider validation before a completed success terminal.

    Returns ``None`` for an unstructured request. A returned callable raises a
    typed failure when the completed text is not the declared object.
    """
    response = body.get("response_format")
    if response is None:
        return None
    if not isinstance(response, Mapping):
        raise ValueError("strata_response_format_must_be_an_object")
    kind = response.get("type")
    if kind == "text":
        return None
    if kind not in {"json_object", "json_schema"}:
        raise ValueError("strata_unsupported_response_format")
    validator = None
    if kind == "json_schema":
        spec = response.get("json_schema")
        if (
            not isinstance(spec, Mapping)
            or not isinstance(spec.get("schema"), dict)
            or not isinstance(spec.get("name"), str)
            or not spec["name"]
            or ("strict" in spec and type(spec["strict"]) is not bool)
        ):
            raise ValueError("strata_invalid_json_schema_format")
        from jsonschema import validators
        from jsonschema.exceptions import SchemaError
        from referencing import Registry

        schema = deepcopy(spec["schema"])
        # Servers accept local references only. Validate the same boundary
        # before sending; never fetch a URL supplied by a schema.
        pending = [schema]
        visited: set[int] = set()
        while pending:
            node = pending.pop()
            if not isinstance(node, (dict, list)) or id(node) in visited:
                continue
            visited.add(id(node))
            if isinstance(node, dict):
                for key, value in node.items():
                    if (
                        key in {"$ref", "$dynamicRef"}
                        and isinstance(value, str)
                        and not value.startswith("#")
                    ):
                        raise ValueError("strata_schema_requires_local_references")
                    if isinstance(value, (dict, list)):
                        pending.append(value)
            elif isinstance(node, list):
                pending.extend(node)
        try:
            dialect = schema.get("$schema")
            if dialect is not None and not isinstance(dialect, str):
                raise ValueError("strata_invalid_json_schema")
            selected = validators.validator_for(schema, default=None)
            if selected is None:
                # An absent dialect uses the current JSON Schema draft;
                # an explicit unknown dialect is not silently guessed.
                if dialect is not None:
                    raise ValueError("strata_unknown_json_schema_dialect")
                selected = validators.validator_for(schema)
            selected.check_schema(schema)
        except (SchemaError, RecursionError):
            raise ValueError("strata_invalid_json_schema") from None
        validator = selected(schema, registry=Registry())

    def validate(text: str) -> None:
        def invalid_constant(value: str) -> None:
            raise ValueError("non_json_number")

        try:
            value = json.loads(text, parse_constant=invalid_constant)
        except (ValueError, RecursionError):
            raise LLMBackendError("strata_invalid_json_output") from None
        if not isinstance(value, dict):
            raise LLMBackendError("strata_json_output_requires_object")
        if validator is not None:
            # Do not expose model text, schema content or reference URLs
            # in a diagnostic. Registry has no remote resource retriever.
            from referencing.exceptions import Unresolvable

            try:
                invalid = next(validator.iter_errors(value), None)
            except (Unresolvable, RecursionError):
                raise LLMBackendError("strata_json_schema_unresolvable") from None
            if invalid is not None:
                raise LLMBackendError("strata_json_schema_mismatch") from None

    return validate
