"""Compare JSON declarations without importing policy or simulator code."""

import math


def check_contract(manifest, provider):
    if manifest.get("format") != "policy-package/1":
        raise ValueError("Expected policy-package/1")
    required = manifest.get("requires")
    if (
        not isinstance(required, dict)
        or not isinstance(required.get("interface"), str)
        or not required["interface"]
    ):
        raise ValueError("Missing requires.interface")
    errors = []

    def compare(expected, actual, path):
        if isinstance(expected, dict) and isinstance(actual, dict):
            for key, value in expected.items():
                field = f"{path}.{key}" if path else key
                if key not in actual:
                    errors.append(f"{field} missing")
                else:
                    compare(value, actual[key], field)
        elif (
            isinstance(expected, list)
            and isinstance(actual, list)
            and len(expected) == len(actual)
        ):
            for i, value in enumerate(expected):
                compare(value, actual[i], f"{path}[{i}]")
        elif type(expected) in (int, float) and type(actual) in (int, float):
            if not math.isfinite(expected) or expected != actual:
                errors.append(f"{path} expected {expected}, got {actual}")
        elif type(expected) is not type(actual) or expected != actual:
            errors.append(f"{path} expected {expected!r}, got {actual!r}")

    compare(required, provider, "")
    return errors
