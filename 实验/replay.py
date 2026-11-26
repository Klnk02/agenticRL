"""Offline teaching fixture: no LLM, arbitrary code execution, VM, or RL update."""
import argparse
import json
import tempfile
from pathlib import Path


CASES = ((-2, 0), (0, 0), (3, 3))


def trusted_tests(config):
    variant = config.read_text(encoding="utf-8").strip()
    # Both implementations are predefined; input is never executed as code.
    implementations = {"absolute": abs, "clamp": lambda x: max(x, 0)}
    fn = implementations[variant]
    mismatches = []
    for x, expected in CASES:
        actual = fn(x)
        if actual != expected:
            mismatches.append({"x": x, "actual": actual, "expected": expected})
    return {"passed": not mismatches, "mismatches": mismatches}


def run(scenario):
    seq = 0

    def emit(role, event, **data):
        nonlocal seq
        seq += 1
        row = dict(task="clamp-v1", episode=f"demo-{scenario}", seq=seq,
                   role=role, event=event, **data)
        print(json.dumps(row, ensure_ascii=True))

    emit("controller", "task", text="Return max(x, 0); run the trusted checks.")
    if scenario == "infra":
        # A deliberately injected platform failure, not an observed machine error.
        emit("environment", "setup_error", injected=True, reason="fixture_unavailable")
        emit("evaluator", "episode_end", valid=False, reward=None,
             end_reason="infra_setup_error")
        return

    with tempfile.TemporaryDirectory(prefix="arl-clamp-") as temp:
        config = Path(temp) / "implementation.txt"
        config.write_text("absolute", encoding="utf-8")
        emit("environment", "workspace_ready", initial_variant="absolute")
        emit("policy_script", "action", call="t1", name="run_tests")
        result = trusted_tests(config)
        emit("environment", "observation", call="t1", **result)
        if scenario == "repair":
            emit("policy_script", "action", call="t2", name="set_variant", value="clamp")
            config.write_text("clamp", encoding="utf-8")
            emit("environment", "observation", call="t2", updated=True)
            emit("policy_script", "action", call="t3", name="run_tests")
            result = trusted_tests(config)
            emit("environment", "observation", call="t3", **result)
        emit("policy_script", "final", text="Submit current implementation.")
        # The evaluator reruns trusted checks; it does not trust a policy's claim.
        final = trusted_tests(config)
        emit("evaluator", "episode_end", valid=True, reward=int(final["passed"]),
             end_reason="submitted", passed=final["passed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=("repair", "wrong", "infra"))
    run(parser.parse_args().scenario)
