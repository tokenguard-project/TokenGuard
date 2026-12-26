"""C4g: proven read-only shell commands register an empty write scope."""

from __future__ import annotations

import json

from src.engine.agent_adapters.offline import offline_graph_context
from src.engine.balance.followup import generic_tool_identity
from src.engine.balance.lightweight_loop import LightweightBalanceLoop
from src.engine.detection.redundancy import online_governor
from src.engine.detection.redundancy.online_engine import OnlineDetectionSession
from src.engine.detection.redundancy.online_governor import OnlineGovernor
from src.engine.detection.redundancy.online_policy import (
    STAGE2_DEFAULT_ACTIONS,
    AblationArm,
    OnlinePolicyConfig,
)
from src.engine.detection.redundancy.request_detection import RQ1Detector
from src.engine.modeling.observation.records import (
    PendingCall,
    ReplayEvent,
    TraceBundle,
)

TID = "t"
HOST_CAPABILITIES = frozenset(
    {"pre_tool_deny", "prompt_context", "in_flight_cancel"}
)
DEFAULT_SCOPE = ("host", "run", TID, "actor-1", 0)


def _readonly(tool_name: str, tool_input: object) -> bool:
    fn = getattr(online_governor, "is_proven_readonly_shell", None)
    assert callable(fn), "is_proven_readonly_shell is missing"
    value = fn(tool_name, tool_input)
    assert isinstance(value, bool)
    return value


def test_proven_readonly_shell_accepts_whitelisted_read_commands():
    positives = [
        ("bash", {"command": "cat /repo/a.py"}),
        ("Bash", {"command": "ls -la /repo"}),
        ("bash", {"command": "rg -n 'def main' src"}),
        ("bash", {"command": "rg 'foo|bar' src"}),
        ("powershell", {"command": "Get-Content -Path /repo/a.py"}),
        ("PowerShell", {"command": "Get-ChildItem -Recurse -Filter *.py"}),
        ("pwsh", {"command": "Select-String -Path /repo/a.py -Pattern main"}),
        ("bash", {"command": "cat /repo/a.py | head -n 20"}),
        ("bash", {"command": "cat /repo/a.py | grep main | wc -l"}),
        ("powershell", {"command": "Get-Content /repo/a.py | Select-Object -First 10"}),
        ("pwsh", {"command": "Get-Content /repo/a.py | Select-String -Pattern main"}),
    ]
    for tool_name, tool_input in positives:
        assert _readonly(tool_name, tool_input) is True, (tool_name, tool_input)


def test_proven_readonly_shell_rejects_writes_execution_and_unknown():
    negatives = [
        ("bash", {"command": "rg --pre sh pattern ."}),
        ("bash", {"command": "rg --pre=sh pattern ."}),
        ("bash", {"command": "rg --pre-glob '*.py' pattern ."}),
        ("bash", {"command": "cat /repo/a.py > /repo/b.py"}),
        ("bash", {"command": "cat /repo/a.py >> /repo/b.py"}),
        ("bash", {"command": "cat < /repo/a.py"}),
        ("bash", {"command": "cat /repo/a.py | tee /repo/b.py"}),
        ("bash", {"command": "cat /repo/a.py && rm /repo/b.py"}),
        ("bash", {"command": "cat /repo/a.py; rm /repo/b.py"}),
        ("bash", {"command": "cat $(rm /repo/b.py)"}),
        ("bash", {"command": "cat /repo/a.py | xargs rm"}),
        ("bash", {"command": "python -c 'print(1)'"}),
        ("powershell", {"command": "Set-Content /repo/a.py 'x'"}),
        ("powershell", {"command": "Get-Content /repo/a.py | Set-Content /repo/b.py"}),
        ("powershell", {"command": "Get-Content /repo/a.py; Remove-Item /repo/b.py"}),
        ("powershell", {"command": "Get-Content (Remove-Item /repo/b.py)"}),
        ("powershell", {"command": "Invoke-Expression 'Get-Content a.py'"}),
        (
            "powershell",
            {
                "command": (
                    "Get-Content /repo/a.py | "
                    "Select-Object @{n='x';e={Set-Content b 'x'}}"
                )
            },
        ),
        ("bash", {"command": "cat /repo/a.py | Remove-Item /repo/b.py"}),
        ("powershell", {}),
        ("python", {"command": "cat /repo/a.py"}),
        ("bash", {"command": ""}),
    ]
    for tool_name, tool_input in negatives:
        assert _readonly(tool_name, tool_input) is False, (tool_name, tool_input)


def _shell_registration(tool_name: str, arguments: dict):
    call = PendingCall(
        trace_id=TID,
        call_id="c1",
        original_call_id=None,
        message_index=0,
        call_index=0,
        tool_name_raw=tool_name,
        arguments_raw=json.dumps(arguments),
        arguments=arguments,
        argument_status="valid",
    )
    events = (
        ReplayEvent(
            event_id="p0",
            trace_id=TID,
            order_key=(0,),
            kind="message",
            role="user",
            origin="human",
            content="Inspect the files.",
        ),
        ReplayEvent(
            event_id="c1-call",
            trace_id=TID,
            order_key=(1,),
            kind="tool_call",
            call_id="c1",
            tool_name_raw=tool_name,
            arguments=arguments,
            argument_status="valid",
        ),
    )
    trace = TraceBundle(
        trace_id=TID,
        source="github",
        channel="test",
        dialect="entire-claude",
        cwd="/repo",
        path_platform="posix",
        calls=(call,),
        events=events,
    )
    policy = OnlinePolicyConfig(
        ablation_arm=AblationArm.FULL,
        subtype_actions=dict(STAGE2_DEFAULT_ACTIONS),
    )
    session = OnlineDetectionSession(
        offline_graph_context(trace),
        session_id=TID,
        policy=policy,
        detector=RQ1Detector(mode="structure-only"),
    )
    governor = OnlineGovernor(
        session,
        policy=policy,
        host_capabilities=HOST_CAPABILITIES,
        balance=LightweightBalanceLoop(),
        scope=DEFAULT_SCOPE,
    )
    governor.handle_lifecycle_event(events[0])
    governor.handle_pre_tool_call(
        turn_id="turn-1",
        attempt_id="attempt-c1",
        call=call,
        event=events[1],
        tool_name=tool_name,
        tool_input=dict(arguments),
        cwd="/repo",
        is_final_deliverable=False,
        path_platform="posix",
    )
    return governor._pre_registrations["attempt-c1"]


def test_pre_write_targets_proves_empty_scope_only_for_readonly_shell():
    bash_identity = generic_tool_identity(
        "Bash", {"command": "cat /repo/a.py"}, cwd="/repo", path_platform="posix"
    )
    assert bash_identity is not None
    assert OnlineGovernor._pre_write_targets(
        bash_identity, "Bash", {"command": "cat /repo/a.py"}
    ) == frozenset()
    assert OnlineGovernor._pre_write_targets(
        None, "PowerShell", {"command": "Get-Content /repo/a.py"}
    ) == frozenset()
    assert OnlineGovernor._pre_write_targets(
        bash_identity, "Bash", {"command": "cat /repo/a.py > /repo/b.py"}
    ) is None

    readonly_bash = _shell_registration("Bash", {"command": "cat /repo/a.py"})
    assert readonly_bash.targets == frozenset()
    readonly_ps = _shell_registration(
        "PowerShell", {"command": "Get-Content /repo/a.py"}
    )
    assert readonly_ps.targets == frozenset()
    unknown_shell = _shell_registration("Bash", {"command": "rm /repo/a.py"})
    assert unknown_shell.targets is None
