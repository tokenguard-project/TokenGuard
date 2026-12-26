"""Offline behavioral regression tests for Stage 2.5 C8 CoACT protocol integration."""

from __future__ import annotations

import importlib.util
import json
import re as _re
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
RUNNER_PATH = ROOT / "tools" / "rq4-runner" / "external_baselines_runner.py"
SERVER_PATH = ROOT / "tools" / "rq4-probe" / "coact_4b_local_server.py"

ORIGINAL = "\n".join(
    [
        "alpha.py:10: import os",
        "beta.py:20: def helper():",
        "gamma.py:30: return 42",
        "delta.py:40: assert result == 7",
    ]
)


@pytest.fixture(scope="module")
def runner():
    spec = importlib.util.spec_from_file_location("rq4_runner_coact_protocol", RUNNER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def server_mod():
    spec = importlib.util.spec_from_file_location("rq4_coact_local_server_protocol", SERVER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class _FakeLocalEnvironment:
    def __init__(self, **kwargs):
        self.config = types.SimpleNamespace(
            cwd=kwargs.get("cwd", ""), timeout=kwargs.get("timeout", 30), env={}
        )

    def _check_finished(self, output):
        return None


class _FakeDefaultAgent:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class _FakeLitellmModel:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.config = types.SimpleNamespace(
            model_name=kwargs.get("model_name", "openai/test"),
            model_kwargs=kwargs.get("model_kwargs", {}),
            format_error_template="format error: {{ error }}",
        )


class _RecordingFilter:
    def __init__(self, reason=None):
        self.reason = reason
        self.calls = []

    def get_filter_reason(self, *, tool_calls, tool_output_str, step_index=None):
        self.calls.append(
            {
                "tool_calls": tuple(tool_calls),
                "tool_output_str": tool_output_str,
                "step_index": step_index,
            }
        )
        return self.reason


def _add_stub_module(monkeypatch, name):
    mod = types.ModuleType(name)
    monkeypatch.setitem(sys.modules, name, mod)
    if "." in name:
        parent, _, child = name.rpartition(".")
        parent_mod = sys.modules.get(parent)
        if parent_mod is not None:
            setattr(parent_mod, child, mod)
    return mod


def _install_jinja2_shim(monkeypatch):
    class StrictUndefined:
        def __init__(self, *a, **k):
            pass

    class Template:
        def __init__(self, source, undefined=None):
            self.source = source

        def render(self, **kwargs):
            def repl(match):
                key = match.group(1)
                default = match.group(2)
                value = kwargs.get(key)
                if value is None or value == "":
                    return default.strip('"') if default else ""
                return str(value)

            return _re.sub(
                r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)(?:\s+or\s+(\"[^\"]*\"))?\s*\}\}",
                repl,
                self.source,
            )

    jinja = _add_stub_module(monkeypatch, "jinja2")
    jinja.StrictUndefined = StrictUndefined
    jinja.Template = Template


def _install_pydantic_shim(monkeypatch):
    import typing

    class ValidationError(Exception):
        pass

    class _FieldInfo:
        def __init__(self, min_length=None, discriminator=None, default=...):
            self.min_length = min_length
            self.discriminator = discriminator
            self.default = default

    def ConfigDict(**kwargs):
        return dict(kwargs)

    def Field(*, min_length=None, discriminator=None):
        return _FieldInfo(min_length=min_length, discriminator=discriminator)

    def field_validator(field_name):
        def decorator(target):
            if isinstance(target, classmethod):
                fn = target.__func__
                fn._validator_field = field_name
                return classmethod(fn)
            target._validator_field = field_name
            return classmethod(target)

        return decorator

    class BaseModel:
        model_config = {}

        def __init__(self, **data):
            annotations = {}
            defaults = {}
            for klass in reversed(type(self).__mro__):
                annotations.update(getattr(klass, "__annotations__", {}) or {})
                for key, val in vars(klass).items():
                    if key.startswith("_"):
                        continue
                    if isinstance(val, _FieldInfo):
                        defaults[key] = val.default
                    elif key in annotations and key != "model_config":
                        defaults[key] = val
            for key in data:
                if key not in annotations:
                    raise ValidationError(f"extra field: {key}")
            for key, ann in annotations.items():
                if key in data:
                    value = data[key]
                elif key in defaults and defaults[key] is not ...:
                    value = defaults[key]
                else:
                    raise ValidationError(f"missing field: {key}")
                field_info = getattr(type(self), key, None)
                if not isinstance(field_info, _FieldInfo):
                    field_info = None
                origin = typing.get_origin(ann)
                if origin is typing.Literal:
                    if value not in typing.get_args(ann):
                        raise ValidationError("bad literal")
                elif ann is str:
                    if not isinstance(value, str):
                        raise ValidationError("expected str")
                elif ann is None or ann is type(None):
                    if value is not None:
                        raise ValidationError("expected null")
                elif origin is list:
                    if not isinstance(value, list):
                        raise ValidationError("expected list")
                    if field_info and field_info.min_length is not None and len(value) < field_info.min_length:
                        raise ValidationError("list too short")
                    item_ann = typing.get_args(ann)[0]
                    for item in value:
                        if item_ann is str and not isinstance(item, str):
                            raise ValidationError("expected str item")
                for klass in type(self).__mro__:
                    for name, member in vars(klass).items():
                        fn = getattr(member, "__func__", None)
                        if fn is not None and getattr(fn, "_validator_field", None) == key:
                            try:
                                value = getattr(type(self), name)(value)
                            except ValueError as exc:
                                raise ValidationError(str(exc)) from exc
                setattr(self, key, value)

    class RootModel:
        def __class_getitem__(cls, item):
            return cls

    class TypeAdapter:
        def __init__(self, type_):
            self.type_ = type_
            inner = type_
            if typing.get_origin(inner) is typing.Annotated:
                inner = typing.get_args(inner)[0]
            self.classes = tuple(
                arg for arg in typing.get_args(inner) if isinstance(arg, type)
            )

        def validate_python(self, obj):
            if isinstance(obj, self.classes):
                return obj
            if not isinstance(obj, dict):
                raise ValidationError("expected object")
            declared = obj.get("type")
            for cls in self.classes:
                ann = getattr(cls, "__annotations__", {}).get("type")
                if typing.get_origin(ann) is typing.Literal and declared == typing.get_args(ann)[0]:
                    return cls(**obj)
            raise ValidationError("unknown response type")

    pyd = _add_stub_module(monkeypatch, "pydantic")
    pyd.BaseModel = BaseModel
    pyd.ConfigDict = ConfigDict
    pyd.Field = Field
    pyd.RootModel = RootModel
    pyd.TypeAdapter = TypeAdapter
    pyd.ValidationError = ValidationError
    pyd.field_validator = field_validator


def _install_upstream_dependency_stubs(monkeypatch):
    if importlib.util.find_spec("jinja2") is None:
        _install_jinja2_shim(monkeypatch)
    if importlib.util.find_spec("pydantic") is None:
        _install_pydantic_shim(monkeypatch)
    if importlib.util.find_spec("litellm") is None:
        litellm = _add_stub_module(monkeypatch, "litellm")
        litellm.completion = lambda *a, **k: None
        litellm.exceptions = types.SimpleNamespace(
            AuthenticationError=type("AuthenticationError", (Exception,), {})
        )
    if importlib.util.find_spec("tree_sitter") is None:
        ts = _add_stub_module(monkeypatch, "tree_sitter")
        ts.Language = lambda *a, **k: object()

        class _DummyParser:
            def __init__(self, *a, **k):
                pass

            def set_language(self, *a, **k):
                return None

            def parse(self, *a, **k):
                return None

        ts.Parser = _DummyParser
    if importlib.util.find_spec("tree_sitter_bash") is None:
        tsb = _add_stub_module(monkeypatch, "tree_sitter_bash")
        tsb.language = lambda: object()
    if importlib.util.find_spec("json_repair") is None:
        jr = _add_stub_module(monkeypatch, "json_repair")
        jr.repair_json = lambda raw, schema=None, return_objects=True: json.loads(raw)
    if importlib.util.find_spec("rapidfuzz") is None:
        _add_stub_module(monkeypatch, "rapidfuzz")
        dist = _add_stub_module(monkeypatch, "rapidfuzz.distance")

        class _Levenshtein:
            @staticmethod
            def distance(a, b):
                return abs(len(str(a)) - len(str(b)))

        dist.Levenshtein = _Levenshtein


def _install_miniswe_stubs(monkeypatch):
    _add_stub_module(monkeypatch, "minisweagent")
    _add_stub_module(monkeypatch, "minisweagent.agents")
    default_mod = _add_stub_module(monkeypatch, "minisweagent.agents.default")
    default_mod.DefaultAgent = _FakeDefaultAgent
    _add_stub_module(monkeypatch, "minisweagent.environments")
    local_mod = _add_stub_module(monkeypatch, "minisweagent.environments.local")
    local_mod.LocalEnvironment = _FakeLocalEnvironment
    local_mod._run = lambda *a, **k: None
    _add_stub_module(monkeypatch, "minisweagent.models")
    litellm_model = _add_stub_module(monkeypatch, "minisweagent.models.litellm_model")
    litellm_model.LitellmModel = _FakeLitellmModel
    exceptions = _add_stub_module(monkeypatch, "minisweagent.exceptions")
    exceptions.FormatError = type("FormatError", (Exception,), {})
    _install_upstream_dependency_stubs(monkeypatch)


@pytest.fixture
def worker_ns(runner, monkeypatch):
    _install_miniswe_stubs(monkeypatch)
    compiled = compile(runner._MINISWE_COACT_WORKER_CODE, "worker_miniswe_coact.py", "exec")
    ns = {"__name__": "worker_miniswe_coact_test", "__file__": "worker_miniswe_coact.py"}
    exec(compiled, ns)
    return ns


def _run_compress(
    worker_ns,
    reply,
    *,
    question="what does alpha.py contain?",
    original=ORIGINAL,
    max_output_chars=24000,
    filter_obj=None,
):
    upstream = worker_ns["_load_coact_upstream"](worker_ns["_DEFAULT_COACT_SRC_ROOT"])
    calls = []

    def call_model(prompt):
        calls.append(prompt)
        if isinstance(reply, Exception):
            raise reply
        return reply

    resolved_filter = filter_obj if filter_obj is not None else _RecordingFilter()
    stats = worker_ns["_coact_compress_output"](
        original_output=original,
        command="cat alpha.py",
        context_focus_question=question,
        goal="Inspect the helper behavior",
        upstream=upstream,
        compression_filter=resolved_filter,
        call_model=call_model,
        step_index=3,
        max_output_chars=max_output_chars,
    )
    return stats, calls, resolved_filter, upstream


def test_worker_and_server_sources_compile(runner, server_mod):
    compile(runner._MINISWE_COACT_WORKER_CODE, "worker_miniswe_coact.py", "exec")
    compile(SERVER_PATH.read_text(encoding="utf-8"), "coact_4b_local_server.py", "exec")
    assert server_mod.DEFAULT_COACT_SRC_ROOT.is_dir()


def test_isolated_upstream_imports_and_src_package_isolation(worker_ns, server_mod, monkeypatch):
    project_src = types.ModuleType("src")
    project_src.marker = "project"
    monkeypatch.setitem(sys.modules, "src", project_src)

    upstream = worker_ns["_load_coact_upstream"](worker_ns["_DEFAULT_COACT_SRC_ROOT"])
    assert sys.modules["src"] is project_src
    tool = upstream["CONTEXT_FOCUS_BASH_TOOL"]
    assert tool["function"]["name"] == "bash"
    props = tool["function"]["parameters"]["properties"]
    assert set(props) == {"command", "context_focus_question"}
    assert "context_focus_question" in upstream["CONTEXT_FOCUS_GUIDANCE"]
    assert "context compression assistant" in upstream["COMPRESSION_PROMPT"]

    proto = server_mod._load_coact_protocol(server_mod.DEFAULT_COACT_SRC_ROOT)
    assert sys.modules["src"] is project_src
    assert "context compression assistant" in proto["COMPRESSION_PROMPT"]


def test_no_context_focus_question_skips_4b(worker_ns):
    for question in (None, "", "   "):
        stats, calls, _, _ = _run_compress(
            worker_ns, '{"type":"plain","content":"alpha.py"}', question=question
        )
        assert calls == []
        assert stats["called_4b"] is False
        assert stats["effective_output"] == ORIGINAL
        assert stats["parse_status"] == "skipped_no_context_focus_question"
        assert stats["fallback_used"] is False


def test_valid_plain_and_code_json_are_resolved(worker_ns):
    plain_content = "alpha.py:10 imports os; gamma.py returns 42"
    stats, calls, _, _ = _run_compress(
        worker_ns, json.dumps({"type": "plain", "content": plain_content})
    )
    assert len(calls) == 1
    prompt = calls[0]
    assert "## Context Focus Question" in prompt
    assert "1> alpha.py:10: import os" in prompt
    assert stats["called_4b"] is True
    assert stats["parse_status"] == "valid_plain"
    assert stats["fallback_used"] is False
    assert stats["effective_output"] == plain_content
    assert stats["kept_ratio"] < 1.0
    assert stats["evidence_audit"]["grounded"] is True
    assert stats["evidence_audit"]["flagged_suspicious"] is False
    assert stats["evidence_audit"]["scoring_impact"] == "none"

    code_reply = json.dumps(
        {"type": "code", "content": ["2-3:beta.py helper and gamma.py return"]}
    )
    stats, _, _, _ = _run_compress(worker_ns, code_reply)
    assert stats["parse_status"] == "valid_code"
    assert stats["fallback_used"] is False
    assert stats["evidence_audit"]["grounded"] is True
    assert stats["evidence_audit"]["flagged_suspicious"] is False
    assert "alpha.py:10: import os" in stats["effective_output"]
    assert "(compressed 2 lines: beta.py helper and gamma.py return)" in stats["effective_output"]
    assert "delta.py:40: assert result == 7" in stats["effective_output"]
    assert stats["effective_output"].startswith("alpha.py:10: import os")
    assert "2> " not in stats["effective_output"]


def test_invalid_json_and_out_of_range_line_numbers_fall_back(worker_ns):
    invalid_replies = [
        "<html>500 internal error</html>",
        "not valid json at all {{{",
        json.dumps({"type": "code", "content": ["1-99:alpha.py import"]}),
        json.dumps({"type": "plain"}),
    ]
    for reply in invalid_replies:
        stats, calls, _, _ = _run_compress(worker_ns, reply)
        assert len(calls) == 1
        assert stats["called_4b"] is True
        assert stats["fallback_used"] is True
        assert stats["parse_status"] == "invalid_response_fallback"
        assert stats["effective_output"] == ORIGINAL
        assert stats["kept_ratio"] == 1.0


def test_overlong_output_skips_4b_and_preserves_original(worker_ns):
    long_output = "\n".join(f"line {i}: payload {i}" for i in range(1, 2200))
    assert len(long_output) > 24000
    stats, calls, _, _ = _run_compress(
        worker_ns, '{"type":"plain","content":"alpha.py"}', original=long_output
    )
    assert calls == []
    assert stats["called_4b"] is False
    assert stats["effective_output"] == long_output
    assert stats["parse_status"] == "skipped_overlong"
    assert "overlong_output" in stats["skip_reason"]


def test_filter_skip_and_ungrounded_outputs_are_audit_only(worker_ns):
    recording = _RecordingFilter()
    stats, calls, _, _ = _run_compress(
        worker_ns, '{"type":"plain","content":"alpha.py"}', filter_obj=recording
    )
    assert len(calls) == 1
    assert recording.calls[0]["tool_output_str"].startswith("1> alpha.py:10: import os")
    assert recording.calls[0]["tool_calls"] == ("cat alpha.py",)

    short_filter = _RecordingFilter(reason=types.SimpleNamespace(value="short_output"))
    stats, calls, _, _ = _run_compress(
        worker_ns, '{"type":"plain","content":"alpha.py"}', filter_obj=short_filter
    )
    assert calls == []
    assert stats["effective_output"] == ORIGINAL
    assert stats["parse_status"] == "skipped_filter"
    assert "short_output" in stats["skip_reason"]

    fabricated_content = "fake_module.py:999 secret_backdoor() raised RuntimeError"
    fabricated_plain = json.dumps({"type": "plain", "content": fabricated_content})
    stats, _, _, _ = _run_compress(worker_ns, fabricated_plain)
    assert stats["called_4b"] is True
    assert stats["fallback_used"] is False
    # Upstream interpret_compression_response() is authoritative: valid plain
    # output is preserved verbatim even when the heuristic audit flag fires.
    assert stats["parse_status"] == "valid_plain"
    assert stats["effective_output"] == fabricated_content
    assert stats["evidence_audit"]["grounded"] is False
    assert stats["evidence_audit"]["flagged_suspicious"] is True
    assert stats["evidence_audit"]["scoring_impact"] == "none"
    assert stats["evidence_grounded"] is False

    fabricated_code = json.dumps(
        {"type": "code", "content": ["2-3:fake_module.py secret_backdoor"]}
    )
    stats, _, _, _ = _run_compress(worker_ns, fabricated_code)
    assert stats["called_4b"] is True
    assert stats["fallback_used"] is False
    assert stats["parse_status"] == "valid_code"
    assert "alpha.py:10: import os" in stats["effective_output"]
    assert "(compressed 2 lines: fake_module.py secret_backdoor)" in stats["effective_output"]
    assert "delta.py:40: assert result == 7" in stats["effective_output"]
    assert stats["evidence_audit"]["grounded"] is False
    assert stats["evidence_audit"]["flagged_suspicious"] is True
    assert stats["evidence_audit"]["scoring_impact"] == "none"


def test_skip_compression_max_tokens_matches_upstream_eval_config_512(worker_ns):
    assert worker_ns["_COACT_SKIP_COMPRESSION_MAX_TOKENS"] == 512
    env = worker_ns["CapturingLocalEnvironment"](
        cwd=".", timeout=10, steps_log=[],
        coact_proxy_url="", coact_model="coact", goal="g",
    )
    assert env.skip_compression_max_tokens == 512


def test_upstream_and_tiktoken_unavailability_raise_infra_failure(worker_ns, tmp_path):
    with pytest.raises(RuntimeError, match="coact_infra_failure"):
        worker_ns["_coact_compress_output"](
            original_output=ORIGINAL,
            command="cat alpha.py",
            context_focus_question="what is alpha?",
            goal="g",
            upstream=None,
            compression_filter=None,
            call_model=lambda prompt: '{"type":"plain","content":"alpha.py"}',
            step_index=1,
        )

    with pytest.raises(RuntimeError, match="coact_infra_failure"):
        worker_ns["_require_coact_upstream"](tmp_path / "missing_coact_root")

    class _BrokenFilter:
        @classmethod
        def build(cls, skip_max_tokens):
            raise ImportError("tiktoken is required for token-based compression filtering")

    with pytest.raises(RuntimeError) as excinfo:
        worker_ns["_build_compression_filter"]({"CompressionFilter": _BrokenFilter}, 512)
    assert "coact_infra_failure" in str(excinfo.value)
    assert "tiktoken" in str(excinfo.value)

    env = worker_ns["CapturingLocalEnvironment"](
        cwd=".", timeout=10, steps_log=[],
        coact_proxy_url="http://127.0.0.1:9/v1", coact_model="coact",
        goal="g", coact_root=str(tmp_path / "missing_coact_root"),
    )
    with pytest.raises(RuntimeError, match="coact_infra_failure"):
        env._maybe_compress_via_coact_4b("cat alpha.py", ORIGINAL, "what is alpha?")


def test_dev_generation_settings_kept_and_divergence_recorded(worker_ns):
    record = worker_ns["_coact_generation_config_record"]()
    assert worker_ns["_COACT_DEV_TEMPERATURE"] == 0.0
    assert worker_ns["_COACT_DEV_MAX_TOKENS"] == 1024
    assert record["temperature"] == 0.0
    assert record["max_tokens"] == 1024
    assert record["upstream_eval"]["temperature"] == 0.6
    assert record["upstream_eval"]["max_tokens"] == 81920
    assert record["upstream_eval_config_source"] == "config/config.yaml:evaluation.coact"
    assert "manual_audit_required" in record
    assert record["manual_audit_required"] is True


def test_execute_baseline_protocol_and_native_path_unchanged(worker_ns, monkeypatch, tmp_path):
    raw_stdout = "alpha.py:10: import os\nresult=42\n"
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: types.SimpleNamespace(stdout=raw_stdout, returncode=0),
    )
    upstream = worker_ns["_load_coact_upstream"](worker_ns["_DEFAULT_COACT_SRC_ROOT"])

    native_log = []
    native_env = worker_ns["CapturingLocalEnvironment"](
        cwd=str(tmp_path), timeout=10, steps_log=native_log,
        coact_proxy_url="", coact_model="coact", goal="g",
    )
    native_out = native_env.execute({"command": "cat alpha.py"})
    assert native_out["output"] == raw_stdout
    assert native_env.coact_compression_calls == 0
    assert native_env.coact_compression_stats == []
    assert "compressed_output" not in native_log[-1]
    assert "coact_compression" not in native_log[-1]

    baseline_log = []
    env = worker_ns["CapturingLocalEnvironment"](
        cwd=str(tmp_path), timeout=10, steps_log=baseline_log,
        coact_proxy_url="http://127.0.0.1:9/v1", coact_model="coact",
        goal="What is result?", coact_upstream=upstream,
    )
    env._coact_filter = _RecordingFilter()
    env._coact_filter_ready = True
    calls = []

    def fake_call(prompt):
        calls.append(prompt)
        assert "1> alpha.py:10: import os" in prompt
        return json.dumps({"type": "plain", "content": "result=42"})

    monkeypatch.setattr(env, "_call_coact_4b", fake_call)
    out = env.execute({"command": "cat alpha.py", "context_focus_question": "what is result?"})
    assert out["output"] == "result=42"
    assert len(calls) == 1
    entry = baseline_log[-1]
    assert entry["raw_output"] == raw_stdout
    assert entry["compressed_output"] == "result=42"
    assert entry["coact_compression"]["parse_status"] == "valid_plain"
    assert entry["coact_compression"]["fallback_used"] is False
    assert entry["coact_compression"]["kept_ratio"] < 1.0
    assert env.coact_compression_stats[-1]["parse_status"] == "valid_plain"

    out_no_focus = env.execute({"command": "cat alpha.py"})
    assert out_no_focus["output"] == raw_stdout
    assert len(calls) == 1

    captured = {}

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            payload = {"choices": [{"message": {"content": '{"type":"unchanged","content":null}'}}]}
            return json.dumps(payload).encode("utf-8")

    def fake_urlopen(req, timeout=None):
        captured["url"] = req.full_url
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        return _Resp()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    reply = worker_ns["CapturingLocalEnvironment"]._call_coact_4b(env, "PROMPT-TEXT")
    assert reply == '{"type":"unchanged","content":null}'
    assert env.coact_compression_calls == 1
    assert captured["url"] == "http://127.0.0.1:9/v1/chat/completions"
    assert captured["payload"]["max_tokens"] == 1024
    assert captured["payload"]["temperature"] == 0.0
    assert captured["payload"]["messages"][0]["content"] == "PROMPT-TEXT"


def test_model_exposes_upstream_bash_schema_and_guidance(worker_ns, monkeypatch):
    upstream = worker_ns["_load_coact_upstream"](worker_ns["_DEFAULT_COACT_SRC_ROOT"])
    model_cls = worker_ns["_build_context_focus_model_class"](upstream)
    model = model_cls(
        model_name="openai/deepseek-chat",
        model_kwargs={"api_base": "http://localhost/v1"},
        cost_tracking="ignore_errors",
    )
    captured = {}
    fake_litellm = types.ModuleType("litellm")

    def completion(**kwargs):
        captured.update(kwargs)
        return "response"

    fake_litellm.completion = completion
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)
    assert model._query([{"role": "user", "content": "hi"}]) == "response"
    assert captured["tools"] == [upstream["CONTEXT_FOCUS_BASH_TOOL"]]
    assert captured["model"] == "openai/deepseek-chat"

    tool_call = types.SimpleNamespace(
        id="call_1",
        function=types.SimpleNamespace(
            name="bash",
            arguments=json.dumps({"command": "ls", "context_focus_question": "  list files  "}),
        ),
    )
    response = types.SimpleNamespace(
        choices=[types.SimpleNamespace(message=types.SimpleNamespace(tool_calls=[tool_call]))]
    )
    actions = model._parse_actions(response)
    assert actions[0]["command"] == "ls"
    assert actions[0]["context_focus_question"] == "list files"
    assert actions[0]["tool_call_id"] == "call_1"

    assert worker_ns["_build_system_template"]("BASE", None) == "BASE"
    assert (
        worker_ns["_build_system_template"]("BASE", upstream)
        == "BASE\n" + upstream["CONTEXT_FOCUS_GUIDANCE"]
    )


def test_quality_gate_uses_real_compression_protocol(server_mod, monkeypatch):
    _install_upstream_dependency_stubs(monkeypatch)
    prompts = []
    gen_calls = []

    class _Backend:
        def __init__(self, reply_builder):
            self.reply_builder = reply_builder

        def generate(self, messages, *, max_new_tokens=1024, temperature=0.0, enable_thinking=False):
            prompt = messages[0]["content"]
            prompts.append(prompt)
            gen_calls.append({"max_new_tokens": max_new_tokens, "temperature": temperature})
            return {
                "text": self.reply_builder(prompt),
                "prompt_tokens": 10,
                "completion_tokens": 100,
                "peak_vram_gib": 0.5,
            }

        def peak_vram_gib(self):
            return 0.5

    def valid_reply(prompt):
        numbered = [ln for ln in prompt.splitlines() if _re.match(r"^\d+> ", ln)]
        max_line = max(int(ln.split(">", 1)[0]) for ln in numbered)
        return json.dumps(
            {"type": "code", "content": [f"2-{max_line - 2}:unrelated intermediate output"]}
        )

    report = server_mod.run_3_sample_quality_gate(backend=_Backend(valid_reply))
    assert report["passed"] is True, report["failure_reasons"]
    assert len(prompts) == 3
    assert gen_calls and all(
        call == {"max_new_tokens": 1024, "temperature": 0.0} for call in gen_calls
    )
    gen_meta = report["generation_config"]
    assert gen_meta["temperature"] == 0.0
    assert gen_meta["max_new_tokens"] == 1024
    assert gen_meta["upstream_eval"]["temperature"] == 0.6
    assert gen_meta["upstream_eval"]["max_tokens"] == 81920
    assert gen_meta["upstream_eval_config_source"] == "config/config.yaml:evaluation.coact"
    assert gen_meta["manual_audit_required"] is True
    for prompt in prompts:
        assert "You are a context compression assistant." in prompt
        assert "## Context Focus Question" in prompt
        assert "1> " in prompt
        assert "You are a concise tool-output compressor" not in prompt
    for sample in report["samples"]:
        assert sample["protocol_valid"] is True
        assert sample["used_line_references"] is True
        assert sample["compression_ratio"] < 0.75

    bad_report = server_mod.run_3_sample_quality_gate(
        backend=_Backend(lambda prompt: "NOT A JSON RESPONSE")
    )
    assert bad_report["passed"] is False
    assert any("protocol_invalid" in reason for reason in bad_report["failure_reasons"])
    assert all(sample["protocol_valid"] is False for sample in bad_report["samples"])
