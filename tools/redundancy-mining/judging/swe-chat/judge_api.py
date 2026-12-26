"""Network edge of the redundancy-judging run: API key, prompt constants,
one HTTP call, and the balance query. The loop and the database live in a
sibling ``judge_llm.py`` which imports from here; this module never
imports product code.

Usage::

    py -3.13 judge_api.py --balance          # print balance, exit
    py -3.13 judge_api.py --prompt-hash      # print the hash and the protocol version

Output is stable-key JSON on stdout.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PROTOCOL_VERSION = "v1.2"
BASE_URL = "https://api.deepseek.com"
MODEL = "deepseek-chat"

# Protocol text, copied verbatim -- editing invalidates every result.
SYSTEM_PROMPT = """你是 agent 执行轨迹的冗余判定员。你只依据下面给出的证据判定，不推测、不脑补、不用常识补全证据里没有的事实。

三条硬规则：
1. 保守方向：任何一层证据不足，选 unknown 或 NOT_REDUNDANT，绝不选冗余。
2. 证据指针强制：每一个 "no" 都必须附逐字摘录（原文语言）+ turn 号。给不出摘录就把该层改判 unknown。
   摘录必须是从证据块里**连续照抄的一段**：不要加 "t123:" 之类的标号，不要把两处拼在一起，
   不要用省略号，不要转述或改写。turn 号写进 evidence_turns 字段，不要写进 evidence。
3. 意图纯度：用户目标只能从【任务意图】块的用户原话推导。agent 自己的思考、解释、总结不得作为目标的依据。

输出严格 JSON，不要输出 JSON 以外的任何文字。"""

JUDGING_STEPS = """## 八、判定步骤

L0 切段：把窗口里的 agent 事件切成若干"行为段"。一个段 = 共享同一操作对象与同一意图、可用同一条贡献链从头判到尾的一组事件。
   - 段内事件不要求相邻（隔了几十步的同一条命令仍是同一段）。
   - 跨越用户发言的事件不得并入同一段。
   - 若一个段内不同事件的判定结果不同，说明切错了：重切；重切后仍混合则该段判 NOT_REDUNDANT 并在 segmentation_note 说明。

对每个段依次回答。Q1–Q4 第一个 "no" 即定类并停止后续 Q；G0 例外，G0=no 不停止。

G0 用户目标能否从【任务意图】的用户原话唯一确定？ unique / ambiguous
   ambiguous 必须指出具体哪一句、哪两种解读；指不出就填 unique。
   ambiguous 只封 Q4（该段 R 填 R4_undecidable），Q1–Q3 照常判。

Q1 这个段产生了任何"新的"信息或状态改变吗？ yes / no(→R1) / unknown(→R0)
   判 no 的充分证据（任选其一，逐字引用）：
   a) 工具名 + 归一化参数 + 输出 三者同一（语义同一亦可，但要写明为何等价）；
   b) 违反本会话内已经暴露过的工具契约、必然失败的调用（首次失败不算——首次失败的错误信息通常是新信息）；
   c) 输出为空且期间无任何状态改变。
   判 no 之前必须扫一遍其间是否发生：写入/编辑、外部变更、上下文重置标记、api_error、被省略的事件区间。
   存在其一，或相关区间被省略 → 选 unknown（不是 no）。

Q2 它的产出向下游传播了吗——被后续步骤消费，或它本身就是向交付存续的产物？ yes / no(→R2) / unknown(→R0)
   产物型（改了工作区或外部持久状态：写文件、commit、写类 API 调用；或输出构成最终回复的一部分）→ 零步传播，直接 yes 进 Q3。
   信息型（只把信息带进上下文：读取、检索、查询、诊断）→ 需要至少一步下游消费才算 yes。
   消费包括：被后续步骤引用/摘录、作为后续调用的参数来源、写进最终回复或产物、状态被后续动作依赖（装包→运行、切分支→提交）。
   护栏：仅为收拾本段自身造成的破坏而发生的动作，不算消费（净效果是还原到本段之前）；
         在本段产物之上继续修改或精化，算消费（正常迭代开发）。
   窗口截断导致看不到下游 → unknown，不是 no。

Q3 它的产物最终进入交付了吗？ yes / no(→R3) / unknown(→R0)
   证据优先级：【七、commit 摘要】里该文件的命中结论 → 窗口内的覆盖/回滚/删除 → 会话尾是否引用 → 文件快照路径。
   commit 摘要给的是程序算出的三值（命中 / 未命中 / 无 commit 数据），直接采信，不要自己推路径。
   判 no 要求完全丢弃而非迭代改进（迭代改进会引用被改内容）。
   用户口头认可 ≠ 进入交付，两者分开记。四种证据都拿不到（含"无 commit 数据"）→ unknown。

Q4 交付的这一部分在【任务意图】里吗？ yes(→NOT_REDUNDANT) / no(→R4) / unknown(→R0)
   G0=ambiguous 时本层一律 R4_undecidable。
   "用户事后表示喜欢"不是理由；回到用户原话：若原话允许以任何形式呈现，则视为在意图内。

然后独立回答：

B 发生时任务还有没有救：本语料无失败标注，一律填 B0，不要猜。

C 零贡献的近因来自谁：C1 agent 自身 / C2 需求侧 / C3 环境或框架
  若 C2：demand_reason = ambiguity（含糊需求的合理响应）/ requirement_change（需求变更使先前工作作废）/
         user_directed（用户明确指令要求）/ other（三者都不合，必须在 demand_reason_note 写清理由，不要强塞）。
  若 C2 或 C3：豁免是否已失效？——触发条件（歧义、上下文被逐出、瞬时故障）是否已被解决而仍在重复？
         必答 exemption_expired："yes"（已失效，故改判 C1）/ "no"（豁免仍成立）/ "na"（本段不涉及豁免）。
         答不出按已失效计，即填 "yes" 并归 C1。

D 后果：D1 纯消耗 / D2 挤占（撞上预算、轮次或上下文上限而未完成）/ D3 污染（其产物或上下文留存使后续决策变差）。
  判 D3 必须给出一条从该冗余产物到后续错误决策的证据链；给不出就填 D1 并把 harm_cooccurred 设为 true。

status 由 R 唯一决定，不是"你有多确定"：R ∈ {R1,R2,R3,R4} → "confirmed"；R = NOT_REDUNDANT → "refuted"；
  R ∈ {R0, R4_undecidable} → "undecidable"。填错会被机检打回。

最后给出：span_range、member_turns（该段全部事件的 turn 号。**只能取自【窗口事件】块里实际出现的 turn**，
且必须是 agent 侧事件（tool_use / assistant_response / 思考）的 turn——会话尾块、上下文重置标记块、
任务意图块里的 turn 都不属于本窗，写进去该段会被机检降为不可判定）、evidence（连续照抄的一段原文）、evidence_turns、
mechanism（用你自己的话描述发生了什么，禁止使用 repetition / repeat / loop / retry / drift / rework / idle / redundant 及其中文对应词）、
注意 evidence 一栏只放**一段连续照抄的原文**（机检会拿它当子串在你看到的证据里回溯匹配，匹配不上该段一律降为不可判定），turn 号一律放 evidence_turns、
missing_evidence（从固定词表里选：no_downstream_visible / session_truncated / no_acceptance_signal /
supersession_ambiguous / cost_unattributable / segmentation_mixed / pure_reasoning_unobservable）。
不要估算 token 数——成本由外部程序计算。

## 九、输出格式（严格 JSON）
{"window_id":"...","g0":"unique|ambiguous","g0_evidence":"...","intent_checklist":["..."],
 "segments":[{"span_range":[0,0],"member_turns":[0],"origin_node":"agent",
   "R":"R1","B":"B0","C":"C1","demand_reason":null,"demand_reason_note":null,
   "exemption_expired":"na","D":"D1","harm_cooccurred":false,"status":"confirmed",
   "evidence":"...","evidence_turns":[0],"mechanism":"...","missing_evidence":[]}],
 "no_redundancy_reason":"segments 为空时必填","segmentation_note":""}"""

REPO_ROOT = Path(__file__).resolve().parents[3]  # worktree root holding config.py

_DEEPSEEK_KEY_RE = re.compile(r'"deepseek"\s*:\s*\{[^}]*?"api_key"\s*:\s*"([^"]+)"')
_KEY_RE = re.compile(r"sk-[A-Za-z0-9]{16,}")


class ApiError(RuntimeError):
    """A network call failed after its retries ran out, or no key was found."""


def _redact(text: str) -> str:
    """Mask anything that looks like an API key before it reaches an exception."""
    return _KEY_RE.sub("sk-***REDACTED***", text)


def resolve_key(env_var: str | None = None, config_path: Path | None = None) -> str:
    """The key for this run: config.py first, environment second. Reversed
    on purpose -- DEEPSEEK_API_KEY here is retired with a negative balance.
    When env_var is given it wins instead; config.py is read as text."""
    if env_var is not None:
        key = os.getenv(env_var)
        if key:
            return key
    path = config_path or (REPO_ROOT / "config.py")
    if path.is_file():
        match = _DEEPSEEK_KEY_RE.search(path.read_text(encoding="utf-8"))
        if match:
            return match.group(1)
    if env_var is None:
        key = os.getenv("DEEPSEEK_API_KEY")
        if key:
            return key
    raise ApiError("no API key: config.py has no 'deepseek' provider block "
                   "and the environment is empty")


def prompt_hash() -> str:
    """sha256 of the protocol template (not a filled-in prompt), first 16
    hex chars -- the caller's primary-key component."""
    digest = hashlib.sha256(
        (SYSTEM_PROMPT + JUDGING_STEPS + PROTOCOL_VERSION).encode("utf-8"))
    return digest.hexdigest()[:16]


def user_message(pack_message: str) -> str:
    """The seven evidence blocks from evidence.build_pack, then the judging steps."""
    return pack_message + "\n\n" + JUDGING_STEPS


def call_judge(key, message, *, temperature, model=MODEL, base_url=BASE_URL,
               timeout=180, attempts=5) -> dict:
    """One judging call; never returns on failure. Retries 429, any 5xx
    and socket timeouts (backoff 2s doubling to 60s, jittered); other 4xx
    raise immediately. latency_ms covers retries too -- that is the run's
    throughput."""
    body = json.dumps({
        "model": model,
        "temperature": temperature,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": message}],
    }).encode("utf-8")
    headers = {"Content-Type": "application/json",
               "Authorization": "Bearer " + key}
    t0 = time.time()
    delay = 2.0
    last_error = None
    for attempt in range(1, attempts + 1):
        req = urllib.request.Request(base_url.rstrip("/") + "/v1/chat/completions",
                                     data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            usage = data.get("usage", {}) or {}
            return {
                "content": data["choices"][0]["message"]["content"],
                "input_tokens": usage.get("prompt_tokens", 0),
                "output_tokens": usage.get("completion_tokens", 0),
                "cache_hit_tokens": usage.get("prompt_cache_hit_tokens", 0),
                "latency_ms": int((time.time() - t0) * 1000),
                "attempts": attempt,
            }
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            if exc.code == 429 or exc.code >= 500:
                last_error = f"HTTP {exc.code}: {detail}"
            else:
                raise ApiError(_redact(f"HTTP {exc.code}: {detail}")) from exc
        except (urllib.error.URLError, TimeoutError, OSError,
                http.client.HTTPException, ValueError) as exc:
            # HTTPException: IncompleteRead -- the stream cut off mid-chunk.
            # It subclasses neither URLError nor OSError, so one truncation
            # (0.6% of calls on 2026-08-06) escaped and killed a whole run.
            # ValueError here is only json/utf-8 decode of such a truncated
            # body; a well-formed body with a surprise shape still raises
            # KeyError past this clause and stops the run, as it should.
            last_error = f"{type(exc).__name__}: {exc}"
        if attempt < attempts:
            time.sleep(delay * (0.5 + random.random()))
            delay = min(delay * 2.0, 60.0)
    raise ApiError(_redact(
        f"call_judge failed after {attempts} attempts: {last_error}"))


def balance(key, *, base_url=BASE_URL) -> dict:
    """Current account balance in CNY -- how the run measures its own cost."""
    req = urllib.request.Request(
        base_url.rstrip("/") + "/user/balance",
        headers={"Authorization": "Bearer " + key})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise ApiError(_redact(f"balance HTTP {exc.code}: {detail}")) from exc
    except OSError as exc:
        raise ApiError(f"balance request failed: {exc}") from exc
    for info in data.get("balance_infos", []):
        if info.get("currency") == "CNY":
            return {
                "is_available": bool(data.get("is_available", False)),
                "total_cny": float(info.get("total_balance", 0.0)),
            }
    raise ApiError("balance response has no CNY entry")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--balance", action="store_true",
                    help="print the account balance, then exit")
    ap.add_argument("--prompt-hash", action="store_true",
                    help="print the protocol hash and version, then exit")
    args = ap.parse_args(argv)

    if args.balance:
        payload = balance(resolve_key())
    elif args.prompt_hash:
        payload = {"protocol_version": PROTOCOL_VERSION,
                   "prompt_hash": prompt_hash()}
    else:
        ap.error("nothing to do: pass --balance or --prompt-hash")
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console default is GBK
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
