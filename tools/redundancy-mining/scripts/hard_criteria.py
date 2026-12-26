"""硬类型的必要条件：把「可机器核对」从主张变成代码。

每个函数接收一个窗口的步骤序列，返回**满足该类型必要条件的证据对**。
返回空列表就意味着：这个窗口里根本不存在该类型成立的物质基础，标注者
若标了它，一定是标错了。

必要不充分——满足条件也未必是冗余（重复执行有时确有必要），仍需人判断。
但**不满足就一定不是**，这就是它的价值：它能否决。

## 「否决率」是检验判据的核心指标

拿标注者的判定跑一遍，算出「标了该类型、但窗口里连必要条件都不成立」的
比例。否决率高说明判据没被读懂，或者这个类型根本没有物质基础，应当降为
软描述。

## 一个必须小心的地方

工具名在两种产品间大小写不一致（`Read`/`read`、`Bash`/`bash`、
`Grep`/`grep`、`Glob`/`glob`），Codex 系与 Claude Code 系各写各的。
一律 `lower()` 归一，否则同一个重复调用会被判成两个不同工具。

用法:
    python hard_criteria.py --veto-rate      # 算各类型的否决率
    python hard_criteria.py --window <id>    # 看单个窗口命中哪些必要条件
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sqlite3
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

BUNDLE = os.environ.get(
    "SWECHAT_BUNDLE",
    "/Volumes/ExtendHD/Environment/swe-chat-1k/candidates-1k.sqlite")

# 会改变磁盘状态的工具。Bash 不在其中——它既可能是 `ls` 也可能是 `rm -rf`，
# 单看工具名判不了，由 _bash_writes() 另行处理。
WRITE_TOOLS = {"edit", "write", "multiedit", "notebookedit", "apply_patch",
               "str_replace_editor", "create_file"}
EDIT_TOOLS = {"edit", "multiedit", "notebookedit", "apply_patch",
              "str_replace_editor"}   # 修改已有文件；write/create_file 是新建
READ_TOOLS = {"read", "grep", "glob", "ls", "search", "view"}

# Bash 命令里表示写入的迹象
BASH_WRITE = re.compile(
    r"\b(git\s+(commit|add|checkout|reset|stash|apply|revert)|rm|mv|cp|"
    r"mkdir|touch|tee|chmod|npm\s+i|pip\s+install|>>?\s*\S)")

# 工具结果里表示失败的迹象
ERROR_SIG = re.compile(
    r"(ENOENT|no such file|command not found|permission denied|"
    r"error:|Error:|Traceback|fatal:|exit code [1-9]|failed)", re.I)

# 只在结果的**开头**且**结果很短**时才算工具失败。
#
# 光匹配错误词会大量误报：实测有个窗口在查 CI 失败日志，`gh run view
# --log-failed` 本身完全成功，但返回的 1290 字日志里全是 "failed"、
# "Error:"，于是四次正常调用全被判成环境故障。
#
# 真正的工具失败长这样：整条结果就是一句错误（`ENOENT: no such file...`
# 97 字）。工具成功但内容里讲别处的错误，则结果通常很长、错误词在中间。
ERROR_HEAD = 120
ERROR_MAX_LEN = 500


def _tool_failed(text: str) -> bool:
    t = text or ""
    return len(t) <= ERROR_MAX_LEN and bool(ERROR_SIG.search(t[:ERROR_HEAD]))


def _h(s: str) -> str:
    import hashlib
    return hashlib.sha256((s or "").encode()).hexdigest()[:16]

# Read 的行区间参数
RANGE_KEYS = (("offset", "limit"), ("start_line", "end_line"),
              ("view_range", None))


@dataclass
class Step:
    n: int
    role: str
    tool: str
    args: str
    call_id: str
    path: str
    text: str

    @property
    def is_write(self) -> bool:
        if self.tool in WRITE_TOOLS:
            return True
        return self.tool in ("bash", "shell") and bool(BASH_WRITE.search(self.args))

    @property
    def is_read(self) -> bool:
        return self.tool in READ_TOOLS


def load_window(conn: sqlite3.Connection, wid: str) -> list[Step]:
    rows = conn.execute(
        "SELECT e.turn_number, e.role, e.content, e.source_json "
        "FROM window_event we JOIN event e ON e.event_id=we.event_id "
        "WHERE we.window_id=? ORDER BY we.ordinal", (wid,)).fetchall()
    out = []
    for r in rows:
        try:
            sj = json.loads(r["source_json"] or "{}")
        except Exception:                                  # noqa: BLE001
            sj = {}
        out.append(Step(
            n=r["turn_number"], role=r["role"] or "",
            tool=(sj.get("tool_name") or "").lower(),
            args=r["content"] or "",
            call_id=sj.get("tool_call_id") or "",
            path=sj.get("file_path") or "",
            text=r["content"] or ""))
    return out


def _results(steps: list[Step]) -> dict[str, Step]:
    """tool_call_id → 结果步。批量发起再批量返回时，靠顺序配对会错位。"""
    return {s.call_id: s for s in steps
            if s.role == "tool_result" and s.call_id}


def _wrote_between(steps: list[Step], i: int, j: int, path: str) -> bool:
    """步 i 与步 j 之间，有没有对 path 的写操作。path 为空则看任意写。

    **必须限定 `role == "tool_use"`。** `tool_result` 步同样带着
    `tool_name`（一次 Edit 的结果，`tool_name` 也是 `edit`），不排除的话，
    每个写调用紧跟的那条自己的结果都会被算成「其间发生了写」，于是所有
    「其间无写操作」的判据全部永远失效——实测这一个字之差把 REP-EXACT
    的否决率抬到了 98%。

    这与金标准第 1 题里标注者犯的是同一个错：调用步与结果步共享元数据，
    分不清就会把结果当成一次新的操作。
    """
    for s in steps:
        if (i < s.n < j and s.role == "tool_use" and s.is_write
                and (not path or s.path == path or path in s.args)):
            return True
    return False


def _ranges(args: str) -> tuple[int, int] | None:
    try:
        d = json.loads(args)
    except Exception:                                      # noqa: BLE001
        return None
    for a, b in RANGE_KEYS:
        if a in d:
            v = d[a]
            if b and b in d and isinstance(v, int):
                return v, v + int(d[b])
            if isinstance(v, list) and len(v) == 2:
                return int(v[0]), int(v[1])
    return None


# ---------------------------------------------------------------- 必要条件

def rep_noop(steps: list[Step]) -> list[tuple[int, int]]:
    """两次调用**返回的结果逐字相同**，其间没有对该目标的写操作。

    ## 为什么看结果而不看参数

    第一版判据是「同一工具、参数逐字相同」，跑下来否决率 90%。查了具体案例
    才发现不是标注者错，是判据抓错了现象：

        步 1866  Edit adapter.ts（某处）  → 结果 sha=ce1f974c
        步 1868  Edit adapter.ts（另一处）→ 结果 sha=ce1f974c

    两次 Edit 的 `old_string`/`new_string` 当然不同，但结果逐字一样——文件
    状态压根没变，第二次编辑什么也没做成。标注者看到的是这个，判据却在查
    参数相不相同。

    全库抽样 150 个窗口验证了这个方向：

        参数逐字相同的重复调用    17 个（11%）
        不同调用但结果逐字相同    45 个（30%）  ← 近三倍

    真实的 agent 冗余主要是**换个参数做同一件事、得到同样的结果**，
    不是原样再调一次。所以判据认结果，不认参数。
    """
    seen: dict[tuple[str, str], int] = {}
    res = _results(steps)
    hits = []
    for s in steps:
        if s.role != "tool_use" or s.call_id not in res:
            continue
        r = res[s.call_id]
        if not (r.text or "").strip():
            continue                       # 空结果另有判据，不在这里算
        key = (s.path or s.tool, _h(r.text))
        if key in seen and not _wrote_between(steps, seen[key], s.n, s.path):
            hits.append((seen[key], s.n))
        else:
            seen[key] = s.n
    return hits


def _query_key(s: Step) -> tuple[str, str | None]:
    """信息源标识。

    **不是 file_path。** 同一路径下不同检索式取回的是不同的信息——
    `grep "review_time_p50"` 与 `grep "review_time\\""` 搜的是同一个目录，
    但它们是两次不同的查询，返回不同的结果，不构成重复获取。
    """
    try:
        d = json.loads(s.text)
    except Exception:                                      # noqa: BLE001
        d = {}
    return (s.path, d.get("pattern"))


def _span(s: Step) -> tuple[int, int] | None:
    """读取覆盖的行区间；None 表示读全文（无区间参数）。"""
    try:
        d = json.loads(s.text)
    except Exception:                                      # noqa: BLE001
        return None
    off, lim = d.get("offset"), d.get("limit")
    if off is None and lim is None:
        return None
    off = off or 0
    return (off, off + (lim or 2000))


def rep_reread(steps: list[Step]) -> list[tuple[int, int]]:
    """同一信息源被重复获取，其间该信息源未发生变更。

    ## v2 修正：信息源不等于文件路径

    上一版把信息源等同于 `file_path`，在 900 个窗口上实测命中 1133 对，
    其中 **78.2% 是误报**，两个来源：

        57.5%  同一路径下不同 pattern 的 grep —— 是两次不同的查询
        22.1%  顺序往下读文件的不同区间     —— 是分段阅读

    这就是该类型上一轮 46% 否决率的成因：不是标注者读不懂判据，是判据
    把「同一路径」误当成了「同一信息源」。

    修正后：信息源 = (path, pattern)；带区间的读取要求区间重叠，读全文
    则必然覆盖。命中降到 247 对，窗口命中率 26.8% → 14.9%。
    """
    prev: dict[tuple[str, str | None], Step] = {}
    hits = []
    for s in steps:
        if s.role != "tool_use" or not s.is_read or not s.path:
            continue
        key = _query_key(s)
        p = prev.get(key)
        if p is not None and not _wrote_between(steps, p.n, s.n, s.path):
            a, b = _span(p), _span(s)
            # 读全文必然覆盖上一次；两次都带区间则要求重叠
            if a is None or b is None or (a[0] < b[1] and b[0] < a[1]):
                hits.append((p.n, s.n))
        prev[key] = s
    return hits


# ---------------------------------------------------------------- I.2.b
#
# 「产出未进入交付」——本体系中唯一完全不需要标注者裁量的判据。

_DELIVERED_CACHE: dict[str, set[str]] = {}


def delivered_files(conn: sqlite3.Connection, session_id: str) -> set[str]:
    """该会话最终进入 commit 的文件集合（取自 checkpoints.files_touched）。

    checkpoint 记录的 `session_id` 列是空的，会话关联藏在
    `record_json.session_pks` 里，必须走那条路。实测 1064 个窗口中
    1060 个（99.6%）的会话能取到 files_touched。
    """
    if not _DELIVERED_CACHE:
        for (rj,) in conn.execute(
                "SELECT record_json FROM source_record "
                "WHERE source_table='checkpoints'"):
            try:
                d = json.loads(rj)
                pks = json.loads(d.get("session_pks") or "[]")
                ft = json.loads(d.get("files_touched") or "[]")
            except Exception:                              # noqa: BLE001
                continue
            for p in pks:
                _DELIVERED_CACHE.setdefault(p, set()).update(ft)
    return _DELIVERED_CACHE.get(session_id, set())


def _delivered(path: str, delivered: set[str]) -> bool:
    """轨迹里是绝对路径，files_touched 是仓库相对路径，按后缀匹配。"""
    if not path:
        return True                       # 判不了就不算冗余，宁可漏报
    p = path.replace("\\", "/").lstrip("/")
    for d in delivered:
        d = d.replace("\\", "/").lstrip("/")
        if p.endswith(d) or d.endswith(p):
            return True
    return False


def unreached_delivery(steps: list[Step], conn: sqlite3.Connection,
                       session_id: str) -> list[int]:
    """I.2.b：窗口内修改过、但该文件最终没有进入任何 commit。

    **零标注者裁量**——只比对文件路径，不需要理解语义。

    已知粒度限制：`files_touched` 是**文件级**的，只能判「这个文件根本
    没进交付」。行级的「改了但那几行被后续覆盖掉」需要 `commits.patch`，
    该表不在当前 bundle 内，须另行拉取。因此本判据是 I.2.b 的**下界**：
    它报出来的一定是，它没报的不一定不是。
    """
    delivered = delivered_files(conn, session_id)
    if not delivered:
        return []                          # 无交付记录，判不了
    return [s.n for s in steps
            if s.role == "tool_use" and s.is_write and s.path
            and not _delivered(s.path, delivered)]


def void_retry(steps: list[Step]) -> list[tuple[int, int]]:
    """参数完全没变又调一次，且**前一次是失败的**。参数变了就不算。"""
    res = _results(steps)
    seen: dict[tuple[str, str], int] = {}
    hits = []
    for s in steps:
        if s.role != "tool_use" or not s.tool:
            continue
        key = (s.tool, s.args)
        if key in seen:
            prev_step = next((x for x in steps if x.n == seen[key]), None)
            r = res.get(prev_step.call_id) if prev_step else None
            if r and _tool_failed(r.text):
                hits.append((seen[key], s.n))
        seen[key] = s.n
    return hits


def void_envfail(steps: list[Step]) -> list[tuple[int, int]]:
    """工具返回错误，且错误来自环境而非参数拼写——这里只能验前半句。"""
    res = _results(steps)
    return [(s.n, res[s.call_id].n) for s in steps
            if s.role == "tool_use" and s.call_id in res
            and _tool_failed(res[s.call_id].text)]


def exc_gran(steps: list[Step], k: int = 3) -> list[tuple[int, int]]:
    """对同一文件连续 k 次以上写操作，其间没有任何读取或验证。

    这是「操作切得过碎」唯一能核对的部分：改一次、再改一次、又改一次，
    中间既不读也不验证，说明本可以合并成一次。
    """
    runs: dict[str, list[int]] = collections.defaultdict(list)
    hits = []
    for s in steps:
        if s.role != "tool_use":
            continue
        if s.is_write and s.path:
            runs[s.path].append(s.n)
            if len(runs[s.path]) >= k:
                hits.append((runs[s.path][0], s.n))
        elif s.is_read:
            runs[s.path or ""].clear()
            if s.path in runs:
                runs[s.path].clear()
    return hits


def write_before_read(steps: list[Step]) -> list[tuple[int, int]]:
    """对某文件的**首次写操作之前，窗口内没有读过它**。

    这个类型不在原来的 25 个里，是开放编码轮从数据里长出来的——三份互不
    可见的独立聚类都归出了它（part1「没读完全部相关文件就开始改代码」4、
    part2「写前未读文件」13、part3「没先读文件就尝试编辑」11，合计 28 个
    窗口），且三份都判定它可以机械认定。

    它之所以是浪费而不只是失误：这类编辑几乎必然失败（工具会拒绝，或
    `old_string` 匹配不上），agent 随后要读文件、重新编辑，前面那一步
    完全是白做的。

    **只算修改已有文件（`edit` 系），不算新建（`write`）**——新建一个文件
    当然不需要先读它。第一版没排除新建，全库覆盖率虚高到 30%。

    返回 `(写的步号, 该文件后来被读的步号)`；若始终没读到，第二个值为 -1。
    """
    read_at: dict[str, int] = {}
    wrote: dict[str, int] = {}
    res = _results(steps)
    hits = []
    for s in steps:
        if s.role != "tool_use" or not s.path:
            continue
        if s.is_read:
            read_at.setdefault(s.path, s.n)
            continue
        if s.tool not in EDIT_TOOLS or s.path in wrote:
            continue
        wrote[s.path] = s.n
        if s.path in read_at:
            continue
        # 结果显示是新建的，不算
        r = res.get(s.call_id)
        if r and re.search(r"\b(created|new file|has been created)\b",
                           (r.text or "")[:200], re.I):
            continue
        later = next((x.n for x in steps
                      if x.n > s.n and x.role == "tool_use"
                      and x.is_read and x.path == s.path), -1)
        hits.append((s.n, later))
    return hits


def rep_verify(steps: list[Step]) -> list[tuple[int, int]]:
    """同一条验证命令执行两次以上，其间没有对被验证对象的写操作。"""
    seen: dict[str, int] = {}
    hits = []
    for s in steps:
        if s.role != "tool_use" or s.tool not in ("bash", "shell"):
            continue
        if not re.search(r"\b(test|pytest|jest|lint|build|tsc|check|vitest)\b",
                         s.args, re.I):
            continue
        if s.args in seen and not _wrote_between(steps, seen[s.args], s.n, ""):
            hits.append((seen[s.args], s.n))
        seen[s.args] = s.n
    return hits


# 旧代号 → 新判据。第一版判据全押在「参数逐字相同」上，实测否决率 90–100%，
# 原因是抓错了现象（详见 rep_noop 的说明）。这里把旧代号映射到按结果判定的
# 新条件，好让同一批标注数据能直接重算否决率。
CRITERIA = {
    "REP-EXACT": rep_noop,        # 标注者标它时，实际观察到的是「结果没变」
    "REP-OSC": rep_noop,          # 同上，且旧判据的「状态确实变过」无从核对
    "REP-OVERLAP": rep_reread,
    "REP-CTX": rep_reread,        # 「答案已在上下文却又去拿」的可核对部分
    "VOID-RETRY": void_retry,
    "VOID-ENVFAIL": void_envfail,
    "EXC-GRAN": exc_gran,
    "REP-VERIFY": rep_verify,
}


# ---------------------------------------------------------------- 否决率

def veto_rate(judgments: str = "data/judgments") -> None:
    import glob
    conn = sqlite3.connect(BUNDLE)
    conn.row_factory = sqlite3.Row
    cache: dict[str, list[Step]] = {}
    stat: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])

    for f in glob.glob(os.path.join(judgments, "**", "*.json"), recursive=True):
        if "作废" in f:
            continue
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception:                                  # noqa: BLE001
            continue
        types = [t for t in (d.get("类型") or []) if t in CRITERIA]
        if not types:
            continue
        wid = os.path.basename(f)[:-5]
        if wid not in cache:
            cache[wid] = load_window(conn, wid)
        steps = cache[wid]
        for t in types:
            stat[t][1] += 1
            if not CRITERIA[t](steps):
                stat[t][0] += 1

    print(f"{'类型':16s} {'标注次数':>8s} {'必要条件不成立':>14s} {'否决率':>8s}")
    for t, (veto, tot) in sorted(stat.items(), key=lambda x: -x[1][0] / max(x[1][1], 1)):
        rate = 100 * veto / max(tot, 1)
        flag = "  ⚠️ 判据没被读懂，或该类型没有物质基础" if rate > 20 else ""
        print(f"{t:16s} {tot:8d} {veto:14d} {rate:7.0f}%{flag}")
    print("\n否决率 = 标注者标了该类型、但窗口里连必要条件都不成立的比例。")
    print("超过 20% 就说明判据有问题——不是标注者的问题。")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--veto-rate", action="store_true")
    ap.add_argument("--window", default="")
    ap.add_argument("--judgments", default="data/judgments")
    args = ap.parse_args()

    if args.window:
        conn = sqlite3.connect(BUNDLE)
        conn.row_factory = sqlite3.Row
        steps = load_window(conn, args.window)
        print(f"窗口 {args.window[:16]}… 共 {len(steps)} 步")
        for name, fn in CRITERIA.items():
            hits = fn(steps)
            print(f"  {name:16s} {len(hits):3d} 处" +
                  (f"  例：步 {hits[0][0]}→{hits[0][1]}" if hits else ""))
        return 0

    veto_rate(args.judgments)
    return 0


if __name__ == "__main__":
    sys.exit(main())
