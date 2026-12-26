"""标注库 schema 与访问helper。

单文件 SQLite，位置 `docs/research/empirical-study/data/redundancy.db`（已 gitignore）。

五张表对应挖掘流程的五个阶段：

    sessions       抽样框：全库筛过一遍模型后的会话清单
    candidates     候选窗口：锚点 + 窗口范围 + 客观信号
    judgments      每候选每判定者一行（同一候选会有 2 个独立判定者）
    disagreements  两个判定者不一致的项，待人工仲裁
    annotations    仲裁后的最终标注 —— **唯一允许进统计的表**

「唯一允许进统计的表」这条是硬约束：judgments 里有未校验、未仲裁、
被判无效的记录，直接拿去统计会把模型的错判当成数据。
"""

from __future__ import annotations

import json
import os
import sqlite3

DB_PATH = os.environ.get(
    "REDUNDANCY_DB",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data",
                 "redundancy.db"),
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id      TEXT PRIMARY KEY,
    row_offset      INTEGER,   -- 在 sessions 表中的原始顺序，采样口径可复现
    repo_id         TEXT,
    agent           TEXT,      -- 产品标识（Claude Code / Gemini CLI / unknown）
    main_model      TEXT,      -- transcript 头部第一个模型名 = 主链模型
    all_models      TEXT,      -- JSON 数组：头部出现过的全部模型
    session_success TEXT,
    turn_count      INTEGER,
    prompt_count    INTEGER,
    tool_call_count INTEGER,
    duration_seconds REAL,
    user_persona    TEXT,
    screen_error    TEXT,      -- 筛选阶段的失败原因，非空表示该会话不可用
    screened_at     TEXT
);

CREATE TABLE IF NOT EXISTS candidates (
    candidate_id   TEXT PRIMARY KEY,   -- "<session_id>#<anchor_step>"
    session_id     TEXT NOT NULL,
    anchor_step    INTEGER NOT NULL,
    anchor_kind    TEXT,               -- pushback 类型或 revert
    anchor_text    TEXT,
    win_start      INTEGER,
    win_end        INTEGER,
    n_signals      INTEGER DEFAULT 0,
    signals        TEXT,               -- JSON 数组，见 signals.py
    n_segments     INTEGER DEFAULT 0,  -- span_split 预切的片段数
    digest_chars   INTEGER,
    -- 该候选命中了哪些线索通道（客观信号 / 用户重述 / 约束溯源）。
    -- 只作记录不作过滤，用于事后回答「若只按信号过滤会漏掉多少」。
    keep_reason    TEXT,
    status         TEXT DEFAULT 'pending',
    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
);
CREATE INDEX IF NOT EXISTS idx_cand_session ON candidates(session_id);
CREATE INDEX IF NOT EXISTS idx_cand_status  ON candidates(status);

CREATE TABLE IF NOT EXISTS judgments (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id   TEXT NOT NULL,
    judge          TEXT NOT NULL,      -- 判定者标识（opencode agent 名）
    phase          TEXT NOT NULL,      -- 'A' 廉价三分类 / 'B' 完整标注
    payload        TEXT NOT NULL,      -- 模型返回的原始 JSON
    valid          INTEGER,            -- 是否通过 validate_judgment.py
    invalid_reason TEXT,
    created_at     TEXT,
    UNIQUE (candidate_id, judge, phase),
    FOREIGN KEY (candidate_id) REFERENCES candidates(candidate_id)
);
CREATE INDEX IF NOT EXISTS idx_judg_cand ON judgments(candidate_id);

CREATE TABLE IF NOT EXISTS disagreements (
    candidate_id  TEXT NOT NULL,
    field         TEXT NOT NULL,       -- 分歧字段名
    values_json   TEXT NOT NULL,       -- {judge: value}
    resolved      INTEGER DEFAULT 0,
    resolution    TEXT,
    resolved_by   TEXT,
    resolved_at   TEXT,
    PRIMARY KEY (candidate_id, field)
);

-- 仲裁后的最终标注。唯一允许进统计的表。
CREATE TABLE IF NOT EXISTS annotations (
    candidate_id      TEXT PRIMARY KEY,
    session_id        TEXT NOT NULL,
    seg_start         INTEGER,          -- 冗余片段起止（真实 step_idx）
    seg_end           INTEGER,
    p_first           INTEGER,          -- 用户首次提出该要求的位置
    p_act             INTEGER,          -- 冗余行为发生的位置
    l1_valence        TEXT,             -- POS / NEG
    l2_attribution    TEXT,             -- AGENT / USER-* / CO-CONSTRUCTED / ENV
    l2_confidence     TEXT,
    is_redundant      TEXT,             -- 是 / 否 / 不确定
    l5_baseline       TEXT,             -- R-AVOID / R-EXPLORE / R-LUCKY / EFFECTIVE / UNDECIDABLE
    l6_output         TEXT,             -- WITH-OUTPUT / NO-OUTPUT
    l6_contested      TEXT,
    l7_direction      TEXT,             -- JSON 数组
    types             TEXT,             -- JSON 数组，代号见类型映射表
    type_evidence     TEXT,             -- JSON {类型: 证据步号}
    d1_recurrence     TEXT,             -- 反复程度
    d2_antecedent     TEXT,             -- 触发情况
    d3_interception   TEXT,             -- 本可被什么拦住
    collapse          TEXT,             -- COLLAPSE / NO-COLLAPSE
    collapse_cause    TEXT,
    novel_description TEXT,             -- 现有类型不适用时判定者的自述
    adjudicated_by    TEXT,
    adjudicated_at    TEXT,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
);
"""


def connect(path: str | None = None) -> sqlite3.Connection:
    p = os.path.abspath(path or DB_PATH)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    conn = sqlite3.connect(p, timeout=60)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")     # 并发写入时避免锁库
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(SCHEMA)
    return conn


def upsert_session(conn: sqlite3.Connection, row: dict) -> None:
    cols = ("session_id", "row_offset", "repo_id", "agent", "main_model",
            "all_models", "session_success", "turn_count", "prompt_count",
            "tool_call_count", "duration_seconds", "user_persona",
            "screen_error", "screened_at")
    vals = [json.dumps(row[c], ensure_ascii=False)
            if c == "all_models" and not isinstance(row.get(c), str)
            else row.get(c) for c in cols]
    conn.execute(
        f"INSERT INTO sessions ({','.join(cols)}) VALUES "
        f"({','.join('?' * len(cols))}) "
        f"ON CONFLICT(session_id) DO UPDATE SET "
        + ",".join(f"{c}=excluded.{c}" for c in cols[1:]),
        vals,
    )


def stats(conn: sqlite3.Connection) -> dict:
    def one(sql: str):
        return conn.execute(sql).fetchone()[0]

    return {
        "sessions": one("SELECT COUNT(*) FROM sessions"),
        "sessions_ok": one("SELECT COUNT(*) FROM sessions WHERE screen_error IS NULL"),
        "candidates": one("SELECT COUNT(*) FROM candidates"),
        "judgments": one("SELECT COUNT(*) FROM judgments"),
        "judgments_valid": one("SELECT COUNT(*) FROM judgments WHERE valid=1"),
        "disagreements_open": one(
            "SELECT COUNT(*) FROM disagreements WHERE resolved=0"),
        "annotations": one("SELECT COUNT(*) FROM annotations"),
    }


if __name__ == "__main__":
    c = connect()
    print(f"库位置: {os.path.abspath(DB_PATH)}")
    for k, v in stats(c).items():
        print(f"  {k:22} {v}")
