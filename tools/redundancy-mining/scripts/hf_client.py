"""SWE-chat 数据访问。

凭据只从 HF_TOKEN 环境变量读取，绝不写入仓库任何文件。

用法:
    export HF_TOKEN=hf_xxx
    python hf_client.py transcript <session_id>      # 打印原始 jsonl 到 stdout
    python hf_client.py rows <config> <offset> <n>   # 打印表行 JSON
    python hf_client.py filter <config> <where> <n>  # 按条件筛选
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

DATASET = "SALT-NLP/SWE-chat"
ROWS_API = "https://datasets-server.huggingface.co/rows"
FILTER_API = "https://datasets-server.huggingface.co/filter"
RESOLVE = f"https://huggingface.co/datasets/{DATASET}/resolve/main"

# 缓存必须落在外置盘：865 条 opus transcript 约 5GB，内置盘放不下。
# 可用 SWECHAT_CACHE 覆盖，但默认绝不指向用户主目录。
CACHE_DIR = os.environ.get(
    "SWECHAT_CACHE", "/Volumes/ExtendHD/Environment/swe-chat-cache"
)


class MissingToken(RuntimeError):
    pass


def _token() -> str:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        raise MissingToken(
            "未设置 HF_TOKEN 环境变量。SWE-chat 是 gated 数据集，需要 token。\n"
            "  export HF_TOKEN=hf_xxx\n"
            "凭据不写入仓库任何文件。"
        )
    return tok


def _get(url: str, retries: int = 5, backoff: float = 4.0,
         headers: dict | None = None) -> bytes:
    """GET，对 datasets-server 的 'index is loading' 自动重试。"""
    hdrs = {"Authorization": f"Bearer {_token()}"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs)
    last = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = resp.read()
            # datasets-server 用 200 返回 loading 错误，必须看 body
            if b'"error"' in body[:400] and b"index is loading" in body[:400]:
                last = "dataset index is loading"
                time.sleep(backoff * (attempt + 1))
                continue
            return body
        except urllib.error.HTTPError as exc:  # noqa: PERF203
            if exc.code in (429, 500, 502, 503, 504):
                last = f"HTTP {exc.code}"
                time.sleep(backoff * (attempt + 1))
                continue
            if exc.code in (401, 403):
                raise MissingToken(
                    f"HTTP {exc.code}: token 无效或未获得 {DATASET} 的访问授权。"
                    " 请在 HF 数据集页面签署同意书。"
                ) from exc
            raise
    raise RuntimeError(f"重试 {retries} 次仍失败: {last}\n{url}")


def fetch_transcript(session_id: str, use_cache: bool = True) -> str:
    """取完整原始 trace。这是判定冗余的唯一合法数据源。

    parquet 表的 tool_result 被截断到 10KB、thinking 被拍平，不可用于判定。
    """
    path = os.path.join(CACHE_DIR, f"{session_id}.jsonl")
    if use_cache and os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            return fh.read()

    body = _get(f"{RESOLVE}/transcripts/{urllib.parse.quote(session_id)}.jsonl")
    text = body.decode("utf-8", errors="replace")
    if text.lstrip().startswith("Access to dataset"):
        raise MissingToken(f"未获授权访问 {DATASET}")

    if use_cache:
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
    return text


HEAD_BYTES = 128 * 1024


def fetch_head(session_id: str, nbytes: int = HEAD_BYTES) -> str:
    """只取 transcript 的前 nbytes 字节（HTTP Range）。

    用途：判断该会话用的是哪个模型。模型名不在 sessions 表里（`agent` 只有
    产品名、`cli_version` 全空），只存在于 transcript 内部，但它在文件头部
    就会出现。实测平均文件 6MB，取 128KB 即可判定，省约 47 倍带宽。

    **不写缓存**——这是残缺内容，写进缓存会污染后续的完整解析。
    """
    body = _get(
        f"{RESOLVE}/transcripts/{urllib.parse.quote(session_id)}.jsonl",
        headers={"Range": f"bytes=0-{nbytes - 1}"},
    )
    return body.decode("utf-8", errors="replace")


MODEL_RE = re.compile(r'"model"\s*:\s*"([^"]{2,60})"')


def models_in_head(session_id: str, nbytes: int = HEAD_BYTES) -> list[str]:
    """该会话头部出现过的全部模型名，按首次出现排序。

    一条会话可能出现多个模型：主链一个，子 agent / 摘要常用更小的模型
    （实测 haiku 高频伴随 opus 出现）。取「主模型」时用第一个。
    """
    seen: list[str] = []
    for m in MODEL_RE.findall(fetch_head(session_id, nbytes)):
        if m not in seen:
            seen.append(m)
    return seen


def rows(config: str, offset: int = 0, length: int = 100) -> dict:
    url = (
        f"{ROWS_API}?dataset={urllib.parse.quote(DATASET)}"
        f"&config={config}&split=train&offset={offset}&length={length}"
    )
    return json.loads(_get(url))


def filter_rows(config: str, where: str, offset: int = 0, length: int = 100) -> dict:
    """where 形如: "prompt_pushback"='correction' """
    qs = urllib.parse.urlencode(
        {
            "dataset": DATASET,
            "config": config,
            "split": "train",
            "where": where,
            "offset": offset,
            "length": length,
        }
    )
    return json.loads(_get(f"{FILTER_API}?{qs}"))


def _main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    cmd = argv[1]
    if cmd == "transcript":
        sys.stdout.write(fetch_transcript(argv[2]))
    elif cmd == "rows":
        n = int(argv[4]) if len(argv) > 4 else 100
        print(json.dumps(rows(argv[2], int(argv[3]), n), ensure_ascii=False))
    elif cmd == "filter":
        n = int(argv[4]) if len(argv) > 4 else 100
        print(json.dumps(filter_rows(argv[2], argv[3], 0, n), ensure_ascii=False))
    else:
        print(f"未知命令: {cmd}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    try:
        sys.exit(_main(sys.argv))
    except MissingToken as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(3)
