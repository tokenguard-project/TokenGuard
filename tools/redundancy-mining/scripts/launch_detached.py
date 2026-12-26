"""把长跑脚本起成完全脱离当前会话的进程，然后立刻返回。

为什么需要它：判定驱动要跑一到两个小时，而调用方的后台任务有超时上限，
到点会连同整棵进程树一起杀掉（实测 exit 144，agent 正判到一半）。
`nohup ... &` 挡不住这个——子进程仍在同一个进程组里，信号照样传到。

`start_new_session=True` 会让子进程 setsid 自立门户，从此与调用方的
进程组无关，超时或会话结束都影响不到它。

用法:
    python launch_detached.py <日志文件> <命令> [参数...]
"""

from __future__ import annotations

import os
import subprocess
import sys


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    log, cmd = sys.argv[1], sys.argv[2:]
    os.makedirs(os.path.dirname(os.path.abspath(log)), exist_ok=True)
    with open(log, "ab", buffering=0) as f, open(os.devnull, "rb") as devnull:
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT,
                             stdin=devnull, start_new_session=True)
    print(f"已脱离启动 pid={p.pid}｜日志 {os.path.abspath(log)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
