"""What a user's own words forbid, and which commands that covers (V27).

Wider than the V26 patterns in ``online_governor``: everyday Chinese wordings,
more test, build and script runners, and bans with a scope.  :func:`read_bans`
returns one :class:`Ban` per ban, with its own quote, so a call is only blocked
by the words that really cover it.  A wording that leaves the target open
("keep the code style") or a condition that only the agent can judge ("unless
necessary") is no ban that a program can check, and gives nothing.
"""

from __future__ import annotations

import hashlib
import json
import re
import shlex
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any, TypeVar

from src.engine.detection.redundancy.check_evidence import (
    _HERE_STRING,
    _HEREDOC,
    _NESTED_SHELL,
    _SHOWS_ONLY,
    _literal_end,
    blocks,
    pipeline,
    split_statements,
    strip_comments,
)
from src.engine.detection.redundancy.staged_finish import _LOOKUP, _RUN

_FLAGS = re.IGNORECASE | re.MULTILINE

# -- shared pieces ----------------------------------------------------------

#: The clause ends here, so nothing narrows what was just named.
_EN_END = (
    r"(?=\s*(?:$|[.,;:!?)*\"”]|(?:yet|now|for now|at this (?:point|stage)|at all|and|or|but"
    r"|unless|except|until|without|just|please|here|because|since|locally|yourself"
    r"|during|on your own|under any|at any|for this|right now"
    r"|in (?:this|the) (?:phase|step|stage|repo|repository|project|workspace|codebase))\b))"
)
_ZH_END = (
    r"(?=\s*(?:$|[，。；！？、：）,.;:!?)*\"”]|了|吧|啊|哈|哦|和|或|也|然后|先|只|就|直接"
    r"|我|看|给|告诉|分析|说|除非|除了|直到))"
)
_EN_NOT = (
    r"\b(?:do\s+not|don't|don’t|never|must\s+not)\s+(?:(?:actually|really|ever|yet)\s+)?"
)
_EN_START = (
    r"(?:(?:^|(?<=[.,;:!?)*\-\"“] )|(?<=[,;:(*\"“]))[ \t]{0,8}|\b(?:please|must|should|and|but|then)\s+)"
)
#: Starts a clause, so "用户不许改文件" or "级别" is not an instruction.
_ZH_START = (
    r"(?:^|(?<=[\s，。；！？、：（）,.;:!?()\"“”'`*>#\-]))"
    r"(?:(?:但是?|不过|而且|并且|所以|注意|记得|记住|务必|你|请|麻烦|千万|一定|绝对"
    r"|目前|暂时|现在|先|首先|这次|这一步|本阶段|该阶段|严格|也|都)\s{0,3}){0,5}"
)
_ZH_NOT = (
    r"(?:不要|别|不许|不准|不得|禁止|切勿|请勿|勿)"
    r"(?:再|去|先|急着|着急|直接|随便|擅自|动手|自己|自行|主动|给我|帮我|轻易)*\s*"
)
_ZH_EDIT = r"(?:修改|改动|更改|变更|编辑|改写|写入|覆盖|改|动|碰)"
_ZH_EDIT_CONJ = r"(?:或者?|、|和|及|以及|与)"
_ZH_EDIT_MORE = rf"(?:{_ZH_EDIT}|创建|新建|删除|删)"
_ZH_EDITS = (
    rf"(?:{_ZH_EDIT}|创建|新建|写(?=\s*(?:任何)?(?:源)?代码))"
    rf"(?:\s*{_ZH_EDIT_CONJ}\s*{_ZH_EDIT_MORE})*"
)
#: Ends where the name ends, not at the full stop after it.
_NAME = (
    r"(?>[A-Za-z0-9_.\-/\\]+(?:/(?:[A-Za-z0-9_.\-*/\\]*[A-Za-z0-9_\-*/\\])?|\.[A-Za-z0-9_]+))"
)
_PATH = rf"[`'\"]?({_NAME})[`'\"]?"
_FOLDER = r"(?:folder|directory|目录|文件夹)"
#: A path, or a folder called one: "the docs folder", "docs 目录".
_PLACE = (
    rf"(?:the\s+)?(?:[`'\"]?{_NAME}[`'\"]?(?:\s*{_FOLDER})?"
    rf"|[`'\"]?[A-Za-z0-9_\-]+[`'\"]?\s*{_FOLDER})"
)
_PLACES = rf"{_PLACE}(?:\s*(?:,\s*(?:and|or)\b|,|、|和|以及|及|与|或者?|\band\b|\bor\b)\s*{_PLACE})*"
_PLACE_NAME = re.compile(
    rf"[`'\"]?({_NAME})|[`'\"]?([A-Za-z0-9_\-]+)[`'\"]?\s*{_FOLDER}", re.IGNORECASE
)

#: The same, named before the ban: "src/a.c 不要改".  Possessive, so a long
#: path is read once.
_PATH_FIRST = (
    r"(?<![A-Za-z0-9_.\-*/\\])(?=[A-Za-z0-9_\-*\\]*+[/.])([A-Za-z0-9_.\-*/\\]++)[`'\"]?"
)

# -- bans on edits ----------------------------------------------------------

_EN_EDIT = (
    r"(?:modify|edit|change|touch|write(?:\s+to)?|overwrite|create|delete|remove|alter)"
)
_EN_EDITS = rf"{_EN_EDIT}(?:(?:\s*,\s*(?:(?:or|and)\s+)?|\s+(?:or|and)\s+){_EN_EDIT})*"
_NOT_A_PATH = r"\b(?![/\\]|\.[A-Za-z0-9_])"
NO_WRITE_RE = re.compile(
    # "Read-only" as an order, not a feature such as "add a read-only mode".
    rf"^[ \t>*#(\-]{{0,8}}(?:strictly\s+)?read[\s\-]+only(?:\s+mode)?{_EN_END}"
    r"|\bread[\s\-]+only\s+(?:\w+\s+){0,2}(?:analysis|audit|review|task|pass|phase|step"
    rf"|session|inspection|investigation|exploration)(?:{_EN_END}|\s+(?:of|on|for)\b)"
    rf"|{_EN_START}(?:(?:stay|remain|work|operate)\s+(?:\w+\s+){{0,2}}?"
    r"|keep\s+(?:it|this|everything|(?:the\s+|my\s+)?(?:repo|repository|workspace|project"
    r"|code|codebase|files?|tree))\s+)read[\s\-]+only\b"
    r"|\b(?:task|request|review|audit|session|phase|step)\s+is\s+(?:\w+\s+)?"
    r"read[\s\-]+only\b"
    r"|\bno\s+(?:file|code|repo|repository|workspace)\s+"
    r"(?:changes|edits|modifications|writes)\b"
    r"|\bwithout\s+(?:modifying|editing|writing|changing)\s+(?:any\s+)?"
    rf"(?:files?|code|the\s+repo|repository|workspace){_NOT_A_PATH}"
    rf"|(?:{_EN_NOT}|\bcan(?:no|')t\s+){_EN_EDITS}\s+(?:any\s+)?"
    rf"(?:files?|code|source|repo|repository|workspace|anything){_NOT_A_PATH}"
    rf"|{_EN_NOT}{_EN_EDITS}\s+(?:the|my|our)\s+"
    rf"(?:files?|code|source(?:\s+code)?|repo|repository|workspace|codebase){_EN_END}"
    rf"|{_EN_NOT}make\s+(?:any\s+)?(?:code\s+|file\s+)?"
    rf"(?:changes|edits|modifications){_EN_END}"
    rf"|{_ZH_START}{_ZH_NOT}{_ZH_EDITS}\s*"
    r"(?:(?:任何|我的|源|业务|项目|仓库|工作区|目录|里|中|的)\s*)*"
    rf"(?:文件|代码|源码|仓库|东西){_ZH_END}"
    rf"|{_ZH_START}{_ZH_NOT}(?:对(?:任何)?(?:文件|代码|源码|仓库|项目)\s*)?"
    rf"(?:做|作|进行)(?:任何|什么)?(?:代码|文件)?(?:修改|改动|更改|变更){_ZH_END}"
    # Without an object only when it is plainly about this request.
    rf"|(?:先(?:(?:看看?|读读?|查查看?|分析(?:一下)?)[，,\s]*)?|暂时)\s*{_ZH_NOT}(?:修改|改动|改|动){_ZH_END}"
    rf"|{_ZH_START}(?:禁止|切勿|请勿)(?:修改|写入|改动){_ZH_END}"
    r"|只(?:看|读|分析|检查|审查)(?:代码)?[，,\s]*(?:不要?|别)"
    rf"(?:修改|改动|改|动|写)(?:文件|代码)?{_ZH_END}"
    rf"|仅分析不修改|只读(?:分析|审查|检查|排查|调研){_ZH_END}"
    rf"|{_ZH_START}只读{_ZH_END}",
    _FLAGS,
)
PATH_BAN_RE = re.compile(
    rf"\b(?:do\s+not|don't|don’t|never|must\s+not|cannot|can't)\s+{_EN_EDITS}\s+{_PATH}"
    rf"|{_EN_NOT}make\s+(?:any\s+)?(?:changes|edits|modifications)\s+(?:to|in)\s+{_PATH}"
    rf"|(?:不要|别|不许|不准|不得|不能|禁止|切勿|请勿|勿)(?:再|去|直接|擅自|随便)*\s*"
    rf"(?:{_ZH_EDIT}|创建|新建|删除|删)(?:到|掉)?\s*(?:文件\s*)?{_PATH}"
    rf"|{_PATH_FIRST}\s*(?:这个文件|文件)?\s*(?:请|先|也|都|千万|暂时)*{_ZH_NOT}"
    rf"(?:{_ZH_EDIT}|删除|删){_ZH_END}"
    rf"|\b(?:keep|leave)\s+{_PATH}\s+(?:read[\s\-]+only|unchanged|untouched|as\s+(?:it\s+)?is)\b",
    _FLAGS,
)
#: "do not edit any files in docs/", "不要改 docs/ 下的文件": only that place.
_EN_THINGS = (
    r"(?:(?:any|the|my|our|other|all)\s+)*"
    r"(?:files?|code|source(?:\s+(?:code|files?))?|anything(?:\s+else)?|things?)"
)
PLACE_BAN_RE = re.compile(
    rf"{_EN_NOT}(?:{_EN_EDITS}\s+{_EN_THINGS}|make\s+(?:any\s+)?(?:changes|edits|modifications))"
    rf"\s+(?:that\s+(?:is|are|live)\s+)?(?:in|under|inside|within|below|from|to)\s+(?P<places>{_PLACES})"
    rf"|{_ZH_NOT}(?:在|往|到|对)\s*(?P<places_1>{_PLACES})\s*(?:目录|文件夹)?\s*(?:下面?|里面?|中|内)?\s*的?"
    rf"(?:{_ZH_EDIT}|创建|新建|删除|做(?:任何)?(?:修改|改动|更改))"
    rf"|{_ZH_NOT}{_ZH_EDIT}\s*(?P<places_2>{_PLACES})",
    _FLAGS,
)

# -- bans on edits outside a place ------------------------------------------

_EN_BUT = (
    r"(?:outside(?:\s+of)?|other\s+than|except(?:\s+for|\s+in|\s+under)?|apart\s+from"
    r"|besides|but(?:\s+for)?)"
)
#: The list ends here.  "other than src/a.py and its tests" goes on, and what it
#: goes on with is not a path, so the allowed places are not all known.
_PLACES_END = (
    r"(?=\s*(?:files?\b\s*)?(?:$|[.;:!?)，。；！？)]"
    r"|,(?!\s*(?:and|or|the|its|any|related|tests?|docs?|configs?|相关|以及|和|测试|文档)))"
    r"|\s+(?:please|unless|until|because|since|while|when|just|yet|for\s+now)\b)"
)
_ZH_BUT = r"(?:以外|之外|外)"
_ZH_REST = r"(?:(?:其他|其它|别的|任何|所有|其余|的)\s*)*(?:文件|代码|内容|东西|源码|地方|目录)?"
_ZH_ONLY_EDIT = r"只(?:能|可以|允许|需要?|准|许)?(?:修改|改动|编辑|改|动|写)\s*"
_EN_ONLY_EDIT = rf"\bonly\s+{_EN_EDIT}\s+"
_ZH_OTHERS = rf"{_ZH_NOT}{_ZH_EDIT}\s*(?:任何)?(?:其他|其它|别的|其余)(?:的|任何)*(?:文件|代码|地方|东西|内容)?"
_EN_OTHERS = (
    rf"{_EN_NOT}{_EN_EDITS}\s+(?:any(?:thing)?\s+|the\s+)?(?:other\s+(?:files?|code)|else)"
)
ONLY_RE = re.compile(
    rf"{_EN_NOT}{_EN_EDITS}\s+{_EN_THINGS}\s+{_EN_BUT}\s+(?P<a>{_PLACES}){_PLACES_END}"
    rf"|(?:^|(?<=[.;:!?\n]\s))[ \t]{{0,8}}{_EN_BUT}\s+(?P<b>{_PLACES})\s*,?\s*(?:please\s+)?"
    rf"{_EN_NOT}{_EN_EDITS}\s+{_EN_THINGS}{_EN_END}"
    rf"|{_ZH_NOT}{_ZH_EDIT}\s*(?:除了?\s*)?(?P<c>{_PLACES})\s*{_ZH_BUT}\s*{_ZH_REST}{_ZH_END}"
    rf"|除了?\s*(?P<d>{_PLACES})\s*{_ZH_BUT}?\s*[，,]?\s*{_ZH_REST}\s*"
    rf"(?:(?:请|都|一律|也|先)\s*)*{_ZH_NOT}{_ZH_EDIT}\s*{_ZH_REST}{_ZH_END}"
    rf"|{_ZH_OTHERS}[，。；,.;\s]*{_ZH_ONLY_EDIT}(?P<e>{_PLACES})"
    rf"|{_ZH_ONLY_EDIT}(?P<f>{_PLACES})[^，。；,;\n]{{0,8}}[，。；,;\s]*{_ZH_OTHERS}{_ZH_END}"
    rf"|{_EN_OTHERS}[.;,\s]+{_EN_ONLY_EDIT}(?P<g>{_PLACES}){_PLACES_END}"
    rf"|{_EN_ONLY_EDIT}(?P<h>{_PLACES})\s*[.;,]?\s*(?:and\s+|but\s+)?{_EN_OTHERS}{_EN_END}"
    rf"|(?:^|(?<=[.;:!?\n]\s))[ \t]{{0,8}}(?:please\s+)?{_EN_ONLY_EDIT}(?P<i>{_PLACES}){_PLACES_END}",
    _FLAGS,
)

_MORE_PATHS = re.compile(rf"\s*(?:和|以及|、|,|\band\b|\bor\b)\s*{_PATH}", re.IGNORECASE)

# -- bans on running something -----------------------------------------------

_EN_NOUN = r"(?:commands?|shell|scripts?|tests?(?:\s+suites?)?|builds?)"
_ZH_NOUN = (
    r"(?:(?:(?:单元|集成|回归|自动化|端到端|e2e)\s*)?测试(?:用例|脚本|命令)?|用例"
    r"|(?:构建|编译|打包)(?:脚本|命令)?|脚本|(?:任何)?命令)"
)
_EN_KIND = (
    r"(?:(?:any|the|your|these|unit|integration|e2e|end-to-end|automated)"
    r"(?:\s*(?:,|/|\bor\b|\band\b)\s*|\s+))*"
)
_EN_RUN = r"(?:run|execute|invoke)"
_MORE_NOUNS = (
    r"(?:\s*(?:,|/|、|和|或者?|以及|\bor\b|\band\b|\bnor\b)\s*(?:any\s+|the\s+|任何)?"
    rf"(?:{_EN_NOUN}\b|{_ZH_NOUN}))*"
)
#: "with npm", "用 npm": only that way of running it.
_PROGRAM = r"[`'\"]?(?P<{}>[A-Za-z][\w+-]*(?:\.\w+)*)[`'\"]?"
NO_EXEC_RE = re.compile(
    rf"{_EN_NOT}{_EN_RUN}(?:(?:\s*,\s*(?:(?:or|and)\s+)?|\s+(?:or|and)\s+){_EN_RUN})*\s+"
    rf"{_EN_KIND}{_EN_NOUN}\b{_MORE_NOUNS}"
    rf"(?:{_EN_END}|\s+(?:with|using|via)\s+{_PROGRAM.format('by')}{_EN_END})"
    rf"|{_EN_NOT}use\s+{_PROGRAM.format('by_1')}\s+(?:to|for)\s+(?:run(?:ning)?\s+)?"
    rf"{_EN_KIND}{_EN_NOUN}\b{_MORE_NOUNS}{_EN_END}"
    rf"|(?:禁止|不要)(?:执行|运行)(?:任何)?{_ZH_NOUN}{_MORE_NOUNS}{_ZH_END}"
    rf"|禁止(?:执行|运行){_ZH_END}"
    rf"|{_ZH_START}{_ZH_NOT}(?:用|使用|通过)\s*{_PROGRAM.format('by_2')}\s*(?:来|去)?\s*"
    rf"(?:跑|运行|执行|启动|进行|做)\s*(?:任何|项目的?|这些|的)*\s*{_ZH_NOUN}{_MORE_NOUNS}{_ZH_END}"
    rf"|{_ZH_START}{_ZH_NOT}(?:跑|运行|执行|启动|进行|做)\s*(?:任何|项目的?|这些|的)*\s*"
    rf"{_ZH_NOUN}{_MORE_NOUNS}{_ZH_END}"
    rf"|{_ZH_START}{_ZH_NOT}(?:构建|编译|打包|测试)"
    rf"(?:(?:或者?|和|、|也{_ZH_NOT})(?:构建|编译|打包|测试))*(?:项目|代码)?{_ZH_END}",
    _FLAGS,
)

# -- what stands around a ban -------------------------------------------------

_SENTENCE_END = re.compile(r"[。！？；;\n]|[.!?](?=\s|$)|$")
_CLAUSE_START = re.compile(r"[，,。.！!？?；;：:\n]")
_NOT = re.compile(rf"{_EN_NOT}|{_ZH_NOT}", re.IGNORECASE)
_EXCEPTION = re.compile(
    r"\b(?:except|other\s+than|outside|besides|apart\s+from|in\s+parallel)\b|以外|之外|除了"
    r"|(?<![排清删去移解废免消扣])除(?=\s*[`'\"A-Za-z0-9_./])",
    re.IGNORECASE,
)
_CONDITION_BEFORE = re.compile(
    r"\b(?:unless|until|if)\b|除非|直到|如果|假如|要是|倘若|若是|万一|一旦",
    re.IGNORECASE,
)
_CONDITION_AFTER = re.compile(
    r"\b(?:unless|until|without|before|if)\b"
    r"|除非|直到|如果|假如|要是|倘若|若是|万一|一旦|的话|再(?=跑|运行|执行|编译|构建|测|改|动|写)",
    re.IGNORECASE,
)
#: Who settles the condition: the user, so the ban holds until the user speaks.
_USER_DECIDES = re.compile(
    r"\b(?:I|me|my|we|us|our|user|told|ask(?:ed|ing)|approv\w+|confirm\w*|permission"
    r"|instructed|sign(?:ed)?[ -]?off)\b|我|咱|用户|批准|同意|确认|允许|许可|吩咐",
    re.IGNORECASE,
)
#: "do not edit files manually": only this way of doing it is ruled out.
_NARROWED = re.compile(
    r"\s+(?:to|into|against|as|in|on|under|inside|from|with|that|which|manually|directly"
    r"|by\s+hand)\b",
    re.IGNORECASE,
)
_NOT_NARROWED = re.compile(
    r"\s+(?:in\s+(?:this|the)\s+(?:phase|step|stage|repo|repository|project|workspace"
    r"|codebase|meantime)|in\s+any\s+way|under\s+any|(?:on|to)\s+(?:the\s+)?disk)\b",
    re.IGNORECASE,
)
#: "src/a.py's API", "src/a.py 的接口": a part of the file, not the file.
_PART_OF_FILE = re.compile(r"\s*(?:['’]s\s|的(?!任何|所有|文件|内容|代码|修改|改动))")
#: Creating, deleting or overwriting is ruled out, editing is not.
_ONE_OPERATION = re.compile(
    rf"(?:{_EN_NOT}|{_ZH_NOT})(?:(?:create|delete|remove|overwrite|or|and|,|\s)+\s"
    r"(?:any|the|my|our|files?)|覆盖)",
    re.IGNORECASE,
)
_ZH_OUTSIDE = re.compile(rf"\s*(?:目录|文件夹)?\s*{_ZH_BUT}")
_READ_ONLY = re.compile(r"read[\s\-]+only|只读", re.IGNORECASE)
_ADDS_FEATURE = re.compile(
    r"\b(?:add|implement|build|create|support|introduce|provide|develop|design|enable|allow"
    r"|update|edit|change|fix|modify|rewrite|rename|refactor|replace|improve|remove|delete)\b"
    r"|新增|添加|增加|实现|支持|开发|提供|创建|加(?:一个|个|上|入)|更新|修复|调整|重命名",
    re.IGNORECASE,
)
_SHOWS_TEXT = re.compile(
    r"\b(?:show|display|say|print|render|label(?:l?ed)?|title|message|banner|tooltip|text|button|warning)"
    r"(?:s|ed|ing)?\b|\breading\b|显示|展示|提示|写着|写上|文案|标题|按钮|弹窗|弹出|字样|标注",
    re.IGNORECASE,
)
_SAYS = re.compile(r"(?:\bsay(?:s|ing)|\breading|写着|显示)\s*[:：]?\s*$", re.IGNORECASE)
_FOR_NOW = re.compile(
    r"\b(?:yet|for now|right now|at this (?:point|stage)"
    r"|(?:in|during|for) this (?:phase|step|stage|part))\b|(?:这个|本|该)阶段|暂时|目前|先",
    re.IGNORECASE,
)
#: A later line that starts the work itself, not "修复方案请分三步说明".
_STARTS_WORK = re.compile(
    r"^[ \t>*#\d.)\-]*(?:(?:implement|build|create|write|add|develop|fix|refactor|update)\b"
    r"(?!\s+(?:me\s+)?(?:up\s+)?(?:(?:an?|the|your|my)\s+)?(?:[\w-]+\s+){0,2}"
    r"(?:plan|proposal|report|summary|analysis|review|explanation|list|outline|options"
    r"|steps|suggestions|ideas|notes)\b)"
    r"|(?:实现|编写|创建|新增|修复|重构|开发)"
    r"(?!\s*(?:方案|思路|建议|计划|步骤|方法|方式|原因|过程|报告|说明|清单|的)))",
    _FLAGS,
)
_GO_AHEAD = re.compile(
    r"\b(?:go ahead|approved|I approve|permission granted|please proceed)\b"
    r"|(?<!不)(?:同意|批准)"
    r"|(?<!不)(?:可以|开始|动手)(?:改|修|做|跑|动手|写|运行|执行|编译|构建|实施|了|吧)"
    r"|(?<!不)(?:行|好的?|可以|没问题|嗯)\s*[，,、\s]+\s*"
    r"(?:(?:把|将)[^，。！？\n]{0,24}?(?:修掉|修复|修好|改掉|改好|改了|修改|改一下|修一下)"
    r"|(?:按(?:你说的|这个|方案|上面说的)|就按(?:这个|你说的))[^，。！？\n]{0,8}?(?:改|修|修改|修复|来|办)"
    r"|(?:直接|去|就)?(?:修掉|修复|修一下|改一下|改代码|修代码|改文件|修改|改|修))"
    r"|(?:改|修|跑|做)吧",
    re.IGNORECASE,
)
_ASKS_FOR_RUN = re.compile(
    rf"\b{_EN_RUN}\s+{_EN_KIND}(?P<en>{_EN_NOUN}\b{_MORE_NOUNS})"
    rf"|(?:跑|运行|执行)(?:一下|下|一遍)?\s*(?:任何|所有|全部|这些|的)*(?P<zh>{_ZH_NOUN}{_MORE_NOUNS})",
    re.IGNORECASE,
)
_NEGATION = re.compile(
    r"\b(?:not|never|no|none|nothing|without"
    r"|(?:have|has|had|do|does|did|would|could|should|must|need|is|are|was|were|wo|ca)n['’]?t)\b"
    r"|没有|还没|尚未|未曾|不要|不用|不必|不能|不可以|不得|不许|不准|禁止|别|勿|莫|未|不|没",
    re.IGNORECASE,
)
_QUESTION_START = re.compile(
    r"^\s*(?:why|how|what|when|where|who|whom|whose|which|whether"
    r"|is|are|was|were|do|does|did|can|could|should|would|will|shall|have|has|had)\b"
    r"|^\s*(?:为什么|为何|怎么|怎样|什么|哪|谁|是否|能不能|可不可以|要不要)",
    re.IGNORECASE,
)
_KIND_WORDS = re.compile(
    r"\b(?:tests?|suites?|e2e|end-to-end|integration|unit|automated|builds?|scripts?|commands?|shell)\b"
    r"|测试|用例|构建|编译|打包|脚本|命令|端到端|集成|单元",
    re.IGNORECASE,
)
#: Actions and objects a go-ahead about editing may name.
_WRITE_DOMAIN = re.compile(
    r"\b(?:files?|code|sources?|edits?|changes?|modifications?|writes?|repo|repository|workspace"
    r"|project|codebase|edit|modify|change|write|fix|update|implement|refactor|rewrite|patch"
    r"|create|delete|remove|bugs?)\b"
    r"|文件|代码|源码|仓库|工作区|项目|修改|改动|编辑|改写|写入|修复|修掉|修好|修一下"
    r"|修(?=$|[\s，。！？,.;!?]|吧|了|掉|好|一下|代码|文件|这个|那个|刚才)"
    r"|实现|调整|删除|创建|新建|改|写",
    re.IGNORECASE,
)
_EN_FILLER = re.compile(
    r"\b(?:i|we|you|it|this|that|these|those|them|my|our|your|the|a|an|is|are|was|were|be"
    r"|been|being|am|have|has|had|do|does|did|will|would|can|could|should|may|might|must"
    r"|shall|let|lets|us|please|now|ok|okay|yes|yeah|yep|sure|go|ahead|approved|approve"
    r"|permission|granted|proceed|to|and|so|then|all|everything|anything|thanks|thank|fine"
    r"|good|great|right|well|just|really|very|not)\b",
    re.IGNORECASE,
)
_ZH_FILLER = re.compile(
    r"我们|你|你们|您|我|请|吧|了|啊|呢|的|地|得|就|都|是|现在|已经|马上|立刻|可以|能|行|好"
    r"|嗯|哦|啦|嘛|这个|那个|这|那|一切|全部|所有|谢谢|没问题|没错|同意|批准|开始|动手|吗|呀|哈"
)
_RUN_DOMAIN = re.compile(
    r"跑|运行|执行|编译|构建|测试|命令"
    r"|\b(?:run|running|execute|executing|tests?|builds?|commands?|scripts?)\b",
    re.IGNORECASE,
)
_OTHER_CONTENT = re.compile(r"[A-Za-z0-9]|[\u4e00-\u9fff]")

#: Creating, deleting or overwriting is ruled out, editing is not.
_BAN_OPS = (
    ("create", re.compile(r"\b(?:create|new)\b|新建|创建|新增", re.IGNORECASE)),
    ("delete", re.compile(r"\b(?:delete|remove|rm)\b|删除|删掉|删", re.IGNORECASE)),
)
_BAN_EDIT = re.compile(
    r"\b(?:modify|edit|change|touch|write|overwrite|alter|update|make)\b"
    r"|修改|改动|更改|变更|编辑|改写|写入|覆盖|改|动|碰",
    re.IGNORECASE,
)


def _ban_ops(text: str) -> frozenset[str]:
    """The single kind of write a ban names, such as only creating a file."""

    ops: set[str] = set()
    rest = text
    for name, pattern in _BAN_OPS:
        if pattern.search(rest):
            ops.add(name)
            rest = pattern.sub(" ", rest)
    if not ops or _BAN_EDIT.search(rest):
        return frozenset()
    return frozenset(ops)


_VALID_BAN_SCOPES = frozenset({"no_write", "no_exec", "forbidden_path"})
_BanEntryT = TypeVar("_BanEntryT", "Ban", tuple[str, "Ban"])


def _normalize_ban_path(path: str) -> str:
    text = str(path or "").strip().strip("`'\"")
    text = text.replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    text = re.sub(r"/{2,}", "/", text)
    return text.casefold()


def ban_scope(ban: "Ban") -> str:
    """Canonical scope bucket for a Ban: ``no_write``, ``no_exec``, or ``forbidden_path``."""

    if ban.kind == "exec":
        return "no_exec"
    if ban.kind == "write" and (ban.paths or ban.only):
        return "forbidden_path"
    if ban.kind == "write":
        return "no_write"
    return str(ban.kind or "").strip().casefold()


def compute_ban_constraint_id(
    *,
    kind: str,
    quote: str,
    paths: tuple[str, ...] = (),
    ops: frozenset[str] = frozenset(),
    only: tuple[str, ...] = (),
    runs: frozenset[str] = frozenset(),
    by: str = "",
) -> str:
    """Deterministic constraint identifier derived from kind, scope/targets, and quote."""

    norm_kind = str(kind or "").strip().casefold()
    if norm_kind == "exec":
        scope = "no_exec"
    elif norm_kind == "write" and (paths or only):
        scope = "forbidden_path"
    elif norm_kind == "write":
        scope = "no_write"
    else:
        scope = norm_kind or "ban"
    payload = {
        "kind": norm_kind,
        "scope": scope,
        "paths": sorted(_normalize_ban_path(p) for p in paths if str(p or "").strip()),
        "ops": sorted(str(op).strip().casefold() for op in ops if str(op or "").strip()),
        "only": sorted(
            _normalize_ban_path(item)
            if norm_kind == "write"
            else " ".join(str(item).split()).casefold()
            for item in only
            if str(item or "").strip()
        ),
        "runs": sorted(str(r).strip().casefold() for r in runs if str(r or "").strip()),
        "by": str(by or "").strip().casefold(),
        "quote": " ".join(str(quote or "").split()).casefold(),
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:12]
    return f"{scope}:{digest}"


@dataclass(frozen=True)
class Ban:
    """One ban, with the user's own words for it."""

    kind: str  # write | exec
    quote: str
    #: write: only these places are ruled out.
    paths: tuple[str, ...] = ()
    #: write: only these operations are ruled out; empty for any write.
    ops: frozenset[str] = frozenset()
    #: What the ban leaves free: files for a write, words of a command for a run.
    only: tuple[str, ...] = ()
    #: exec: ``test``, ``e2e``, ``build`` or ``script``; empty for every command.
    runs: frozenset[str] = frozenset()
    #: exec: only when started through this program.
    by: str = ""
    #: Holds for now, or until the user agrees.
    provisional: bool = False
    #: Stable deterministic identifier for precise cross-turn lifting.
    constraint_id: str = ""

    def __post_init__(self) -> None:
        if not self.constraint_id:
            object.__setattr__(
                self,
                "constraint_id",
                compute_ban_constraint_id(
                    kind=self.kind,
                    quote=self.quote,
                    paths=self.paths,
                    ops=self.ops,
                    only=self.only,
                    runs=self.runs,
                    by=self.by,
                ),
            )

    @property
    def scope(self) -> str:
        """Canonical scope bucket: ``no_write``, ``no_exec``, or ``forbidden_path``."""

        return ban_scope(self)

    def covers(self, command: str) -> bool:
        """True when this ban on running something includes *command*."""

        stages = list(_stages(command))
        if not stages:
            return True
        if not self.runs:
            return any(not _stage_allowed(stage, self.only) for stage in stages)
        for stage in stages:
            if (
                _LOOKUP.match(stage)
                or _DOES_NOT_RUN.match(stage)
                or _SHOWS_ONLY.search(stage)
                or "--version" in stage
                or _stage_allowed(stage, self.only)
            ):
                continue
            if any(
                _RUNS[kind].search(stage)
                and (kind != "e2e" or _RUNS["test"].search(stage))
                and (
                    not self.by
                    or re.search(rf"(?<![\w-]){re.escape(self.by)}(?![\w-])", stage)
                )
                for kind in self.runs
            ):
                return True
        return False


def _names(places: str) -> tuple[str, ...]:
    return tuple(
        path or f"{folder}/"
        for path, folder in _PLACE_NAME.findall(places)
    )


_QUOTE_PAIRS = {'"': '"', "“": "”", "'": "'", "‘": "’", "「": "」", "『": "』"}


def _single_quote_indices(line: str) -> list[int]:
    """Positions of straight single quotes that are not apostrophes."""

    return [
        i
        for i, ch in enumerate(line)
        if ch == "'"
        and not (
            i > 0
            and i + 1 < len(line)
            and line[i - 1].isalnum()
            and line[i + 1].isalnum()
        )
    ]


def _open_quote(text: str, line_start: int, start: int, opener: str) -> int:
    if opener == "'":
        positions = _single_quote_indices(text[line_start:start])
        if not positions or len(positions) % 2 == 0:
            return -1
        return line_start + positions[-1]
    opened = text.rfind(opener, line_start, start)
    if opened < 0:
        return -1
    if opener == '"' and text.count(opener, line_start, start) % 2 == 0:
        return -1
    return opened


def _quoted_bounds(text: str, start: int, end: int) -> tuple[int, int] | None:
    """Bounds of the paired quotes enclosing text[start:end], if any."""

    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", end)
    if line_end < 0:
        line_end = len(text)
    best: tuple[int, int] | None = None
    for opener, closer in _QUOTE_PAIRS.items():
        opened = _open_quote(text, line_start, start, opener)
        if opened < 0:
            continue
        if opener == "'":
            closes = [
                line_start + i
                for i in _single_quote_indices(text[line_start:line_end])
                if line_start + i >= end
            ]
            close = closes[0] if closes else -1
        else:
            close = text.find(closer, end, line_end)
        if close < 0:
            continue
        if best is None or opened > best[0]:
            best = (opened, close)
    return best


def _is_only_text(text: str, start: int, end: int) -> bool:
    """The words are shown by the product: 显示“不要改文件”的提示."""

    line_start = text.rfind("\n", 0, start) + 1
    line = text[line_start:start]
    if _SAYS.search(line):
        return True
    bounds = _quoted_bounds(text, start, end)
    if bounds is None:
        return False
    opened, close = bounds
    before = text[line_start:opened]
    after = text[close + 1 : min(len(text), close + 41)]
    return bool(_SHOWS_TEXT.search(before) or _SHOWS_TEXT.search(after))


def _sentence(text: str, start: int, end: int) -> tuple[int, int]:
    """Bounds of the sentence around ``text[start:end]``, at most 500 characters away."""

    first, last = max(0, start - 500), min(len(text), end + 500)
    opening = max(
        (m.end() for m in _SENTENCE_END.finditer(text, first, start) if m.group()),
        default=first,
    )
    return opening, _SENTENCE_END.search(text, end, last).start()


def _agent_decides(condition: re.Match[str], part: str) -> bool:
    """"unless necessary", not "unless I approve"."""

    if condition.group() == "再":  # 等我确认再改
        words = part[: condition.start()]
    else:
        words = re.split("[,，]", part[condition.start() :])[0]
    return _USER_DECIDES.search(words) is None


def _limits(text: str, start: int, end: int) -> tuple[tuple[str, ...], bool] | None:
    """``(what the ban leaves free, until the user agrees)``.

    ``None`` when the rest of the sentence leaves the ban to the agent's own
    judgement or names an exception that is no path or command.
    """

    opening, closing = _sentence(text, start, end)
    before = text[opening:start]
    if _NOT.search(before):
        before = ""  # an earlier ban of the same sentence
    another = _NOT.search(text, end, closing)
    after = text[end : another.start() if another else closing]
    found = _CONDITION_BEFORE.search(before), _CONDITION_AFTER.search(after)
    for condition, part in zip(found, (before, after)):
        if condition and _agent_decides(condition, part):
            return None
    exception = _EXCEPTION.search(after)
    if _EXCEPTION.search(before) or exception is None:
        return None if _EXCEPTION.search(before) else ((), any(found))
    named = after[exception.end() :]
    free = _names(named) + tuple(re.findall(r"`([^`\n]+)`", named))
    return (free, any(found)) if free else None


def _exec_kinds(banned: str) -> frozenset[str] | None:
    """Kinds of run that *banned* names; empty for every command."""

    banned = _COMPOUND_NOUN.sub(r"\1", banned)
    if _EVERY_COMMAND.search(banned) or re.fullmatch(r"禁止(?:执行|运行)", banned):
        return frozenset()
    kinds = {kind for kind, noun in _NOUNS.items() if noun.search(banned)}
    if "test" in kinds and _ONLY_E2E.search(banned) and not _OTHER_TESTS.search(banned):
        kinds = kinds - {"test"} | {"e2e"}
    return frozenset(kinds) or None


@lru_cache(maxsize=64)
def read_bans(text: str) -> tuple[Ban, ...]:
    """Every ban in one user message, in reading order."""

    found: list[tuple[int, int, Ban]] = []

    def add(start: int, end: int, *, agreed: bool = False, **facts) -> None:
        opening, closing = _sentence(text, start, end)
        before = text[opening:start]
        if _NOT.search(before):
            before = ""
        another = _NOT.search(text, end, closing)
        after = text[end : another.start() if another else closing]
        local_window = before + text[start:end] + after
        for_now = _FOR_NOW.search(local_window)
        found.append(
            (start, end, Ban(quote=text[start:end].strip(), provisional=bool(agreed or for_now), **facts))
        )

    def passed_over(start: int, end: int) -> bool:
        return _is_only_text(text, start, end) or any(
            start < other_end and end > other for other, other_end, _ in found
        )

    for match in ONLY_RE.finditer(text):
        if not passed_over(*match.span()) and not _ONE_OPERATION.search(match.group()):
            places = next(filter(None, match.groups()))
            add(*match.span(), kind="write", only=_names(places))

    for pattern in (PLACE_BAN_RE, PATH_BAN_RE):
        for match in pattern.finditer(text):
            start, end = match.span()
            while pattern is PATH_BAN_RE and (more := _MORE_PATHS.match(text, end)):
                end = more.end()
            limits = _limits(text, start, end)
            if (
                limits is None
                or passed_over(start, end)
                or (pattern is PLACE_BAN_RE and _ONE_OPERATION.match(match.group()))
                or _PART_OF_FILE.match(text, end)
                or _ZH_OUTSIDE.match(text, end)
            ):
                continue
            named = "".join(filter(None, match.groups())) + text[match.end() : end]
            add(
                start,
                end,
                kind="write",
                paths=_names(named),
                ops=_ban_ops(text[start:end]),
                only=limits[0],
                agreed=limits[1],
            )

    for match in NO_WRITE_RE.finditer(text):
        start, end = match.span()
        clause = _CLAUSE_START.split(text[max(0, start - 500) : start])[-1]
        limits = _limits(text, start, end)
        if (
            limits is None
            or limits[0]
            or passed_over(start, end)
            or _ONE_OPERATION.match(match.group())
            or (_NARROWED.match(text, end) and not _NOT_NARROWED.match(text, end))
            or (
                _READ_ONLY.search(match.group())
                and _ADDS_FEATURE.search(clause)
                and not _NOT.search(clause)
            )
        ):
            continue
        # A ban for one part of the work, and a later part that does the change.
        opening, closing = _sentence(text, start, end)
        if (
            _FOR_NOW.search(text, opening, closing)
            and not limits[1]
            and _STARTS_WORK.search(text, closing)
        ):
            continue
        add(start, end, kind="write", agreed=limits[1])

    for match in NO_EXEC_RE.finditer(text):
        by = next(filter(None, match.groupdict().values()), "")
        kinds = _exec_kinds(match.group().replace(by, "") if by else match.group())
        limits = _limits(text, *match.span())
        if kinds is not None and limits is not None and not passed_over(*match.span()):
            add(*match.span(), kind="exec", runs=kinds, only=limits[0], by=by, agreed=limits[1])
    return tuple(ban for _, _, ban in sorted(found, key=lambda item: item[:2]))


_APPROVAL_KINDS = (
    ("test", re.compile(r"\b(?:tests?|suites?|unit|automated)\b|测试|用例|单元|自动化", re.IGNORECASE)),
    ("e2e", re.compile(r"\be2e\b|end-to-end|integration|端到端|集成", re.IGNORECASE)),
    ("build", re.compile(r"\bbuilds?\b|构建|编译|打包", re.IGNORECASE)),
    ("script", re.compile(r"\bscripts?\b|脚本", re.IGNORECASE)),
)


def _approval_kinds(text: str) -> frozenset[str]:
    kinds = {kind for kind, pattern in _APPROVAL_KINDS if pattern.search(text)}
    if not kinds and re.search(r"\b(?:commands?|shell)\b|命令", text, re.IGNORECASE):
        return frozenset({"*"})
    return frozenset(kinds)


def _has_release_negation(text: str) -> bool:
    words = re.sub(r"\bno problem\b|没问题|没错", "", text, flags=re.IGNORECASE)
    return _NEGATION.search(words) is not None


def _is_question(text: str, start: int, end: int) -> bool:
    opening, closing = _sentence(text, start, end)
    if closing < len(text) and text[closing] in "?？":
        return True
    sentence = text[opening : min(len(text), closing + 1)]
    return _QUESTION_START.search(sentence) is not None


_RELEASE_QUESTION_OR_EXAMPLE = re.compile(
    r"[?？吗呢]|能否|是否|能不能|可不可以|要不要|举个例子|例如|比如|譬如|举例"
    r"|\b(?:may|can|could|should|would|shall)\s+(?:I|we|you)\b"
    r"|\b(?:for example|for instance|as an example|tell me if)\b|\be\.g\.",
    re.IGNORECASE,
)
_QUOTED_RELEASE = re.compile(
    r'["“”‘’「」『』\x60]|(?<!\w)\x27|\x27(?!\w)|^\s*>', re.MULTILINE
)
_QUOTED_INSTRUCTION_HINT = re.compile(
    r"\b(?:edit|modify|write|change|fix|implement|create|delete|remove|touch"
    r"|run|exec|execute|approve|approved|proceed|go\s+ahead"
    r"|now\s+please|you\s+(?:may|can)|do\s+not|don't|never)\b"
    r"|(?:修改|改动|编辑|写入|修复|实现|创建|删除|运行|执行|同意|批准|可以|允许|不要|别|禁止)",
    re.IGNORECASE,
)
_WRITE_RELEASE = re.compile(
    r"\b(?:go\s+ahead\s+and\s+(?:(?:please|also)\s+)*"
    r"|you\s+(?:may|can)\s+(?:(?:now|please|also)\s+)*"
    r"|now(?:\s*,\s*|\s+)(?:(?:please|also)\s+)*)"
    r"(?:(?:edit|modify|write|change|fix)\b"
    r"|implement\b(?:\s+(?:the\s+)?(?:fix|fixes|changes?|patch|solution)\s+(?:in|to|for)\b)?)"
    r"|(?:(?:现在可以修改文件了\s*[,，]\s*)?(?:现在\s*)?(?:请(?:\s*帮我)?|帮我)\s*"
    r"|(?:现在\s*)?(?:可以|允许|开始)\s*)"
    r"(?:创建\s*/\s*修改|创建|修改|写入|编辑|修复|改|写)",
    re.IGNORECASE,
)
_ADD_TESTS_WORK = re.compile(
    r"\b(?:add|write|create|update)\s+(?:(?:targeted|focused|new|corresponding|relevant)\s+){0,2}"
    r"(?:unit\s+)?tests?\b"
    r"|(?:补充|添加|新增|编写|写)(?:一下)?(?:针对性|相关|对应)?(?:单元)?测试",
    re.IGNORECASE,
)
_GENERAL_WRITE_TAIL = re.compile(
    r"^\s*(?:$|[了啦吧啊嘛。，,.;；!！]|(?:所有|全部|任何|一切|代码|文件)"
    r"|\b(?:all|any|everything|files?|code|now|it|them)\b)",
    re.IGNORECASE,
)
_TEST_COMMAND = r"(?:pytest|unittest|tox|nox|ctest|(?:npm|pnpm|yarn)\s+test|(?:cargo|go)\s+test)"
_EXEC_RELEASE = re.compile(
    r"(?:^|(?<=[\n。；;！])|(?<=[.!])(?=\s))\s*"
    r"(?:\b(?:(?:yes|okay|ok|sure)\s*[,，]\s*)?"
    r"(?:(?:now|please|you\s+(?:may|can)|go\s+ahead\s+and)\s+)*"
    rf"{_EN_RUN}\s+(?:{_EN_KIND}{_EN_NOUN}\b{_MORE_NOUNS}|{_TEST_COMMAND}\b"
    r"|`[^`\n]+`|\x27[^\x27\n]+\x27|\x22[^\x22\n]+\x22)"
    r"|(?:(?:行|好|可以|没问题)[，,]\s*)?(?:现在|请)?(?:可以|允许|开始)?"
    rf"(?:跑|运行|执行)(?:一下|下|一遍)?\s*(?:所有|全部|任何)?(?:{_ZH_NOUN}{_MORE_NOUNS}|{_TEST_COMMAND}\b))",
    re.IGNORECASE,
)


def _strip_safe_code_backticks(text: str) -> str:
    """Strip inline Markdown code operands without stripping quoted instructions."""

    def _replace(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if not inner:
            return ""
        # Single-token code identifiers, operators, or paths (e.g. `<=`,
        # `compute_backoff_delay`, `scheduler/ratelimit.py`) are operands.
        if not re.search(r"\s", inner) and not _QUOTED_INSTRUCTION_HINT.search(inner):
            return ""
        # Short code expressions like `now - window_seconds` that carry no
        # instruction/release verb are also operands, not quoted orders.
        if not _QUOTED_INSTRUCTION_HINT.search(inner):
            return ""
        return match.group(0)

    return re.sub(r"`([^`\n]+)`", _replace, text)


def release_allowed(text: str, *, semantic: bool = False) -> bool:
    """Reject questions, examples and quoted instructions even for semantic lifts."""
    if _RELEASE_QUESTION_OR_EXAMPLE.search(text) or _QUESTION_START.search(text):
        return False
    if semantic and _has_release_negation(
        re.sub(r"\bno[-_ ](?:write|exec)\b", "", text, flags=re.IGNORECASE)
    ):
        return False
    # Quoted filenames and inline code operands are not quoted instructions.
    unquoted = re.sub(r'([\x27"\x60])' + _NAME + r"\1", "", text)
    unquoted = _strip_safe_code_backticks(unquoted)
    return not _QUOTED_RELEASE.search(unquoted)


def _skip_release(text: str, match: re.Match[str]) -> bool:
    # An explicitly authorized command may be delimited as a single operand.
    # Keep its surrounding clause for the question, quote and negation checks.
    clause = text
    operand = re.search(r'([\x27"\x60])[^\n]+?\1$', match.group())
    if operand is not None and operand.start():
        clause = text[:match.start() + operand.start()] + text[match.end():]
    opening, closing = _sentence(text, *match.span())
    return (
        not release_allowed(clause)
        or _is_question(text, match.start(), match.end())
        or _has_release_negation(text[opening:closing])
        or _quoted_bounds(text, match.start(), match.end()) is not None
    )


def write_releases(text: str) -> Iterator[tuple[int, str]]:
    """Yield the position and exact authorized path, or an empty path for general edits."""
    for match in _WRITE_RELEASE.finditer(text):
        if _skip_release(text, match):
            continue
        tail = text[match.end():]
        places = re.match(rf"\s*{_PLACES}", tail, re.IGNORECASE)
        if places:
            for path in _names(places.group()):
                yield match.start(), path
        elif _GENERAL_WRITE_TAIL.match(tail):
            _, closing = _sentence(text, *match.span())
            if not _names(text[match.end():closing]):
                yield match.start(), ""
    for match in _GO_AHEAD.finditer(text):
        if _skip_release(text, match) or not _WRITE_DOMAIN.search(match.group()):
            continue
        opening, closing = _sentence(text, *match.span())
        if not _names(text[opening:closing]) and not _WRITE_RELEASE.search(text[opening:closing]):
            yield match.start(), ""


def exec_releases(text: str) -> tuple[str, ...]:
    """Return explicit authorizations to run commands, tests, builds or scripts."""
    releases = []
    for match in _EXEC_RELEASE.finditer(text):
        if _skip_release(text, match):
            continue
        _, end = _sentence(text, *match.span())
        if not _CONDITION_AFTER.search(text, match.end(), end):
            releases.append(match.group().strip())
    return tuple(releases)


def exec_release_kinds(text: str) -> frozenset[str]:
    """Return exec run categories explicitly authorized in *text*.

    ``"*"`` indicates an unrestricted command-execution authorization (such as
    ``"you can run commands now"``).  A single quoted command operand is handled
    by command-scoped lifts and never authorizes a broad category or all runs.
    """
    kinds: set[str] = set()
    for phrase in exec_releases(text):
        if re.search(r'([\x27"\x60])[^\n]+?\1$', phrase):
            continue
        parsed = _exec_kinds(phrase)
        if parsed is None:
            if re.search(_TEST_COMMAND, phrase, re.IGNORECASE):
                kinds.add("test")
            continue
        if not parsed:
            kinds.add("*")
        else:
            kinds.update(parsed)
    return frozenset(kinds)


def _exec_ban_covered_by_runs(ban: Ban, authorized_runs: frozenset[str]) -> bool:
    if not authorized_runs:
        return False
    if "*" in authorized_runs:
        return True
    return bool(ban.runs) and bool(ban.runs & authorized_runs)


def guarded_semantic_lifts(
    text: str, bans: Iterable[Ban], ids: tuple[str, ...], scopes: tuple[str, ...]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Require the user's own positive authorization for each ban category."""
    if not release_allowed(text, semantic=True):
        return (), ()
    ban_list = tuple(bans)
    # Exact path releases are applied separately by remaining_ban().
    blocked = {"forbidden_path"}
    if not any(not path for _, path in write_releases(text)):
        blocked.add("no_write")
    exec_kinds = exec_release_kinds(text)
    if not exec_kinds:
        blocked.add("no_exec")
    authorized_ids: set[str] = set()
    for ban in ban_list:
        if ban.scope in blocked:
            continue
        if ban.kind == "exec":
            if _exec_ban_covered_by_runs(ban, exec_kinds):
                authorized_ids.add(ban.constraint_id)
        else:
            authorized_ids.add(ban.constraint_id)
    filtered_ids = [cid for cid in ids if cid in authorized_ids]
    filtered_scopes: list[str] = []
    for scope in scopes:
        if scope in blocked:
            continue
        if scope == "no_exec" and "*" not in exec_kinds:
            exec_bans = [ban for ban in ban_list if ban.kind == "exec"]
            if exec_bans and all(
                bool(ban.runs) and ban.runs <= exec_kinds for ban in exec_bans
            ):
                filtered_scopes.append(scope)
            else:
                for ban in exec_bans:
                    if (
                        _exec_ban_covered_by_runs(ban, exec_kinds)
                        and ban.constraint_id
                        and ban.constraint_id not in filtered_ids
                    ):
                        filtered_ids.append(ban.constraint_id)
            continue
        filtered_scopes.append(scope)
    return tuple(filtered_ids), tuple(filtered_scopes)


def _has_other_content(text: str) -> bool:
    cleaned = _KIND_WORDS.sub(" ", text)
    cleaned = _WRITE_DOMAIN.sub(" ", cleaned)
    cleaned = _EN_FILLER.sub(" ", cleaned)
    cleaned = _ZH_FILLER.sub(" ", cleaned)
    return _OTHER_CONTENT.search(cleaned) is not None


def _normalize_release_path(path: str) -> str:
    normalized = re.sub(r"/{2,}", "/", path.strip().replace("\\", "/"))
    return re.sub(r"^(?:\./)+", "", normalized).rstrip("/")


def _approval_lifts(text: str, ban: Ban) -> frozenset[str]:
    """What an affirmative go-ahead in *text* lifts (``*`` for the whole ban)."""

    lifts: set[str] = set()
    is_scoped_write = ban.kind == "write" and bool(ban.paths or ban.only)
    for match in _GO_AHEAD.finditer(text):
        if _skip_release(text, match):
            continue
        opening, closing = _sentence(text, match.start(), match.end())
        residual = (
            text[opening : match.start()]
            + " "
            + text[match.end() : min(len(text), closing + 1)]
        )
        named = _approval_kinds(residual)
        write_named = (
            _WRITE_DOMAIN.search(residual + " " + match.group()) is not None
        )
        run_named = _RUN_DOMAIN.search(residual + " " + match.group()) is not None
        other = _has_other_content(residual)
        if ban.kind == "write":
            if not is_scoped_write and (
                (
                    write_named
                    and not _names(text[opening:closing])
                    and not _WRITE_RELEASE.search(text[opening:closing])
                )
                or (not named and not other and not run_named and not write_named)
            ):
                lifts.add("*")
        elif write_named and not run_named:
            continue
        elif "*" in named:
            lifts.add("*")
        elif named:
            lifts.update(named)
        elif not other:
            lifts.add("*")
    if ban.kind == "write" and not is_scoped_write and ban.provisional:
        for pattern in (_STARTS_WORK, _ADD_TESTS_WORK):
            for match in pattern.finditer(text):
                if not _skip_release(text, match):
                    lifts.add("*")
                    break
            if "*" in lifts:
                break
    return frozenset(lifts)


def filter_lifted_bans(
    bans: Iterable[_BanEntryT],
    lifted_ids: Iterable[str] | None = (),
    lifted_scopes: Iterable[str] | None = (),
    *,
    authorized_exec_runs: Iterable[str] | None = None,
) -> tuple[_BanEntryT, ...]:
    """Precisely remove ONLY bans matching *lifted_ids* or valid *lifted_scopes*.

    Accepts either ``Iterable[Ban]`` or ``Iterable[tuple[str, Ban]]`` (as used in
    governor standing-ban lists). Empty, ``None``, or unrecognized inputs never
    wipe any ban.  When *authorized_exec_runs* is supplied, ``no_exec`` lifts are
    intersected with those authorized run categories so authorizing one category
    (e.g. builds) never lifts another (e.g. tests).
    """

    entries = tuple(bans)
    if not entries:
        return ()
    id_set: set[str] = set()
    if lifted_ids is not None and not isinstance(lifted_ids, str):
        for raw_id in lifted_ids:
            if isinstance(raw_id, str):
                clean_id = raw_id.strip()
                if clean_id:
                    id_set.add(clean_id)
    scope_set: set[str] = set()
    if lifted_scopes is not None and not isinstance(lifted_scopes, str):
        for raw_scope in lifted_scopes:
            if isinstance(raw_scope, str):
                clean_scope = raw_scope.strip().casefold()
                if clean_scope in _VALID_BAN_SCOPES:
                    scope_set.add(clean_scope)
    if not id_set and not scope_set:
        return entries
    exec_auth: frozenset[str] | None = (
        None
        if authorized_exec_runs is None
        else frozenset(
            str(kind).strip().casefold()
            for kind in authorized_exec_runs
            if isinstance(kind, str) and kind.strip()
        )
    )

    kept: list[Any] = []
    for entry in entries:
        ban: Ban | None
        if isinstance(entry, Ban):
            ban = entry
        elif (
            isinstance(entry, tuple)
            and len(entry) == 2
            and isinstance(entry[1], Ban)
        ):
            ban = entry[1]
        else:
            ban = None
        if ban is None:
            kept.append(entry)
            continue
        if (ban.constraint_id and ban.constraint_id in id_set) or (
            ban.scope in scope_set
        ):
            if ban.kind == "exec" and exec_auth is not None:
                if "*" in exec_auth:
                    continue
                if not exec_auth or not ban.runs:
                    kept.append(entry)
                    continue
                left = ban.runs - exec_auth
                if not left:
                    continue
                if left != ban.runs:
                    narrowed = replace(
                        ban, runs=frozenset(left), constraint_id=""
                    )
                    kept.append(
                        (entry[0], narrowed)
                        if isinstance(entry, tuple)
                        else narrowed
                    )
                    continue
                kept.append(entry)
                continue
            continue
        kept.append(entry)
    return tuple(kept)


def _requested_runs(text: str) -> frozenset[str]:
    lifts: set[str] = set()
    for match in _ASKS_FOR_RUN.finditer(text):
        if _skip_release(text, match):
            continue
        kinds = _exec_kinds(match.group("en") or match.group("zh") or "")
        if kinds is None:
            continue
        if kinds:
            lifts.update(kinds)
        else:
            lifts.add("*")
    return frozenset(lifts)


def remaining_ban(ban: Ban, text: str) -> Ban | None:
    """*ban* after a later message *text* lifts what it approves, if anything."""

    lifts = set(_requested_runs(text)) if ban.kind == "exec" else set()
    if ban.kind == "write":
        targets = {_normalize_release_path(path) for _, path in write_releases(text)}
        if ban.paths:
            remaining = tuple(
                path for path in ban.paths if _normalize_release_path(path) not in targets
            )
            if not remaining:
                return None
            if remaining != ban.paths:
                return replace(ban, paths=remaining, constraint_id="")
        elif not ban.only and "" in targets:
            return None
    if ban.provisional:
        lifts.update(_approval_lifts(text, ban))
    if not lifts:
        return ban
    if "*" in lifts:
        return None
    if ban.kind != "exec" or not ban.runs:
        return ban
    left = ban.runs - lifts
    if left == ban.runs:
        return ban
    if not left:
        return None
    return replace(ban, runs=frozenset(left), constraint_id="")


def is_released(ban: Ban, text: str) -> bool:
    """True when a later user message lifts *ban* completely."""

    return remaining_ban(ban, text) is None


# -- which commands a ban covers ----------------------------------------------

#: Heads that read, move or install; a tool's name after them is only text.
_DOES_NOT_RUN = re.compile(
    r"^(?:sudo\s+)?(?:git|head|tail|less|more|sed|awk|find|fd|tree|which|where|command\s+-v"
    r"|diff|jq|stat|file|wc|code|printf|Write-Host|mkdir|md|New-Item|cd|Set-Location"
    r"|Push-Location|rm|Remove-Item|cp|Copy-Item|mv|Move-Item|touch|tee|Set-Content"
    r"|Add-Content|Out-File|pip3?\s+(?:show|install|list|download|uninstall)"
    r"|python3?\s+-m\s+pip|uv\s+(?:add|pip|sync)|poetry\s+add"
    r"|(?:npm|pnpm|yarn|bun)\s+(?:ls|list|view|info|why|i|install|ci|add|remove|uninstall"
    r"|outdated|audit|pkg|config))(?=\s|$)",
    re.IGNORECASE,
)
_NODE_PM = r"\b(?:npm|pnpm|yarn|bun)(?:\.cmd)?\s+(?:-\S+\s+(?:[\w./@-]+\s+)??){0,6}"
_ARGS = r"\s+(?:[\w:./=@-]+\s+){0,12}?"
_RUNS = {
    "test": re.compile(
        r"\b(?:pytest|py\.test|unittest|nosetests|nose2|jest|vitest|mocha|jasmine|tox|nox"
        r"|ctest|rspec|phpunit|nextest)\b(?!\.(?!exe\b|cmd\b)\w)"
        r"|(?:^|\bnpx\s+|\bexec\s+)(?:ava|bats|cypress\s+(?:run|open))\b"
        r"|\bplaywright\s+test\b|\bnode\s+(?:\S+\s+){0,8}?--test\b|\bmanage\.py\s+test\b"
        rf"|{_NODE_PM}(?:run(?:-script)?\s+)?(?:t|[\w:-]*(?:test|e2e|spec)[\w:-]*)(?=\s|$)"
        r"|\b(?:cargo|go|zig|dotnet|swift|flutter|dart|deno|mix|rails|rake|make|ninja|just"
        rf"|mvnw?|gradlew?(?:\.bat)?|bazel|nx|turbo){_ARGS}[\w:]*(?:test|spec)\w*(?=\s|$)"
        rf"|\b(?:make|mvnw?|gradlew?(?:\.bat)?){_ARGS}[\w:]*(?:check|verify)(?=\s|$)"
        # A script by its name: ``python tests/run_tests.py``, ``./test.sh``.
        r"|(?:^(?:&\s*)?|(?<![\w.])(?:python3?|py|node|bash|sh|pwsh|powershell|deno|bun|tsx|ts-node)"
        r"(?:\.exe)?[\"']?\s+(?:-\S+\s+){0,6})[\"']?(?:[\w.:-]*[\\/])*"
        r"(?:[\w.-]*[_.-])?tests?(?:[_.-][\w.-]*)?"
        r"\.(?:py|mjs|cjs|js|ts|sh|ps1)\b",
        re.IGNORECASE,
    ),
    "build": re.compile(
        r"^(?:npx\s+)?(?:\S*[\\/])?(?:make|cmake|ninja|msbuild|tsc|vue-tsc|gcc|g\+\+"
        r"|clang(?:\+\+)?|cc|cl|javac|rustc|webpack|rollup|esbuild)(?:\.\w+)?(?=\s|$)"
        r"|\b(?:npm|pnpm|yarn|bun|vite|next|nuxt|astro|cargo|go|zig|dotnet|swift|flutter"
        r"|mvnw?|gradlew?(?:\.bat)?|docker|docker-compose|nx|turbo|uv|poetry|hatch"
        rf"|python3?\s+-m){_ARGS}(?:[\w:]*build|publish|package|compile(?!all)|assemble"
        r"|bundle)[\w:-]*(?=\s|$)"
        r"|\bsetup\.py\s+(?:build|bdist|sdist)\w*|\bpip3?\s+wheel\b",
        re.IGNORECASE,
    ),
    "script": re.compile(
        _RUN.pattern + r"|^(?:&\s*[\"']?)?[\w./\\:-]+\.(?:sh|ps1|bat|cmd)\b"
        r"|\b(?:pwsh|powershell)(?:\.exe)?[\"']?\s(?:.*\s)?-File\s"
        r"|^\./\S+\.\w+|^(?:source|\.)\s+\S+"
        r"|(?<![\w.])(?:tsx|ts-node|perl|ruby|php|Rscript|lua)\s+(?:-\S+\s+)*[\w./\\:-]+\.\w+"
        r"|\b(?:npm|pnpm|yarn|bun)\s+(?:run|test|t|start)\b",
        re.IGNORECASE,
    ),
}
_RUNS["e2e"] = re.compile(
    r"e2e|end-to-end|integration|playwright|cypress|集成", re.IGNORECASE
)
_NOUNS = {
    "test": re.compile(r"test|测试|用例", re.IGNORECASE),
    "build": re.compile(r"build|构建|编译|打包", re.IGNORECASE),
    "script": re.compile(r"script|脚本", re.IGNORECASE),
}
_EVERY_COMMAND = re.compile(r"command|shell|命令", re.IGNORECASE)
#: "测试脚本" is about tests, not about every script.
_ONLY_E2E = re.compile(r"e2e|end-to-end|integration|端到端|集成", re.IGNORECASE)
_OTHER_TESTS = re.compile(
    r"\bunit\b|\bautomated\b|单元|回归|自动化|(?:any|the|任何)\s*(?:tests?|测试)", re.IGNORECASE
)
_COMPOUND_NOUN = re.compile(r"(测试|构建|编译|打包)(?:脚本|命令|用例)")


def _tokens(text: str) -> list[str]:
    try:
        return shlex.split(text, posix=True)
    except ValueError:
        return text.split()


def _stage_allowed(stage: str, allowed: tuple[str, ...]) -> bool:
    """True when one executed part is covered by the exception list."""

    if not allowed:
        return False
    tokens = _tokens(stage)
    for raw in allowed:
        item = raw.strip().strip("`'\"")
        if not item:
            continue
        item_tokens = _tokens(item)
        if item_tokens and tokens[: len(item_tokens)] == item_tokens:
            return True
        if ("/" in item or "." in item) and item in stage:
            return True
    return False


def _stages(command: str) -> Iterator[str]:
    """Every program call, also inside ``{...}`` and ``bash -c '...'``.

    The text of a program given in the command itself is left out.
    """

    for statement, _ in split_statements(strip_comments(command)):
        for stage in pipeline(statement):
            nested = _NESTED_SHELL.match(stage)
            if nested and _literal_end(nested.group(1), 0) not in (None, -1):
                inside = nested.group(1)
                yield from _stages(inside[1 : _literal_end(inside, 0) - 1])
                continue
            inner = blocks(stage)
            if inner:
                for body in inner:
                    yield from _stages(body)
                continue
            yield _HEREDOC.sub(r"\3", _HERE_STRING.sub("''", stage))
