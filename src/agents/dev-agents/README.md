# dev-agents/ — 开发态智能体（spec 驱动开发本工具）

本目录用于存放**开发本工具时**所用的智能体资源：基于 `docs/specs/` 规格文档进行
spec-driven 开发的 skill、子代理（subagent）定义、提示词与配套 resource。

它们的职责是「帮助我们把规格变成代码」，**不进入产品运行时**。

## 约定

- 每个 skill 一个子目录，内含 `SKILL.md` + `scripts/`。
