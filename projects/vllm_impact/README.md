# Project 3：vLLM Impact

目标不是“发过 PR”，而是形成一条 upstream 可验证影响链。

## 三阶路线

1. **侦察 PR**：复现 bug、补 regression test/docs/benchmark；熟悉 CI、review 和 DCO。
2. **窄性能 PR**：一个明确 hot path，真实 shapes，支持/fallback，不超过可 review scope。
3. **系统 PR（可选）**：scheduler/KV/dispatch/observability；>500 LOC 或架构变化先 RFC。

## 验收

- issue/comment 先确认问题与 ownership，避免重复劳动。
- PR 包含最小 diff、tests、benchmark 原始数据、环境、回退区间。
- 所有 AI-assisted/generated 内容按当时 upstream policy 披露；每行由你理解并负责。
- review response 说明因果，不只是“done”；rebase 后复跑相关测试。
- accepted PR 链接进入简历；课程可控 gate 是提交 review-ready PR、完整响应 review。未合并但高质量的 design/reproduction 仍可写进技术博客，不声称 upstream impact。

操作流程见 [vLLM contribution playbook](../../docs/05-vllm-contribution.md)。
