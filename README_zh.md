# grok-search-mcp

[English](README.md) | 简体中文

面向 Claude Code / Codex / Antigravity CLI 等 Agent 的本地 stdio MCP 搜索服务，融合 **Grok 原生多跳联网与 X 搜索**（`/v1/responses` + `web_search` / `x_search`）、**六阶段结构化搜索规划**以及 **Tavily / Firecrawl 高保真网页抓取与站点建图**。

## 核心特性

- **双协议自适应引擎（`auto` | `responses` | `chat`）**
  - **`responses` 模式（xAI 官方 / New-API / CPA 等）**：直连 `POST /v1/responses` 流式 SSE，显式开启 `web_search` + `x_search`（支持 `allowed_domains` 域名过滤），直接提取结构化 `url_citation` 引用与实际打开的网页，告别脆弱正则猜测。
  - **`chat` 模式（OpenRouter `:online` / grok2api 逆向站等）**：直连 `POST /v1/chat/completions`，自动补齐 OpenRouter `:online` 后缀，并通过多策略启发式解析剥离正文与信源。
  - **`auto` 模式（默认）**：自动适配渠道能力；若上游不支持 `x_search` 则自动降级为仅 `web_search`，若不支持 `/responses` 则自动降级到 `/chat/completions` 并按 `(api_url, model)` 记住结果。
- **完整六阶段搜索规划脚手架**：保留 `plan_intent` → `plan_complexity` → `plan_sub_query` → `plan_search_term` → `plan_tool_mapping` → `plan_execution` 全套状态机，全标量参数兼容各类 MCP 客户端。
- **正文与信源分离**：`web_search` 按 `session_id` 缓存去重信源，默认仅返回正文与 `search_stats`（包含真实 `web_search_calls` / `x_search_calls` 统计），需要查证原文时再调用 `get_sources`。
- **Tavily + Firecrawl 双引擎抓取与建图**：`web_fetch` 优先 Tavily Extract，失败自动降级 Firecrawl Scrape（递增 `waitFor` 重试）；`web_map` 基于 Tavily Map 生成站点结构图；`extra_sources` 支持 Firecrawl 与 Tavily 均衡并发补源。
- **单一集成配置文件**：全部配置收口在 `~/.grok_search_mcp/config.json`（支持 `GROK_SEARCH_MCP_CONFIG` 环境变量覆盖路径，每次调用热加载，`switch_model` 直接写回同一文件）。

## 快速开始

### 1. 安装

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

### 2. 配置

将 `config.example.json` 复制为 `~/.grok_search_mcp/config.json`（Windows 为 `C:\Users\<用户名>\.grok_search_mcp\config.json`）并填写密钥。

### 3. 注册到 Agent CLI

```json
{
  "mcpServers": {
    "grok-search": {
      "command": "D:/Apps/grok-search-mcp/.venv/Scripts/python.exe",
      "args": ["-m", "grok_search_mcp"]
    }
  }
}
```

## MCP 工具清单（13 个）

- **搜索规划**：`plan_intent`、`plan_complexity`、`plan_sub_query`、`plan_search_term`、`plan_tool_mapping`、`plan_execution`
- **搜索与信源**：`web_search`、`get_sources`
- **抓取与建图**：`web_fetch`、`web_map`
- **配置与路由**：`get_config_info`、`switch_model`、`toggle_builtin_tools`

## 许可证

MIT
