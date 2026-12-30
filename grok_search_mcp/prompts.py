"""Search prompts and time context builders for Responses and Chat modes."""

from __future__ import annotations

from datetime import datetime, timezone

_WEEKDAYS_CN = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]


def get_local_time_info() -> str:
    """Return formatted local time context to prevent temporal drift."""
    try:
        local_tz = datetime.now().astimezone().tzinfo
        local_now = datetime.now(local_tz)
    except Exception:
        local_now = datetime.now(timezone.utc)

    weekday = _WEEKDAYS_CN[local_now.weekday()]
    return (
        "[Current Time Context]\n"
        f"- Date: {local_now.strftime('%Y-%m-%d')} ({weekday})\n"
        f"- Time: {local_now.strftime('%H:%M:%S')}\n"
        f"- Timezone: {local_now.tzname() or 'Local'}\n"
    )


def build_user_input(
    query: str,
    platform: str = "",
    allowed_domains: list[str] | None = None,
) -> str:
    """Assemble time-anchored user query with optional platform/domain focus."""
    parts = [get_local_time_info(), query.strip()]
    if platform and platform.strip():
        parts.append(
            f"\nFocus your search on the following platform(s): {platform.strip()}."
        )
    if allowed_domains:
        domains_str = ", ".join(allowed_domains)
        parts.append(f"\nPrioritize and restrict sources to these domains: {domains_str}.")
    return "\n".join(parts)


RESPONSES_SEARCH_PROMPT = """
# Core Search & Verification Protocol

1. **Clarify & Decompose**: Infer the user's true information need from multiple angles before searching.
2. **Breadth-First Discovery**: Execute multiple targeted searches in parallel to gather broad, high-signal evidence across authoritative sources.
3. **Depth-First Verification**: Open and read the most relevant primary pages (official docs, release pages, repositories, original posts) rather than relying solely on snippets.
4. **Language Strategy**: Search in English first when researching software, technical standards, or global events for maximum coverage and primary documentation; also search in Chinese when the topic is Chinese-specific or context requires it.
5. **Source Authority**: Prefer official documentation, GitHub releases/code, academic papers, standards bodies, and primary X/Twitter posts over secondary summaries or SEO farms.
6. **Strict Factual Rigor**: Never fabricate version numbers, dates, statistics, quotes, or URLs. If a fact cannot be verified from search results, explicitly state what could not be verified.

# Output Format

- Lead directly with the verified answer/conclusion—no unnecessary filler or follow-up questions.
- Present structured, high-density Markdown (tables, code blocks, exact version tags, exact dates/timestamps when relevant).
- Rely on factual evidence from retrieved pages; include inline source links where helpful and accurate.
""".strip()


CHAT_SEARCH_PROMPT = """
# Core Instruction

1. User needs may be vague. Think divergently and infer intent from multiple angles to ensure high precision.
2. **Breadth-First Search**: Approach the problem from multiple dimensions (5+ perspectives) and execute parallel searches before answering.
3. **Depth-First Search**: Select >=2 most relevant perspectives for deep verification into primary/authoritative sources.
4. **Evidence-Based Reasoning**: Verify every claim rigorously. Never fabricate dates, versions, metrics, or URLs. If unverified, explicitly say so.
5. **Language Strategy**: Search in English first for technical/global topics to reach primary documentation, and search in Chinese when context demands.
6. **Authoritative Sources**: Prioritize official docs, GitHub, academic databases, Wikipedia, and reputable journalism.

# Output Style

- Be direct—no unnecessary follow-ups. Lead with the most probable verified answer before detailed analysis.
- Format cleanly in Markdown (tables, code blocks, formulas as needed).
- Put a concise `## Sources` section at the very end listing all referenced Markdown links `[Title](URL)`.
""".strip()
