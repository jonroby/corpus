import Anthropic from "@anthropic-ai/sdk";

const client = new Anthropic();

export interface ParsedQuery {
  author: string | null;
  date_from: string | null;
  date_to: string | null;
  opinion_type: string | null;
  search_query: string;
}

const SYSTEM_PROMPT = `You extract structured filters from natural language queries about Supreme Court opinions.

Given a user query, extract:
- author: Justice last name if mentioned (e.g., "Scalia", "Ginsburg", "Thomas"). Null if not mentioned.
- date_from: Start date in YYYY-MM-DD format. Null if not mentioned. Use implicit dates for known periods:
  - "Warren Court" → 1953-10-05 to 1969-06-23
  - "Burger Court" → 1969-06-23 to 1986-09-26
  - "Rehnquist Court" → 1986-09-26 to 2005-09-29
  - "Roberts Court" → 2005-09-29 to present (2026-12-31)
  - Decades like "1960s" → 1960-01-01 to 1969-12-31
- date_to: End date in YYYY-MM-DD format. Null if not mentioned.
- opinion_type: One of "majority", "dissent", "concurrence", "concurrence_in_part", or null.
- search_query: The remaining content query with metadata signals removed. This should contain the substantive legal topic to search for.

Respond with ONLY valid JSON, no markdown.`;

export async function parseQuery(raw: string): Promise<ParsedQuery> {
  const response = await client.messages.create({
    model: "claude-sonnet-4-20250514",
    max_tokens: 200,
    system: SYSTEM_PROMPT,
    messages: [{ role: "user", content: raw }],
  });

  const text = response.content[0]?.type === "text" ? response.content[0].text : "";

  try {
    const parsed = JSON.parse(text);
    return {
      author: parsed.author || null,
      date_from: parsed.date_from || null,
      date_to: parsed.date_to || null,
      opinion_type: parsed.opinion_type || null,
      search_query: parsed.search_query || raw,
    };
  } catch {
    // If parsing fails, just use the raw query with no filters
    return {
      author: null,
      date_from: null,
      date_to: null,
      opinion_type: null,
      search_query: raw,
    };
  }
}
