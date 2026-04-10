import { useState, useEffect, useCallback } from "react";

interface SearchResult {
  opinion_id: number;
  case_id: number;
  type: string;
  author_str: string;
  per_curiam: number;
  case_name: string;
  date_filed: string;
  citation_count: number;
  citations: string;
  snippet: string;
  rank: number;
}

interface SearchResponse {
  results: SearchResult[];
  total: number;
  limit: number;
  offset: number;
  strategy?: string;
}

const STRATEGIES = ["bm25", "semantic", "hybrid", "hybrid_meta", "hybrid_reranked"] as const;
type Strategy = typeof STRATEGIES[number];

interface Opinion {
  id: number;
  type: string;
  author_str: string;
  per_curiam: number;
  page_count: number;
  opinion_text: string;
}

interface CaseDetail {
  case: {
    id: number;
    case_name: string;
    case_name_full: string;
    date_filed: string;
    citations: string;
    citation_count: number;
    judges: string;
    syllabus: string;
    disposition: string;
  };
  opinions: Opinion[];
}

interface Author {
  author_str: string;
  count: number;
}

const PAGE_SIZE = 20;

function getParams(): URLSearchParams {
  return new URLSearchParams(window.location.search);
}

function setParams(updates: Record<string, string | null>) {
  const params = getParams();
  for (const [key, val] of Object.entries(updates)) {
    if (val === null || val === "") params.delete(key);
    else params.set(key, val);
  }
  const qs = params.toString();
  window.history.pushState({}, "", qs ? `?${qs}` : "/");
}

function SearchBar({ initial, onSearch }: { initial: string; onSearch: (q: string) => void }) {
  const [value, setValue] = useState(initial);

  useEffect(() => { setValue(initial); }, [initial]);

  return (
    <form
      onSubmit={(e) => { e.preventDefault(); onSearch(value); }}
      className="flex gap-2"
    >
      <input
        type="text"
        value={value}
        onChange={(e) => setValue(e.target.value)}
        placeholder="Search Supreme Court opinions…"
        className="flex-1 px-4 py-2.5 border border-stone-300 rounded-md bg-white text-stone-900 placeholder-stone-400 focus:outline-none focus:ring-2 focus:ring-blue-600 focus:border-transparent text-base"
      />
      <button
        type="submit"
        className="px-6 py-2.5 bg-blue-600 text-white rounded-md hover:bg-blue-700 font-medium text-base cursor-pointer"
      >
        Search
      </button>
    </form>
  );
}

function Filters({
  authors,
  author,
  type,
  dateFrom,
  dateTo,
  onChange,
}: {
  authors: Author[];
  author: string;
  type: string;
  dateFrom: string;
  dateTo: string;
  onChange: (key: string, val: string) => void;
}) {
  const types = ["majority", "concurrence", "dissent", "concurrence-in-part-and-dissent-in-part"];

  return (
    <div className="space-y-4">
      <h3 className="font-semibold text-sm text-stone-500 uppercase tracking-wide">Filters</h3>

      <div>
        <label className="block text-sm font-medium text-stone-700 mb-1">Author</label>
        <select
          value={author}
          onChange={(e) => onChange("author", e.target.value)}
          className="w-full px-3 py-2 border border-stone-300 rounded-md bg-white text-sm"
        >
          <option value="">All authors</option>
          {authors.map((a) => (
            <option key={a.author_str} value={a.author_str}>
              {a.author_str} ({a.count})
            </option>
          ))}
        </select>
      </div>

      <div>
        <label className="block text-sm font-medium text-stone-700 mb-1">Opinion type</label>
        <select
          value={type}
          onChange={(e) => onChange("type", e.target.value)}
          className="w-full px-3 py-2 border border-stone-300 rounded-md bg-white text-sm"
        >
          <option value="">All types</option>
          {types.map((t) => (
            <option key={t} value={t}>{t}</option>
          ))}
        </select>
      </div>

      <div>
        <label className="block text-sm font-medium text-stone-700 mb-1">Date from</label>
        <input
          type="date"
          value={dateFrom}
          onChange={(e) => onChange("date_from", e.target.value)}
          className="w-full px-3 py-2 border border-stone-300 rounded-md bg-white text-sm"
        />
      </div>

      <div>
        <label className="block text-sm font-medium text-stone-700 mb-1">Date to</label>
        <input
          type="date"
          value={dateTo}
          onChange={(e) => onChange("date_to", e.target.value)}
          className="w-full px-3 py-2 border border-stone-300 rounded-md bg-white text-sm"
        />
      </div>
    </div>
  );
}

function ResultItem({ result, onClick }: { result: SearchResult; onClick: () => void }) {
  const authorLabel = result.per_curiam ? "Per Curiam" : result.author_str || "Unknown";

  return (
    <article className="py-4 border-b border-stone-200 last:border-b-0">
      <button
        onClick={onClick}
        className="text-blue-600 hover:text-blue-800 font-medium text-left text-base leading-snug cursor-pointer"
      >
        {result.case_name}
      </button>
      <div className="mt-1 flex gap-3 text-sm text-stone-500">
        <span>{result.date_filed}</span>
        <span>{authorLabel}</span>
        <span className="capitalize">{result.type}</span>
        {result.citation_count > 0 && <span>{result.citation_count} citations</span>}
      </div>
      <p
        className="mt-2 text-sm text-stone-700 leading-relaxed"
        dangerouslySetInnerHTML={{ __html: result.snippet }}
      />
    </article>
  );
}

function Pagination({
  total,
  offset,
  limit,
  onPage,
}: {
  total: number;
  offset: number;
  limit: number;
  onPage: (offset: number) => void;
}) {
  const page = Math.floor(offset / limit) + 1;
  const totalPages = Math.ceil(total / limit);

  return (
    <div className="flex items-center justify-between pt-4">
      <span className="text-sm text-stone-500">
        {total.toLocaleString()} results — page {page} of {totalPages.toLocaleString()}
      </span>
      <div className="flex gap-2">
        <button
          onClick={() => onPage(offset - limit)}
          disabled={offset === 0}
          className="px-4 py-1.5 text-sm border border-stone-300 rounded-md disabled:opacity-30 hover:bg-stone-100 cursor-pointer disabled:cursor-default"
        >
          Prev
        </button>
        <button
          onClick={() => onPage(offset + limit)}
          disabled={offset + limit >= total}
          className="px-4 py-1.5 text-sm border border-stone-300 rounded-md disabled:opacity-30 hover:bg-stone-100 cursor-pointer disabled:cursor-default"
        >
          Next
        </button>
      </div>
    </div>
  );
}

function CaseView({ caseId, onBack }: { caseId: number; onBack: () => void }) {
  const [data, setData] = useState<CaseDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    setLoading(true);
    fetch(`/api/case/${caseId}`)
      .then((r) => r.json())
      .then((d) => { setData(d); setLoading(false); })
      .catch(() => { setError("Failed to load case"); setLoading(false); });
  }, [caseId]);

  if (loading) return <p className="text-stone-500 py-8">Loading case…</p>;
  if (error || !data) return <p className="text-red-600 py-8">{error}</p>;

  const c = data.case;
  let citations: string[] = [];
  try { citations = JSON.parse(c.citations || "[]"); } catch {}

  return (
    <div className="max-w-3xl mx-auto">
      <button onClick={onBack} className="text-blue-600 hover:text-blue-800 text-sm mb-6 cursor-pointer">
        &larr; Back to results
      </button>

      <h1 className="text-2xl font-semibold leading-tight mb-2">{c.case_name_full || c.case_name}</h1>
      <div className="flex flex-wrap gap-3 text-sm text-stone-500 mb-6">
        <span>{c.date_filed}</span>
        {citations.length > 0 && <span>{citations.join(", ")}</span>}
        {c.citation_count > 0 && <span>{c.citation_count} citations</span>}
      </div>
      {c.disposition && (
        <p className="text-sm text-stone-600 mb-6"><strong>Disposition:</strong> {c.disposition}</p>
      )}

      {data.opinions.map((op) => (
        <section key={op.id} className="mb-12">
          <h2 className="text-lg font-semibold mb-1 capitalize">
            {op.type} {op.per_curiam ? "(Per Curiam)" : op.author_str ? `— ${op.author_str}` : ""}
          </h2>
          {op.page_count && <p className="text-sm text-stone-400 mb-4">{op.page_count} pages</p>}
          <div
            className="font-serif text-lg leading-[1.8] max-w-[720px] whitespace-pre-wrap"
            style={{ wordBreak: "break-word" }}
          >
            {op.opinion_text}
          </div>
        </section>
      ))}
    </div>
  );
}

interface AskSource {
  id: number;
  case_id: number;
  case_name: string;
  author: string;
  type: string;
  date: string;
}

function AskView({ onCaseClick }: { onCaseClick: (id: number) => void }) {
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState("");
  const [sources, setSources] = useState<AskSource[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function handleAsk(e: React.FormEvent) {
    e.preventDefault();
    if (!question.trim()) return;

    setLoading(true);
    setError("");
    setAnswer("");
    setSources([]);

    try {
      const res = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question }),
      });

      if (!res.ok) throw new Error();

      const reader = res.body?.getReader();
      if (!reader) throw new Error();

      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const lines = buffer.split("\n\n");
        buffer = lines.pop() || "";

        for (const line of lines) {
          if (!line.startsWith("data: ")) continue;
          const data = JSON.parse(line.slice(6));
          if (data.type === "sources") setSources(data.sources);
          else if (data.type === "text") setAnswer(prev => prev + data.text);
        }
      }
    } catch {
      setError("Failed to get answer. Make sure embed server is running.");
    }
    setLoading(false);
  }

  // Replace [Source N] with clickable links
  function renderAnswer(text: string) {
    const parts = text.split(/(\[Source \d+\])/g);
    return parts.map((part, i) => {
      const match = part.match(/\[Source (\d+)\]/);
      if (match) {
        const idx = parseInt(match[1]!) - 1;
        const source = sources[idx];
        if (source) {
          return (
            <button
              key={i}
              onClick={() => onCaseClick(source.case_id)}
              className="text-blue-600 hover:text-blue-800 text-sm cursor-pointer"
              title={source.case_name}
            >
              [{idx + 1}]
            </button>
          );
        }
      }
      return <span key={i}>{part}</span>;
    });
  }

  return (
    <div>
      <form onSubmit={handleAsk} className="flex gap-2">
        <input
          type="text"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask a question about Supreme Court opinions…"
          className="flex-1 px-4 py-2.5 border border-stone-300 rounded-md bg-white text-stone-900 placeholder-stone-400 focus:outline-none focus:ring-2 focus:ring-blue-600 focus:border-transparent text-base"
        />
        <button
          type="submit"
          disabled={loading}
          className="px-6 py-2.5 bg-blue-600 text-white rounded-md hover:bg-blue-700 font-medium text-base cursor-pointer disabled:opacity-50"
        >
          {loading ? "Thinking…" : "Ask"}
        </button>
      </form>

      {error && <p className="text-red-600 mt-4">{error}</p>}

      {(answer || loading) && (
        <div className="mt-6">
          <div className="font-serif text-base leading-[1.8] max-w-[720px]">
            {renderAnswer(answer)}
            {loading && !answer && <span className="text-stone-400">Retrieving and analyzing opinions…</span>}
          </div>

          {sources.length > 0 && (
            <div className="mt-6 border-t border-stone-200 pt-4">
              <h3 className="text-sm font-semibold text-stone-500 uppercase tracking-wide mb-2">Sources</h3>
              <ol className="space-y-1">
                {sources.map((s, i) => (
                  <li key={s.id} className="text-sm">
                    <span className="text-stone-400">[{i + 1}]</span>{" "}
                    <button
                      onClick={() => onCaseClick(s.case_id)}
                      className="text-blue-600 hover:text-blue-800 cursor-pointer"
                    >
                      {s.case_name}
                    </button>
                    <span className="text-stone-400 ml-2">{s.date} — {s.author} ({s.type})</span>
                  </li>
                ))}
              </ol>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export function App() {
  const params = getParams();
  const [mode, setMode] = useState<"search" | "ask">(params.get("mode") === "ask" ? "ask" : "search");
  const [query, setQuery] = useState(params.get("q") || "");
  const [author, setAuthor] = useState(params.get("author") || "");
  const [type, setType] = useState(params.get("type") || "");
  const [dateFrom, setDateFrom] = useState(params.get("date_from") || "");
  const [dateTo, setDateTo] = useState(params.get("date_to") || "");
  const [offset, setOffset] = useState(parseInt(params.get("offset") || "0"));
  const [strategy, setStrategy] = useState<Strategy>((params.get("strategy") as Strategy) || "bm25");

  const [results, setResults] = useState<SearchResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const [authors, setAuthors] = useState<Author[]>([]);
  const [caseId, setCaseId] = useState<number | null>(
    params.get("case") ? parseInt(params.get("case")!) : null
  );

  useEffect(() => {
    fetch("/api/authors")
      .then((r) => r.json())
      .then((d) => setAuthors(d.authors))
      .catch(() => {});
  }, []);

  useEffect(() => {
    const handler = () => {
      const p = getParams();
      setQuery(p.get("q") || "");
      setAuthor(p.get("author") || "");
      setType(p.get("type") || "");
      setDateFrom(p.get("date_from") || "");
      setDateTo(p.get("date_to") || "");
      setOffset(parseInt(p.get("offset") || "0"));
      setStrategy((p.get("strategy") as Strategy) || "bm25");
      setCaseId(p.get("case") ? parseInt(p.get("case")!) : null);
    };
    window.addEventListener("popstate", handler);
    return () => window.removeEventListener("popstate", handler);
  }, []);

  const doSearch = useCallback(
    (q: string, strat: Strategy, a: string, t: string, df: string, dt: string, off: number) => {
      if (!q.trim()) return;
      setLoading(true);
      setError("");

      const sp = new URLSearchParams({ q, strategy: strat, limit: String(PAGE_SIZE), offset: String(off) });
      if (a) sp.set("author", a);
      if (t) sp.set("type", t);
      if (df) sp.set("date_from", df);
      if (dt) sp.set("date_to", dt);

      fetch(`/api/search?${sp}`)
        .then((r) => { if (!r.ok) throw new Error(); return r.json(); })
        .then((d) => { setResults(d); setLoading(false); })
        .catch(() => { setError("Search failed"); setLoading(false); });
    },
    []
  );

  useEffect(() => {
    if (query && !caseId) doSearch(query, strategy, author, type, dateFrom, dateTo, offset);
  }, [query, strategy, author, type, dateFrom, dateTo, offset, caseId, doSearch]);

  function handleSearch(q: string) {
    const newOffset = 0;
    setQuery(q);
    setOffset(newOffset);
    setCaseId(null);
    setParams({ q, strategy, author, type, date_from: dateFrom, date_to: dateTo, offset: null, case: null });
    doSearch(q, strategy, author, type, dateFrom, dateTo, newOffset);
  }

  function handleStrategyChange(s: Strategy) {
    setStrategy(s);
    setOffset(0);
    setParams({ strategy: s, offset: null });
    if (query) doSearch(query, s, author, type, dateFrom, dateTo, 0);
  }

  function handleFilter(key: string, val: string) {
    const setters: Record<string, (v: string) => void> = {
      author: setAuthor, type: setType, date_from: setDateFrom, date_to: setDateTo,
    };
    setters[key]?.(val);
    const newOffset = 0;
    setOffset(newOffset);

    const updates: Record<string, string | null> = { [key]: val || null, offset: null };
    setParams(updates);

    const newVals = { author, type, date_from: dateFrom, date_to: dateTo, [key]: val };
    if (query) doSearch(query, strategy, newVals.author, newVals.type, newVals.date_from, newVals.date_to, newOffset);
  }

  function handlePage(newOffset: number) {
    setOffset(newOffset);
    setParams({ offset: newOffset > 0 ? String(newOffset) : null });
    doSearch(query, strategy, author, type, dateFrom, dateTo, newOffset);
    window.scrollTo(0, 0);
  }

  function handleCaseClick(id: number) {
    setCaseId(id);
    setParams({ case: String(id) });
    window.scrollTo(0, 0);
  }

  function handleBack() {
    setCaseId(null);
    setParams({ case: null });
  }

  if (caseId) {
    return (
      <div className="max-w-5xl mx-auto px-6 py-8">
        <CaseView caseId={caseId} onBack={handleBack} />
      </div>
    );
  }

  return (
    <div className="max-w-5xl mx-auto px-6 py-8">
      <header className="mb-8">
        <h1 className="text-2xl font-bold tracking-tight mb-1">SCOTUS Search</h1>
        <p className="text-stone-500 text-sm">Full-text search across Supreme Court opinions, 1953–present</p>
        <div className="mt-3 flex gap-2">
          {(["search", "ask"] as const).map((m) => (
            <button
              key={m}
              onClick={() => { setMode(m); setParams({ mode: m === "search" ? null : m }); }}
              className={`px-3 py-1 text-sm rounded-md cursor-pointer ${
                mode === m ? "bg-blue-600 text-white" : "bg-stone-200 text-stone-600 hover:bg-stone-300"
              }`}
            >
              {m === "search" ? "Search" : "Ask a Question"}
            </button>
          ))}
        </div>
      </header>

      {mode === "ask" ? (
        <AskView onCaseClick={handleCaseClick} />
      ) : (
      <>
      <SearchBar initial={query} onSearch={handleSearch} />

      <div className="mt-3 flex gap-1">
        {STRATEGIES.map((s) => (
          <button
            key={s}
            onClick={() => handleStrategyChange(s)}
            className={`px-3 py-1 text-sm rounded-md cursor-pointer ${
              strategy === s
                ? "bg-stone-800 text-white"
                : "bg-stone-200 text-stone-600 hover:bg-stone-300"
            }`}
          >
            {{"bm25": "BM25 (keyword)", "semantic": "Semantic (vector)", "hybrid": "Hybrid (RRF)", "hybrid_meta": "Hybrid + Meta (LLM)", "hybrid_reranked": "Reranked (cross-encoder)"}[s]}
          </button>
        ))}
      </div>

      {(query || results) && (
        <div className="mt-8 flex gap-8">
          <aside className="w-56 flex-shrink-0">
            <Filters
              authors={authors}
              author={author}
              type={type}
              dateFrom={dateFrom}
              dateTo={dateTo}
              onChange={handleFilter}
            />
          </aside>

          <main className="flex-1 min-w-0">
            {loading && <p className="text-stone-500 py-4">Searching…</p>}
            {error && <p className="text-red-600 py-4">{error}</p>}
            {!loading && !error && results && results.results.length === 0 && (
              <p className="text-stone-500 py-4">No results found.</p>
            )}
            {!loading && !error && results && results.results.length > 0 && (
              <>
                <div>
                  {results.results.map((r) => (
                    <ResultItem
                      key={r.opinion_id}
                      result={r}
                      onClick={() => handleCaseClick(r.case_id)}
                    />
                  ))}
                </div>
                <Pagination
                  total={results.total}
                  offset={results.offset}
                  limit={results.limit}
                  onPage={handlePage}
                />
              </>
            )}
          </main>
        </div>
      )}
      </>
      )}
    </div>
  );
}

export default App;
