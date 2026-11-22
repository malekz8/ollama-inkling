/**
 * web_search and web_fetch for Pi on Inkling. pi-inkling.sh copies this file into Pi's extension dir.
 * Both tools call the fork's server (INKLING_HOST, default 127.0.0.1:11435), which searches DuckDuckGo
 * and fetches public pages itself, so Pi's sandbox can stay localhost-only.
 */
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";

const host = process.env.INKLING_HOST || "127.0.0.1:11435";

async function post(path: string, body: unknown, signal?: AbortSignal): Promise<any> {
	const resp = await fetch(`http://${host}${path}`, {
		method: "POST",
		headers: { "Content-Type": "application/json" },
		body: JSON.stringify(body),
		signal,
	});
	const data: any = await resp.json().catch(() => ({}));
	if (!resp.ok) throw new Error(data?.error || `${path}: HTTP ${resp.status}`);
	return data;
}

export default function (pi: ExtensionAPI) {
	pi.registerTool({
		name: "web_search",
		label: "Web search",
		description:
			"Search the web. Use it for facts you are not sure of, recent events, versions, prices, documentation and " +
			"anything that may have changed since your training. Returns titles, URLs and snippets; cite the URLs you rely on.",
		promptSnippet: "Search the web (DuckDuckGo) for current or uncertain facts",
		parameters: Type.Object({
			query: Type.String({ description: "search terms" }),
			max_results: Type.Optional(Type.Number({ description: "number of results, 1-10 (default 5)" })),
		}),
		async execute(_id, params, signal) {
			const out = await post("/api/inkling/web_search", { query: params.query, max_results: params.max_results ?? 0 }, signal);
			const results: any[] = out.results || [];
			const text = results.length
				? `Results for ${JSON.stringify(params.query)}:\n` +
					results.map((r, i) => `\n${i + 1}. ${r.title}\n${r.url}${r.content ? `\n${r.content}` : ""}`).join("\n")
				: `No results for ${JSON.stringify(params.query)}.`;
			return { content: [{ type: "text", text }], details: { results } };
		},
	});

	pi.registerTool({
		name: "web_fetch",
		label: "Web fetch",
		description: "Read a web page (for example a search result) as plain text, to check details the snippet leaves out.",
		promptSnippet: "Read a public web page as text",
		parameters: Type.Object({
			url: Type.String({ description: "http(s) URL of a public page" }),
		}),
		async execute(_id, params, signal) {
			const page = await post("/api/inkling/web_fetch", { url: params.url }, signal);
			const text =
				(page.title ? `Title: ${page.title}\n` : "") +
				`URL: ${page.url}\n\n${page.content}` +
				(page.truncated ? "\n\n[page truncated]" : "");
			return { content: [{ type: "text", text }], details: { url: page.url, title: page.title } };
		},
	});
}
