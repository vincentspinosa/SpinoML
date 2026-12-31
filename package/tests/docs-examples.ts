/** The examples of the Documentation: those of its pages, of its texts and of llms.txt. */
import fs from "node:fs";
import path from "node:path";
import { repoRoot } from "./helpers";
import { docsTree } from "../../website/docs/reference/tree";
import { walk } from "../../website/docs/reference/model";

const texts = path.join(repoRoot, "website/docs/en");

/** Each block of code of the texts, by its language: `[name, code]`. */
export function blocksOfTexts(language: string): Array<[string, string]> {
  return (fs.readdirSync(texts, { recursive: true }) as string[])
    .filter((f) => f.endsWith(".md"))
    .sort()
    .flatMap((f) => {
      const name = `text ${f.replace(/\\/g, "/").replace(/\.md$/, "")}`;
      const blocks = [...fs.readFileSync(path.join(texts, f), "utf8").matchAll(new RegExp(`^\`\`\`${language}\\n([\\s\\S]*?)^\`\`\``, "gm"))].map((m) => m[1]!);
      // Get Started is one file, written step after step.
      return name === "text start" && blocks.length ? [[name, blocks.join("\n")] as [string, string]] : blocks.map((b, i) => [`${name} ${i + 1}`, b] as [string, string]);
    });
}

/** Every TypeScript example: `[page, code]`. */
export function docsExamples(): Array<[string, string]> {
  const pages = walk(docsTree()).flatMap(({ node, path: p }) => {
    const { example } = node.page();
    return example ? [[p.join("/"), example] as [string, string]] : [];
  });
  const llms = /```ts\n([\s\S]*?)```/.exec(fs.readFileSync(path.join(repoRoot, "package/llms.txt"), "utf8"))![1]!;
  return [...pages, ...blocksOfTexts("ts"), ["llms.txt", llms]];
}
