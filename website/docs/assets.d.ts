/** The Markdown of the Documentation: bundled as text by the build and by Vitest. */
declare module "*.md" {
  const text: string;
  export default text;
}
