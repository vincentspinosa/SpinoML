/** Documentation assets (MVP plan M7, D21): bundled as text / data URLs by the build and by Vitest. */
declare module "*.md" {
  const text: string;
  export default text;
}
declare module "*.webp" {
  const dataUrl: string;
  export default dataUrl;
}
