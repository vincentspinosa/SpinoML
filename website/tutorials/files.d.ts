/** Files the build and Vitest give as text: the tutorials' code and drawings. */
declare module "*.mjs" {
  const text: string;
  export default text;
}
declare module "*.csv" {
  const text: string;
  export default text;
}
declare module "*.svg" {
  const text: string;
  export default text;
}
declare module "*/Dockerfile" {
  const text: string;
  export default text;
}
declare module "*.jsx" {
  const text: string;
  export default text;
}
declare module "*/model.js" {
  const text: string;
  export default text;
}
declare module "*/route.js" {
  const text: string;
  export default text;
}
declare module "*.jpg" {
  const dataUrl: string;
  export default dataUrl;
}
