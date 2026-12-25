/** Site details (MVP plan M8, D22, D24): the contact address, the repository and the domain. */
export const SITE = {
  contactEmail: "spinoml@proton.me",
  githubUrl: "https://github.com/vincentspinosa/SpinoML",
  /** Where the Node.js package (`spinoml`) is published. */
  npmUrl: "https://www.npmjs.com/package/spinoml",
  siteUrl: "https://spinoml.com",
} as const;

export const isEmail = (s: string): boolean => /^[^\s@[\]]+@[^\s@[\]]+\.[^\s@[\]]+$/.test(s);
export const isHttpsUrl = (s: string): boolean => /^https:\/\/\S+$/.test(s);
