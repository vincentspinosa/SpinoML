/** What `console.log` shows of an object whose content is private: without it, `{}`. */
export function shownAs<T extends object>(type: { prototype: T }, text: (value: T) => string): void {
  Object.defineProperty(type.prototype, Symbol.for("nodejs.util.inspect.custom"), {
    value(this: T) {
      return text(this);
    },
  });
}
