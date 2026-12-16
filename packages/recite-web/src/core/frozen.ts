/** Object.freeze keeping the value's widened type (a frozen default table: tune through options, never by mutating it). */
export function frozen<T extends object>(o: T): Readonly<T> {
  return Object.freeze(o);
}
