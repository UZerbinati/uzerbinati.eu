/* Course registry.
 *
 * Every unit file (u1.js, u2.js, ...) calls LeanCourse.unit({...}). Units are
 * sorted by their `order` field when the app starts, so the load order of the
 * script tags does not matter. The schema is documented in ../README.md and
 * enforced by tools/validate.mjs.
 */
window.LeanCourse = {
  units: [],
  unit(u) {
    this.units.push(u);
  },
};
