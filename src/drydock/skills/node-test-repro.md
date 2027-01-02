---
name: node-test-repro
description: How to write a small node:test test that fails because of a reported bug and passes once fixed.
---
# Reproducing a bug with node:test

1. From the report, write down one input, what happens, and what should happen.
2. Read how the existing tests import the code, and copy that style (`require` or `import`).
   Read the function under test so you call it the way real callers do.
3. Write one new file, `tests/<topic>.test.js` (`.mjs`, `.cjs` or `.ts` if the project uses it):

```js
const test = require('node:test')
const assert = require('node:assert')
const { fn } = require('../src/module.js')

test('reported behaviour', () => {
  assert.strictEqual(fn(given), expected)
})
```

4. Run it with tests.run. The failure must come from the test body itself, not from an import,
   a `before` hook or a timeout.

- This project uses Node's own runner: no Jest or Vitest globals such as `expect`.
- In an ES module project, import something that doesn't exist yet with `await import()` inside
  the test.
