"""`proof.py`'s two scripts for a project that uses Node's built-in `node --test`.

The script is the parent process. It runs each test file in a child with `node:test`'s `run()`,
so the repository's code never shares a process with the one that holds the tag and writes the
results. The report is in `proof.py`'s shape, and a test's id is `path/to/x.test.js::suite > name`.
A child can still forge what it says about its own file: see `docs/JAVASCRIPT.md`.
"""

from drydock.pipelines.proof import _MARK, _PROOF_MARK, PROVEN

# `--disable-sigusr1`: or a child could signal this process to open its debugger, and read the
# tag. A Node without the flag refuses to start, so nothing is reported.
LAUNCH = ("node", "--disable-sigusr1", "--input-type=commonjs", "-e")

_COMMON = r"""
const fs = require('node:fs')  // "node:" names can't be stood in for by the repository
const path = require('node:path')
const { run } = require('node:test')

const [tagFile, ...wanted] = process.argv.slice(1)
// Read and deleted before any repo code runs, so that code can't repeat it.
const nonce = fs.readFileSync(tagFile, 'ascii').trim()
fs.unlinkSync(tagFile)
process.execArgv.splice(0)  // run() hands these to its children, which would run this script

// Node's default name patterns. The `test` script of the repository is never run.
function testFiles(folder = '.') {
  const found = []
  for (const entry of fs.readdirSync(folder, { withFileTypes: true })) {
    if (entry.name.startsWith('.') || entry.name === 'node_modules') continue
    const file = folder === '.' ? entry.name : folder + '/' + entry.name
    if (entry.isDirectory()) found.push(...testFiles(file))
    else if (/\.[cm]?[jt]s$/.test(entry.name)
        && (/^(?:test|test-.*|.*[._-]test)\.[cm]?[jt]s$/.test(entry.name)
          || file.split('/').slice(0, -1).includes('test'))) found.push(file)
  }
  return found.sort()
}

// A result counts only for a real test: the entry node makes for the file itself passes when
// the file exits early or holds no test.
async function runFile(file, log) {
  const full = path.resolve(file)
  const out = { passed: [], failed: [], proven: [], broken: !fs.existsSync(full) }
  if (out.broken) return out
  const stack = []
  const seen = new Map()
  for await (const { type, data } of run({ files: [full] })) {
    if (type === 'test:stdout' || type === 'test:stderr') log(data.message)
    else if (type === 'test:start') {
      stack.length = data.nesting
      stack[data.nesting] = data.name
    } else if (type === 'test:pass' || type === 'test:fail') {
      const failed = type === 'test:fail'
      const error = data.details?.error
      if (failed) log(String(error?.cause?.stack ?? error?.cause ?? error) + '\n')
      if (data.nesting === 0 && path.resolve(data.name) === full) {
        out.broken ||= failed
        continue
      }
      const suite = data.details?.type === 'suite'
      if (suite && !(failed && error?.failureType !== 'subtestsFailed')) continue
      if (data.skip !== undefined || data.todo !== undefined) continue
      let name = [...stack.slice(0, data.nesting), data.name].join(' > ')
      const count = (seen.get(name) ?? 0) + 1
      seen.set(name, count)
      if (count > 1) name += ' #' + count
      const id = file + '::' + name
      out[failed ? 'failed' : 'passed'].push(id)
      // Only a failure of the test's own body: not a hook, a timeout or a cancelled test.
      if (!suite && failed && error?.failureType === 'testCodeFailure') out.proven.push(id)
    }
  }
  return out
}

async function runTests(paths, log) {
  const ids = new Map()  // file -> the names asked for; empty for all of them
  for (const item of paths.length ? paths : testFiles()) {
    const file = item.split('::')[0]
    if (!ids.has(file)) ids.set(file, new Set())
    ids.get(file).add(item)
  }
  const all = { passed: [], failed: [], proven: [], broken: [] }
  for (const [file, asked] of ids) {
    const found = await runFile(file, log)
    const chosen = (id) => asked.has(file) || asked.has(id)
    for (const key of ['passed', 'failed', 'proven']) all[key].push(...found[key].filter(chosen))
    if (found.broken) all.broken.push(file)
  }
  return all
}
"""

PROOF_SCRIPT = f"""{_COMMON}
async function main() {{
  // Everything the tests print goes to stderr: only this script writes to stdout.
  const found = await runTests(wanted, (text) => process.stderr.write(text))
  const proven = found.proven.length > 0
  const mark = proven ? '\\n{_PROOF_MARK} ' + nonce + '\\n' : ''
  const code = proven ? {PROVEN} : 10 + Number(found.failed.length + found.broken.length > 0)
  process.stdout.write(mark, () => process.exit(code))
}}
main()
"""

SUITE_SCRIPT = f"""{_COMMON}
async function main() {{
  const output = []
  const found = await runTests(wanted, (text) => output.push(text))
  const names = /Cannot find (?:package|module) '([^'./\\\\][^':]*)'/g
  const missing = new Set([...output.join('').matchAll(names)].map((match) => match[1]))
  const failed = new Set(found.failed)
  const report = {{
    code: failed.size || found.broken.length ? 1 : found.passed.length ? 0 : 5,
    passed: [...new Set(found.passed)].filter((id) => !failed.has(id)).sort(),
    failed: [...failed].sort(),
    broken: found.broken.sort(),
    missing: [...missing].sort(),
  }}
  const line = '\\n{_MARK} ' + nonce + ' ' + JSON.stringify(report) + '\\n'
  process.stdout.write(line, () => process.exit(0))
}}
main()
"""
