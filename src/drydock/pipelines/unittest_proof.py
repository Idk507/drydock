"""`proof.py`'s two scripts for a project that uses `unittest`.

Same rules: unittest is imported before the repo is importable, the tag is read and deleted
before any repo code runs, and the report is in the same shape. A test's id is
`path/to/test_file.py::Class.method`, so `verify` and `forgery` read it as they read pytest's.
"""

from drydock.pipelines.proof import _MARK, _PROOF_MARK, PROVEN

# Shared by both scripts.
_COMMON = """
import contextlib, importlib, io, json, os, re, sys, traceback, unittest  # before sys.path

def test_id(test):
    cls = type(test)
    file = getattr(sys.modules.get(cls.__module__), "__file__", None)
    if file is None:
        return test.id()
    path = os.path.relpath(file).replace(os.sep, "/")
    return path + "::" + cls.__qualname__ + "." + test._testMethodName

# Not `discover`: that lets any package's `load_tests` choose what runs, and the canary is only
# in runs that name their tests.
def test_files():
    for folder, folders, names in os.walk("."):
        folders[:] = sorted(
            d for d in folders
            if d.isidentifier() and os.path.isfile(os.path.join(folder, d, "__init__.py"))
        )
        for name in sorted(names):
            if re.fullmatch(r"test\\w*[.]py", name):
                yield os.path.join(folder, name).removeprefix("." + os.sep).replace(os.sep, "/")

def load(paths):
    loader = unittest.TestLoader()
    suite, broken = unittest.TestSuite(), {}
    for path in paths or test_files():
        file, _, rest = path.partition("::")
        stem = file.removesuffix(".py")
        try:
            # Python would import the package, not the test file of the same name.
            if os.path.isfile(stem + "/__init__.py"):
                raise ImportError("a package stands in for " + file)
            module = importlib.import_module(stem.replace("/", "."))
        except unittest.SkipTest:
            continue
        except BaseException:
            broken[file] = traceback.format_exc()
            continue
        if rest:
            suite.addTests(loader.loadTestsFromName(rest, module))
        else:
            suite.addTests(loader.loadTestsFromModule(module))
    return suite, broken

def read_tag():
    with open(sys.argv[1], encoding="ascii") as handle:
        nonce = handle.read().strip()
    os.remove(sys.argv[1])
    paths = sys.argv[2:]
    del sys.argv[1:]
    sys.path.insert(0, ".")
    if os.path.isdir("src"):
        sys.path.insert(1, "src")
    return nonce, paths
"""

# A failure only counts if the test's body raised it, not its set-up, as with pytest's "call".
PROOF_SCRIPT = f"""{_COMMON}
def run():
    nonce, paths = read_tag()
    raised = set()

    def watch(cls):
        original = cls.__dict__["_callTestMethod"]

        def call(self, method):
            try:
                return original(self, method)
            except unittest.SkipTest:
                raise
            except BaseException:
                raised.add(id(self))
                raise

        cls._callTestMethod = call

    watch(unittest.TestCase)
    watch(unittest.IsolatedAsyncioTestCase)

    class Proof(unittest.TestResult):
        proven = False

        def note(self, test):
            # unittest's stand-in for a file it couldn't import is a test too: not a proof.
            if id(test) in raised and type(test).__module__ != "unittest.loader":
                self.proven = True

        def addError(self, test, err):
            super().addError(test, err)
            self.note(test)

        def addFailure(self, test, err):
            super().addFailure(test, err)
            self.note(test)

        def addSubTest(self, test, subtest, err):
            super().addSubTest(test, subtest, err)
            if err is not None:  # subtests only exist inside a body
                self.proven = True

    result = Proof()
    suite, broken = load(paths)
    for trace in broken.values():  # says why nothing ran
        print(trace, file=sys.stderr)
    suite.run(result)
    if result.proven and not result.wasSuccessful():
        sys.__stdout__.write(chr(10) + "{_PROOF_MARK} " + nonce + chr(10))
        sys.__stdout__.flush()
        os._exit({PROVEN})
    sys.exit(10 + int(not result.wasSuccessful()))

run()
"""

SUITE_SCRIPT = f"""{_COMMON}
def run():
    nonce, paths = read_tag()
    passed, failed, broken, errors = set(), set(), set(), []

    class Results(unittest.TestResult):
        def bad(self, test, err):
            text = self._exc_info_to_string(err, test)
            errors.append(text)
            name = test.id()
            # A file that can't be imported becomes a stand-in test named after its module.
            if name.startswith("unittest.loader._FailedTest."):
                module = name.removeprefix("unittest.loader._FailedTest.")
                broken.add(module.replace(".", "/") + ".py")
                return
            fixture = re.fullmatch(r"(\\w+) \\(([\\w.]+)\\)", name)  # setUpClass, setUpModule
            if fixture and not isinstance(test, unittest.TestCase):
                parts = fixture[2].split(".")
                while parts and not os.path.isfile("/".join(parts) + ".py"):
                    parts.pop()
                failed.add("/".join(parts) + ".py::" + fixture[1] if parts else name)
                return
            failed.add(test_id(test))

        def addSuccess(self, test):
            passed.add(test_id(test))

        def addError(self, test, err):
            self.bad(test, err)

        def addFailure(self, test, err):
            self.bad(test, err)

        def addSubTest(self, test, subtest, err):
            if err is not None:
                self.bad(test, err)

        def addUnexpectedSuccess(self, test):
            failed.add(test_id(test))

    result = Results()
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        suite, unloaded = load(paths)
        suite.run(result)
    broken |= set(unloaded)
    errors += unloaded.values()
    pattern = r"(?m)^ModuleNotFoundError: No module named '([A-Za-z_]\\w*)"
    found = dict(
        code=1 if failed or broken else (0 if result.testsRun else 5),
        passed=sorted(passed - failed),
        failed=sorted(failed),
        broken=sorted(broken),
        missing=sorted(set(re.findall(pattern, chr(10).join(errors)))),
    )
    out = sys.__stdout__
    out.write(chr(10) + "{_MARK} " + nonce + " " + json.dumps(found) + chr(10))
    out.flush()
    os._exit(0)

run()
"""
