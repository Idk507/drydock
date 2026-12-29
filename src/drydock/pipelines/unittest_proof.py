"""`proof.py`'s two scripts for a project that uses `unittest`.

Same rules: unittest is imported before the repo is importable, the tag is read and deleted
before any repo code runs, and the report is in the same shape. A test's id is
`path/to/test_file.py::Class.method`, so `verify` and `forgery` read it as they read pytest's.
"""

from drydock.pipelines.proof import _MARK, _PROOF_MARK, PROVEN

# Shared by both scripts.
_COMMON = """
import contextlib, io, json, os, re, sys, unittest  # before the repo is on sys.path

def test_id(test):
    cls = type(test)
    file = getattr(sys.modules.get(cls.__module__), "__file__", None)
    if file is None:
        return test.id()
    path = os.path.relpath(file).replace(os.sep, "/")
    return path + "::" + cls.__qualname__ + "." + test._testMethodName

def load(paths):
    loader = unittest.TestLoader()
    if not paths:
        return loader.discover(".", pattern="test*.py", top_level_dir=".")
    names = []
    for path in paths:
        file, _, rest = path.partition("::")
        name = file.removesuffix(".py").replace("/", ".")
        names.append(name + "." + rest if rest else name)
    return loader.loadTestsFromNames(names)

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
    load(paths).run(result)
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
        load(paths).run(result)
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
