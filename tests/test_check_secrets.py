"""Tests for scripts/check_secrets.py, in a throwaway git repo (no network, no real keys)."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_secrets.py"


def load_script():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location("check_secrets", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    run(tmp_path, "init", "-q")
    run(tmp_path, "config", "user.email", "t@example.com")
    run(tmp_path, "config", "user.name", "t")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def commit(repo: Path, name: str, content: str) -> str:
    (repo / name).write_text(content, encoding="utf-8")
    run(repo, "add", "-f", name)
    run(repo, "commit", "-qm", "c")
    return run(repo, "rev-parse", "HEAD")


def test_a_clean_commit_passes(repo: Path) -> None:
    sha = commit(repo, "a.txt", "nothing secret here\n")

    assert load_script().findings_for(sha) == []


def test_a_key_shaped_string_is_reported_without_its_value(repo: Path) -> None:
    fake = "nvapi-" + "A" * 24  # built at runtime, and not a real key
    sha = commit(repo, "settings.txt", f"key={fake}\n")

    problems = load_script().findings_for(sha)

    assert problems == ["NVIDIA key in settings.txt"]
    assert fake not in "".join(problems)


def test_an_env_file_is_reported_but_the_template_is_not(repo: Path) -> None:
    commit(repo, ".env.example", "KEY=\n")
    sha = commit(repo, ".env", "KEY=\n")

    assert load_script().findings_for(sha) == ["env file in the push: .env"]


def test_tree_mode_scans_tracked_files(repo: Path) -> None:
    fake = "sk-ant-" + "B" * 24  # built at runtime, and not a real key
    commit(repo, "ok.txt", "fine\n")
    commit(repo, "leak.txt", f"{fake}\n")

    assert load_script().tree_findings() == ["Anthropic key in leak.txt"]


def test_project_prefixed_openai_keys_are_found(repo: Path) -> None:
    fake = "sk-proj-" + "C" * 40  # built at runtime, and not a real key
    sha = commit(repo, "k.txt", f"{fake}\n")

    assert load_script().findings_for(sha) == ["OpenAI-style key in k.txt"]


def test_range_scan_catches_a_key_added_then_removed(repo: Path) -> None:
    fake = "nvapi-" + "D" * 24  # built at runtime, and not a real key
    base = commit(repo, "a.txt", "ok\n")
    commit(repo, "b.txt", f"{fake}\n")
    commit(repo, "b.txt", "removed\n")

    assert load_script().tree_findings() == []  # gone from the final tree...
    assert load_script().scan_log(f"{base}..HEAD") == ["NVIDIA key in b.txt"]  # ...not history


# Fake values are joined at runtime so that this file passes its own scan.
FAKE = "s3cr3t" + "-v4lue"


@pytest.mark.parametrize(
    ("path", "line"),
    [
        ("a.py", f'password = "{FAKE}"'),
        ("a.py", f"DB_PASSWORD: str = '{FAKE}'"),
        ("a.py", f'connect(api_key="{FAKE}")'),
        ("a.py", f'TOKEN = SecretStr("{FAKE}")'),
        ("a.py", f'os.environ["CLIENT_SECRET"] = "{FAKE}"'),
        ("a.json", f'  "secret": "{FAKE}",'),
        ("a.js", f"const apiKey = `{FAKE}`;"),
        ("compose.yml", f"      POSTGRES_PASSWORD: {FAKE}"),
        ("compose.yml", f"  - POSTGRES_PASSWORD={FAKE}"),
        ("app.ini", f"password = {FAKE}"),
        ("run.sh", f"export GITHUB_TOKEN={FAKE}"),
        ("README.md", f"docker run -e MYSQL_ROOT_PASSWORD={FAKE} mysql"),
        ("a.py", 'password = "pass' + 'word"'),  # secret-scan: allow
    ],
)
def test_literal_secrets_are_found(path: str, line: str) -> None:
    assert load_script().line_findings(path, line) == ["hardcoded password or secret"]


@pytest.mark.parametrize(
    ("path", "line"),
    [
        ("a.py", 'password = os.environ["DB_PASSWORD"]'),
        ("a.py", "token = settings.github_token"),
        ("a.py", "api_key: SecretStr | None = None"),
        ("a.py", 'password = ""'),
        ("a.py", 'password = "<your password>"'),
        ("a.py", 'api_key = "your-api-key"'),
        ("a.py", 'secret = "changeme"'),
        ("a.py", 'token = "${GITHUB_TOKEN}"'),
        ("a.py", 'key_env_api_key = "NVIDIA_API_KEY"'),
        ("a.py", 'max_tokens = "100000"'),
        ("a.py", 'password_file = "/run/secrets/db"'),
        ("a.yml", "POSTGRES_PASSWORD: ${POSTGRES_PASSWORD}"),
        ("a.yml", "  password: ${{ secrets.DB }}"),
        ("a.yml", "  id-token: write"),
        (".env.example", "OPENAI_API_KEY="),
        ("a.sh", "PWD=/home/someone"),
        ("a.md", "password: the one you chose"),
        ("a.py", 'url = f"postgres://{user}:{password}@db/app"'),
        ("a.md", "postgres://user:password@localhost/db"),
        ("a.yml", "url: redis://:${REDIS_PASSWORD}@cache:6379"),
        ("a.py", f'password = "{FAKE}"  # secret-scan: allow'),
    ],
)
def test_placeholders_and_references_pass(path: str, line: str) -> None:
    assert load_script().line_findings(path, line) == []


@pytest.mark.parametrize("scheme", ["postgres", "mongodb+srv", "redis", "https", "amqp"])
def test_a_password_in_a_url_is_found(scheme: str) -> None:
    line = f"DATABASE_URL={scheme}://admin:{FAKE}@db.internal/app"

    assert load_script().line_findings(".env.sample", line) == ["password in a URL"]


@pytest.mark.parametrize(
    ("kind", "fake"),
    [
        ("Google API key", "AIza" + "a" * 35),
        ("Groq key", "gsk_" + "a" * 40),
        ("AWS access key", "AKIA" + "A" * 16),
        ("LangSmith key", "lsv2_pt_" + "a" * 32),
        ("Slack token", "xoxb-" + "1" * 24),
    ],
)
def test_provider_keys_are_found_even_when_marked(kind: str, fake: str) -> None:
    assert load_script().line_findings("a.txt", f"{fake}  # secret-scan: allow") == [kind]


def test_history_scan_reports_names_never_values(repo: Path) -> None:
    sha = commit(repo, "my config.yml", f"password: {FAKE}\n")

    assert load_script().findings_for(sha) == ["hardcoded password or secret in my config.yml"]


def test_a_secret_typed_while_resolving_a_merge_is_found(repo: Path) -> None:
    base = commit(repo, "a.txt", "one\n")
    run(repo, "checkout", "-qb", "side")
    commit(repo, "a.txt", "side\n")
    run(repo, "checkout", "-qb", "other", base)
    commit(repo, "a.txt", "other\n")
    subprocess.run(["git", "-C", str(repo), "merge", "-q", "side"], capture_output=True)
    commit(repo, "a.txt", f'password = "{FAKE}"\n')

    assert load_script().scan_log("HEAD") == ["hardcoded password or secret in a.txt"]


def test_a_git_failure_blocks(repo: Path) -> None:
    script = load_script()

    with pytest.raises(script.GitError):
        script.scan_log("no-such-ref")


@pytest.mark.parametrize("prefix", ["f", "rf", "Rb"])
def test_a_prefixed_string_is_still_a_literal(prefix: str, tmp_path: Path) -> None:
    repo = tmp_path / "r"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    value = "Zq9!" + "vT4kLm2x"
    (repo / "a.py").write_text(f'password = {prefix}"{value}"\n', encoding="utf-8")
    (repo / "b.py").write_text('token = f"{self.prefix}-{n}"\n', encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)

    script = Path(__file__).parents[1] / "scripts" / "check_secrets.py"
    done = subprocess.run(
        [sys.executable, str(script), "--tree"], cwd=repo, capture_output=True, text=True
    )

    assert done.returncode == 1 and "a.py" in done.stderr and "b.py" not in done.stderr
    assert value not in done.stdout + done.stderr


def test_only_a_name_that_says_what_it_holds_is_a_reference() -> None:
    script = load_script()

    assert script.is_placeholder("NVIDIA_API_KEY")
    assert not script.is_placeholder("FZP3_TYR7_QP0F")


@pytest.mark.parametrize("wrap", ['("{}")', 'SecretStr(("{}"))'])
def test_a_parenthesized_literal_is_still_a_literal(wrap: str, tmp_path: Path) -> None:
    repo = tmp_path / "r"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    value = "Zq9!" + "vT4kLm2x"
    (repo / "a.py").write_text(f"password = {wrap.format(value)}\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)

    done = subprocess.run(
        [sys.executable, str(SCRIPT), "--tree"], cwd=repo, capture_output=True, text=True
    )

    assert done.returncode == 1 and value not in done.stdout + done.stderr
