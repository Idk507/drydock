from pathlib import Path

import pytest

from drydock.sandbox import image as image_module
from drydock.sandbox.base import SandboxError
from drydock.sandbox.image import (
    build_image,
    built_image,
    checked,
    dockerfile,
    metadata,
    unlocked_requirements,
)


def test_only_hashed_wheels_are_installed_and_the_user_is_restored() -> None:
    recipe = dockerfile("drydock-sandbox")

    assert "--require-hashes --only-binary=:all:" in recipe
    assert recipe.rstrip().endswith("USER 1000:1000")


@pytest.mark.parametrize("line", ["-e .", "--index-url https://example.test", "./local", "/abs"])
def test_an_entry_that_is_not_a_package_is_refused(line: str) -> None:
    with pytest.raises(SandboxError):
        checked(f"idna==3.0 \\\n    --hash=sha256:00\n{line}\n")


def test_exported_packages_pass() -> None:
    text = "idna==3.0 ; sys_platform == 'linux' \\\n    --hash=sha256:00\n"

    assert checked(text) == text


async def test_a_project_without_a_lock_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SandboxError, match=r"uv\.lock"):
        await build_image(tmp_path)


def test_the_projects_name_and_version_are_recorded_without_building_it() -> None:
    folder, record = metadata('[project]\nname = "My-Tool"\nversion = "1.2.0"\n')

    assert folder == "my_tool-1.2.0.dist-info" and "Name: My-Tool" in record
    assert f"site-packages/{folder}/METADATA" in dockerfile("base", folder)


@pytest.mark.parametrize("project", ['name = "a/../b"\nversion = "1"', 'name = "a"'])
def test_an_odd_name_or_a_dynamic_version_records_nothing(project: str) -> None:
    assert metadata(f"[project]\n{project}\n") == ("", "")


def test_requirements_files_are_read_without_their_comments(tmp_path: Path) -> None:
    (tmp_path / "requirements.txt").write_text("idna>=3  # names\n\n# more\n", encoding="utf-8")
    (tmp_path / "requirements-dev.txt").write_text("six==1.17.0\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text('[project]\ndependencies = ["x"]\n', encoding="utf-8")

    assert unlocked_requirements(tmp_path) == "idna>=3\nsix==1.17.0\n"


def test_the_project_itself_and_the_other_listed_files_are_skipped(tmp_path: Path) -> None:
    (tmp_path / "requirements.txt").write_text("-e .\nidna\n", encoding="utf-8")
    (tmp_path / "requirements-dev.txt").write_text("-r requirements.txt\nsix\n", "utf-8")

    assert unlocked_requirements(tmp_path) == "idna\nsix\n"


def test_without_requirements_files_pyproject_is_read(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "a"\ndependencies = ["idna>=3"]\n'
        '[project.optional-dependencies]\nx = ["six"]\n'
        '[dependency-groups]\ndev = ["attrs", {include-group = "t"}]\nt = ["idna>=3"]\n',
        encoding="utf-8",
    )

    assert unlocked_requirements(tmp_path) == "attrs\nidna>=3\nsix\n"


@pytest.mark.parametrize(
    "line",
    [
        "-e ./lib",
        "-r other.txt",
        "--index-url https://example.test",
        "./local",
        "pkg @ https://example.test/p.whl",
        "git+https://example.test/p",
        "vendor/p.whl",
        "p.tar.gz",
        "idna==3.0 --hash=sha256:00",
        "idna \\",
        "idna==${V}",
    ],
)
def test_anything_but_a_named_package_is_refused(tmp_path: Path, line: str) -> None:
    (tmp_path / "requirements.txt").write_text(f"{line}\n", encoding="utf-8")

    with pytest.raises(SandboxError):
        unlocked_requirements(tmp_path)


def test_dependencies_only_the_build_knows_are_refused(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "a"\ndynamic = ["dependencies"]\n', encoding="utf-8"
    )

    with pytest.raises(SandboxError, match="dynamic"):
        unlocked_requirements(tmp_path)


async def test_an_unlocked_project_gets_hashed_wheels_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "requirements.txt").write_text("idna>=3\n", encoding="utf-8")
    calls: list[tuple[str, ...]] = []
    sent: list[str] = []

    async def fake(argv: tuple[str, ...], cwd: Path) -> str:
        calls.append(argv)
        if argv[0] == "docker":
            sent.append((cwd / "requirements.txt").read_text(encoding="utf-8"))
            return ""
        return "idna==3.10 \\\n    --hash=sha256:00\n"

    monkeypatch.setattr(image_module, "_run", fake)

    name = await build_image(tmp_path)

    assert {"--generate-hashes", "--only-binary=:all:", "--no-config"} <= set(calls[0])
    assert sent == ["idna==3.10 \\\n    --hash=sha256:00\n"]
    # Looking the image up resolves nothing, so a new release doesn't change its name.
    calls.clear()
    assert await built_image(tmp_path) == ""
    assert [argv[0] for argv in calls] == ["docker"] and name in calls[0]


@pytest.mark.parametrize(
    "entry", ["idna;\\n--no-binary=idna", "idna\\nsix", "idna;\\r--no-binary=idna"]
)
def test_one_entry_cannot_smuggle_in_a_second_line(tmp_path: Path, entry: str) -> None:
    """A `--no-binary` line would make uv build a source package, running its code on the host."""
    text = f'[project]\nname = "a"\ndependencies = ["{entry}"]\n'
    (tmp_path / "pyproject.toml").write_text(text, encoding="utf-8")

    with pytest.raises(SandboxError):
        unlocked_requirements(tmp_path)
