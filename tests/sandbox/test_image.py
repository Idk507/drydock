from pathlib import Path

import pytest

from drydock.sandbox.base import SandboxError
from drydock.sandbox.image import build_image, checked, dockerfile, metadata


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
