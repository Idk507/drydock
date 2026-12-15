from drydock.core.diff import parse_diff

DIFF = """diff --git a/src/app.py b/src/app.py
index 111..222 100644
--- a/src/app.py
+++ b/src/app.py
@@ -1,3 +1,4 @@
 import os
--- old sql comment
+++ new sql comment
+added()
 keep
diff --git a/new file.txt b/new file.txt
new file mode 100644
--- /dev/null
+++ b/new file.txt\t
@@ -0,0 +1 @@
+hello
\\ No newline at end of file
diff --git a/gone.py b/gone.py
deleted file mode 100644
--- a/gone.py
+++ /dev/null
@@ -1 +0,0 @@
-bye
diff --git a/old.py b/moved.py
similarity index 100%
rename from old.py
rename to moved.py
diff --git a/logo.png b/logo.png
index 333..444 100644
Binary files a/logo.png and b/logo.png differ
"""


def test_each_file_is_read_with_its_status() -> None:
    files = parse_diff(DIFF)

    assert [(f.path, f.status) for f in files] == [
        ("src/app.py", "modified"),
        ("new file.txt", "added"),
        ("gone.py", "deleted"),
        ("moved.py", "renamed"),
        ("logo.png", "modified"),
    ]
    assert files[3].old_path == "old.py" and files[3].touches("old.py")


def test_added_lines_carry_new_file_numbers() -> None:
    app = parse_diff(DIFF)[0]

    assert app.added == ((2, "++ new sql comment"), (3, "added()"))
    assert app.commentable == {1, 2, 3, 4}
    assert "--- old sql comment" in app.patch


def test_plain_diffs_without_a_git_header_and_crlf_work() -> None:
    plain = (
        "--- a/x\r\n+++ b/x\r\n@@ -1 +1 @@\r\n-a\r\n+b\r\n"
        "--- a/y\r\n+++ b/y\r\n@@ -0,0 +1 @@\r\n+c\r\n"
    )

    assert [(f.path, f.added) for f in parse_diff(plain)] == [
        ("x", ((1, "b"),)),
        ("y", ((1, "c"),)),
    ]


def test_quoted_non_ascii_names_are_decoded() -> None:
    quoted = 'diff --git "a/caf\\303\\251.py" "b/caf\\303\\251.py"\nnew file mode 100644\n'

    assert parse_diff(quoted)[0].path == "café.py"


def test_text_that_is_not_a_diff_gives_nothing() -> None:
    assert parse_diff("just a note\n") == ()
