"""Tests for drydock.core.trace. All "keys" are built at runtime and fake."""

from pathlib import Path

import pytest

from drydock.core.messages import ToolCall
from drydock.core.trace import REDACTED, Tracer, new_run_id, read_trace, redact


def test_redacts_known_values_and_key_shapes() -> None:
    fake = "nvapi-" + "A" * 24

    assert redact(f"a {fake} b") == f"a {REDACTED} b"
    assert redact("token=hunter2-hunter2", ["hunter2-hunter2"]) == f"token={REDACTED}"
    assert redact("plain text", ["", "absent"]) == "plain text"


def test_redacts_a_whole_private_key() -> None:
    dashes, label = "-" * 5, "PRIVATE KEY"  # assembled so the secret scan ignores it
    block = f"{dashes}BEGIN {label}{dashes}\nabc\ndef\n{dashes}END {label}{dashes}"

    assert redact(f"x {block} y") == f"x {REDACTED} y"


def test_events_are_appended_as_redacted_json(tmp_path: Path) -> None:
    fake = "sk-ant-" + "B" * 24
    tracer = Tracer.for_run(tmp_path, "r1", secrets=["s3cret-value"])
    call = ToolCall(id="c", name="fs.read", arguments={"path": "s3cret-value.txt"})

    tracer.event("one", text=f"key {fake}", calls=(call,))
    tracer.event("two", n=2)

    assert tracer.path == tmp_path / "r1" / "trace.jsonl"
    raw = tracer.path.read_text(encoding="utf-8")
    assert fake not in raw and "s3cret-value" not in raw
    events = read_trace(tracer.path)
    assert [e["kind"] for e in events] == ["one", "two"]
    assert events[0]["calls"][0]["arguments"]["path"] == f"{REDACTED}.txt"


def test_a_torn_last_line_is_ignored(tmp_path: Path) -> None:
    path = tmp_path / "t.jsonl"
    path.write_text('{"kind": "a"}\n{"kind": "b', encoding="utf-8")

    assert [e["kind"] for e in read_trace(path)] == ["a"]


def test_no_path_means_no_writing() -> None:
    Tracer().event("ignored")


def test_run_ids_differ() -> None:
    assert new_run_id() != new_run_id()


def test_a_private_key_is_removed_in_any_layout_without_eating_what_follows() -> None:
    begin, end = "-----BEGIN RSA " + "PRIVATE KEY-----", "-----END RSA PRIVATE KEY-----"
    body = "MIIEowIBAAKCAQEA0123456789abcdef\nZm9vYmFy+/8=\n"

    for text in (
        f"{begin}\n{body}{end}\nafter()",
        f"{begin}\\nMIIEowIBAAKCAQEA\\n{end}\\nafter()",
        f"+{begin}\n+MIIEowIBAAKCAQEA\n+{end}\n after()",
        f"{begin}\nProc-Type: 4,ENCRYPTED\n\n{body}after()",
    ):
        cleaned = redact(text, keep_lines=True)
        assert "MIIE" not in cleaned and "after()" in cleaned, text
        assert cleaned.count("\n") == text.count("\n")

    assert "os.system(x)" in redact(f"m = '{begin}'\nos.system(x)\n")


@pytest.mark.parametrize(
    "prefix",
    [
        "ASIA",
        "gsk_",
        "lsv2_pt_",
        "xoxe-",
        "sk_live_",
        "rk_live_",
        "glpat-",
        "npm_",
        "pypi-AgEIcHlwaS5vcmc",
        "hooks.slack.com/services/T0AB/B0CD/",
    ],
)
def test_more_common_key_shapes_are_redacted(prefix: str) -> None:
    # Built here, so the repository's own secret check sees no key.
    key = prefix + ("Q7" * 30)[: 16 if prefix == "ASIA" else 36]

    assert redact(f"a {key} b") == f"a {REDACTED} b"


def test_a_send_grid_key_is_redacted() -> None:
    key = ".".join(("SG", "Q7" * 11, "Q7" * 21))

    assert redact(f"a {key} b") == f"a {REDACTED} b"
