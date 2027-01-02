"""`drydock steer`: send a note to a running `drydock fix --steerable`.

It takes no run lock: the running command holds that one.
"""

from typing import Annotated, Never

import typer
from pydantic import SecretStr, ValidationError

from drydock.config import Settings
from drydock.core.blackboard import RunState, Stage
from drydock.core.steering import add_note
from drydock.core.trace import redact

# Where some agent may still take a turn.
_GOING: tuple[Stage, ...] = (
    "INTAKE",
    "TRIAGED",
    "EXPLORED",
    "LOCALIZED",
    "REPRODUCED",
    "FIXING",
)


def register_steer(app: typer.Typer) -> None:
    app.command()(steer)


def steer(
    run_id: Annotated[str, typer.Argument(help="The run, as `fix --steerable` named it")],
    note: Annotated[str, typer.Argument(help="What the agent should know")],
) -> None:
    """Tell a running `fix --steerable` something. The agent at work reads it before its next
    model call. It is advice: it cannot get a test or a fix past the checks."""
    try:
        settings = Settings()
    except ValidationError as error:
        _fail(str(error))
    state = settings.runs_dir / run_id / "state.json"
    if not run_id.replace("-", "").isalnum() or not state.is_file():
        _fail(f"no saved run {run_id!r} in {settings.runs_dir}")
    values = (getattr(settings, name) for name in type(settings).model_fields)
    secrets = [v.get_secret_value() for v in values if isinstance(v, SecretStr)]
    try:
        # Read only: opening the board would save it, over what the run is writing.
        stage = RunState.model_validate_json(state.read_text(encoding="utf-8")).stage
        if stage not in _GOING:
            _fail(f"that run is over ({stage})")
        add_note(settings.runs_dir, run_id, redact(note, secrets))
    except (OSError, ValueError) as error:
        _fail(redact(str(error), secrets))
    typer.echo("Note saved. A `fix --steerable` run reads it before its next model call.")


def _fail(message: str) -> Never:
    typer.echo(f"Error: {message}", err=True)
    raise typer.Exit(2)
