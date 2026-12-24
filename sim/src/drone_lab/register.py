"""Registers the tasks for the ``isaaclab`` command line when the project is not installed.

Put ``src`` on the ``PYTHONPATH`` and add ``--external_callback drone_lab.register.register_tasks``.
"""


def register_tasks() -> None:
    """Import the task packages. Returning None tells ``isaaclab`` that no argument was used up."""
    import drone_lab.tasks  # noqa: F401
