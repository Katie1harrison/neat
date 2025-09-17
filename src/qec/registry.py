"""
registry for QECC factories.
"""

import inspect
from pathlib import Path

REGISTRY = {}


def register(func):
    """Decorator to register a QECC factory by 'folder/func' key."""
    file_path = Path(inspect.getfile(func)).resolve()
    folder = file_path.parent
    folder_name = "/".join(folder.parts[-2:])
    func_name = func.__name__

    key = f"{folder_name}/{func_name}"
    REGISTRY[key] = func
    return func
