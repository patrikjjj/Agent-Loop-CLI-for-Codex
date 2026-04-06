import os


def native_command(name: str) -> str:
    return f"{name}.cmd" if os.name == "nt" else name
