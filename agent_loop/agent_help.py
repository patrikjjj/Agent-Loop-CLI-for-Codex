from . import loop


def main(argv: list[str] | None = None) -> int:
    if argv:
        return loop.main(["help", *argv])
    return loop.main(["help"])
