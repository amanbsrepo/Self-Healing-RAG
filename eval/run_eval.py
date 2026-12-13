from pathlib import Path
import sys


def main(argv: list[str] | None = None) -> int:
    # Keep direct script execution available from a source checkout.
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    from self_healing_rag.benchmark import main as run_benchmark

    return run_benchmark(argv)


if __name__ == "__main__":
    raise SystemExit(main())
