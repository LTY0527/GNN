from src.config import parse_args
from src.engine import run_experiment


def main() -> None:
    config = parse_args()
    run_experiment(config)


if __name__ == "__main__":
    main()

