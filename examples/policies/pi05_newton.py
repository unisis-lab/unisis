"""Run the official PI05 LIBERO checkpoint in Newton with the Steel CPU solver."""

from examples.policies.pi05_genesis import parse_args as _parse_args
from examples.policies.pi05_genesis import run_episode


def parse_args(argv=None):
    return _parse_args(argv, backend="newton")


def main():
    run_episode(parse_args())


if __name__ == "__main__":
    main()
