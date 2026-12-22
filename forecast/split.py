from dataclasses import dataclass

from forecast import config


@dataclass(frozen=True)
class SplitBounds:
    validation_start: int
    test_start: int
    size: int


def chronological_split(size):
    test_start = int(size * (1 - config.TEST_FRACTION))
    validation_start = int(test_start * (1 - config.VALIDATION_FRACTION))
    return SplitBounds(validation_start=validation_start, test_start=test_start, size=size)
