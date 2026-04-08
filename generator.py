from random import randint
from pathlib import Path

MIN_POINT_VALUE = 0
MAX_POINT_VALUE = 1000
FILE_NAME = 'instance.txt'
PROJECT_DIR = Path(__file__).resolve().parent


def ask_int(prompt: str) -> int:
    while True:
        s = input(prompt)
        try:
            value = int(s)
        except ValueError:
            print("Enter valid int")
            continue
        if value < 0:
            print("Enter unsigned value")
            continue
        return value


def generate_points(n: int) -> list[tuple[int, int]]:
    max_possible = (MAX_POINT_VALUE - MIN_POINT_VALUE + 1) ** 2
    if n > max_possible:
        raise ValueError(f"Requested number of unique points ({n}) exceeds max possible ({max_possible}).")

    points: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    while len(points) < n:
        x = randint(MIN_POINT_VALUE, MAX_POINT_VALUE)
        y = randint(MIN_POINT_VALUE, MAX_POINT_VALUE)
        pt = (x, y)
        if pt in seen:
            continue
        seen.add(pt)
        points.append(pt)
    return points


def print_points(points: list) -> None:
    for i, (x, y) in enumerate(points, start=1):
        print(f"{i} {x} {y}")


def write_points_to_file(noPoints: int, points: list, filename: str = FILE_NAME) -> None:
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(f"{noPoints}\n")
        for i, (x, y) in enumerate(points, start=1):
            f.write(f"{i} {x} {y}\n")


if __name__ == "__main__":
    no_points = ask_int("How many points do you want? ")
    points = generate_points(no_points)
    print_points(points)
    write_points_to_file(no_points, points)