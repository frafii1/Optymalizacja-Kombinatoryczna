from random import randint, seed as random_seed
from pathlib import Path

MIN_POINT_VALUE = 0
MAX_POINT_VALUE = 1000
FILE_NAME = "instance.txt"
PROJECT_DIR = Path(__file__).resolve().parent


def ask_int(prompt: str, min_val: int = 0) -> int:
    """Pyta użytkownika o liczbę całkowitą >= min_val."""
    while True:
        s = input(prompt).strip()
        try:
            value = int(s)
        except ValueError:
            print("Błąd: podaj prawidłową liczbę całkowitą.")
            continue
        if value < min_val:
            print(f"Błąd: wartość musi być >= {min_val}.")
            continue
        return value


def generate_points(
    n: int,
    min_val: int = MIN_POINT_VALUE,
    max_val: int = MAX_POINT_VALUE,
    rng_seed: int | None = None,
) -> list[tuple[int, int]]:
    """
    Generuje n unikalnych punktów (x, y) z zakresu [min_val, max_val].

    Parameters
    ----------
    n        : liczba punktów
    min_val  : minimalna wartość współrzędnej
    max_val  : maksymalna wartość współrzędnej
    rng_seed : ziarno generatora losowego (None = losowe)

    Raises
    ------
    ValueError : jeśli n < 3 lub n przekracza liczbę unikalnych punktów w siatce
    """
    if n < 3:
        raise ValueError(f"Minimalna liczba miast to 3, podano {n}.")

    max_possible = (max_val - min_val + 1) ** 2
    if n > max_possible:
        raise ValueError(
            f"Żądana liczba unikalnych punktów ({n}) przekracza maksymalną możliwą ({max_possible})."
        )

    if rng_seed is not None:
        random_seed(rng_seed)

    points: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    while len(points) < n:
        pt = (randint(min_val, max_val), randint(min_val, max_val))
        if pt in seen:
            continue
        seen.add(pt)
        points.append(pt)
    return points


def write_points_to_file(
    points: list[tuple[int, int]],
    filename: str | Path = FILE_NAME,
) -> Path:
    """
    Zapisuje punkty do pliku w formacie:
        <liczba_punktów>
        <id> <x> <y>
        ...

    Zwraca ścieżkę do zapisanego pliku.
    """
    path = Path(filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{len(points)}\n")
        for i, (x, y) in enumerate(points, start=1):
            f.write(f"{i} {x} {y}\n")
    return path


def load_points_from_file(filename: str | Path) -> list[tuple[float, float]]:
    """
    Wczytuje punkty z pliku tekstowego (format TSP lub własny).
    Obsługuje zarówno int, jak i float.

    Raises
    ------
    FileNotFoundError : jeśli plik nie istnieje
    ValueError        : jeśli plik zawiera mniej niż 3 punkty
    """
    path = Path(filename)
    if not path.exists():
        raise FileNotFoundError(f"Nie znaleziono pliku: '{filename}'.")

    lines = path.read_text(encoding="utf-8").splitlines()
    points: list[tuple[float, float]] = []

    for line in lines[1:]:  # pomijamy pierwszą linię (liczba punktów)
        parts = line.split()
        if len(parts) < 3:
            continue
        try:
            x, y = float(parts[1]), float(parts[2])
            points.append((x, y))
        except ValueError:
            continue

    if len(points) < 3:
        raise ValueError(
            f"Plik '{filename}' zawiera za mało punktów ({len(points)}), wymagane minimum 3."
        )
    return points


def verify_file(filename: str | Path = FILE_NAME) -> dict:
    """
    Weryfikuje plik instancji: sprawdza liczbę punktów, unikalność i spójność.

    Zwraca słownik z polami: count, unique, requested, ok
    """
    path = Path(filename)
    if not path.exists():
        raise FileNotFoundError(f"Nie znaleziono pliku: '{filename}'.")

    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError("Plik jest pusty.")

    try:
        requested = int(lines[0])
    except ValueError as e:
        raise ValueError(f"Nie można sparsować pierwszej linii jako int: {e}") from e

    pairs: list[tuple[float, float]] = []
    for line in lines[1:]:
        parts = line.split()
        if len(parts) < 3:
            continue
        try:
            pairs.append((float(parts[1]), float(parts[2])))
        except ValueError:
            continue

    result = {
        "count": len(pairs),
        "unique": len(set(pairs)),
        "requested": requested,
        "ok": len(pairs) == len(set(pairs)) == requested,
    }
    return result


def print_points(points: list[tuple]) -> None:
    for i, (x, y) in enumerate(points, start=1):
        print(f"{i:>4}  {x:>8}  {y:>8}")


# ---------------------------------------------------------------------------
# Punkt wejścia
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    n = ask_int("Ile miast wygenerować? (min. 3): ", min_val=3)

    seed_input = input("Ziarno losowości (Enter = losowe): ").strip()
    rng_seed = int(seed_input) if seed_input.lstrip("-").isdigit() else None

    points = generate_points(n, rng_seed=rng_seed)
    print_points(points)

    out_path = write_points_to_file(points)
    print(f"\nZapisano {n} punktów do pliku: {out_path}")

    info = verify_file(out_path)
    print(
        f"Weryfikacja: count={info['count']}, unique={info['unique']}, "
        f"requested={info['requested']}, {'OK' if info['ok'] else 'NIEZGODNOŚĆ'}"
    )