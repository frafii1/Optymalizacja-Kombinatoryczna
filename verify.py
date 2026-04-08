"""
verify.py — weryfikacja pliku instancji TSP.

Można uruchomić jako samodzielny skrypt:
    python verify.py [nazwa_pliku]

lub zaimportować funkcję verify_file() z generator.py do innych modułów.
"""

import sys
from generator import verify_file, FILE_NAME, PROJECT_DIR


def main(filename: str | None = None) -> None:
    if filename is None:
        # Przyjmij domyślny plik lub podany jako argument CLI
        if len(sys.argv) > 1:
            filename = sys.argv[1]
        else:
            filename = PROJECT_DIR / FILE_NAME

    print(f"Weryfikacja pliku: {filename}")
    print("-" * 40)

    try:
        info = verify_file(filename)
    except (FileNotFoundError, ValueError) as e:
        print(f"Błąd: {e}")
        sys.exit(1)

    print(f"  Wierszy z punktami : {info['count']}")
    print(f"  Unikalnych punktów : {info['unique']}")
    print(f"  Zadeklarowanych    : {info['requested']}")
    print("-" * 40)

    if info["ok"]:
        print("  Status: OK ✓")
    else:
        print("  Status: NIEZGODNOŚĆ ✗")
        if info["count"] != info["requested"]:
            print(f"  → Oczekiwano {info['requested']} punktów, wczytano {info['count']}.")
        if info["count"] != info["unique"]:
            dupes = info["count"] - info["unique"]
            print(f"  → Znaleziono {dupes} duplikat(ów).")
        sys.exit(1)


if __name__ == "__main__":
    main()