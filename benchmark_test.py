import os
from main import AntColonyOptimizer

# ==========================================================
# 1. WPISZ TUTAJ SWOJE POBRANE PLIKI I ICH ZNANE OPTIMA
# ==========================================================
BENCHMARKS = {
    #"bayg29.txt": 9074,
    #"berlin52.txt": 7542,
    #"bier127.txt": 118282,
    #"tsp250.txt": 21282,
    #"tsp500.txt": 95156.35,
    #"tsp1000.txt": 28177.32,
    #"eli51.txt": 426,
    #"st70.txt": 675,
    #"kroA100.txt": 21282,
}


def read_tsplib_file(filepath: str) -> list[tuple[float, float]]:
    """Odczytuje współrzędne z TSPLIB oraz formatów uczelnianych (z ID lub bez ID)"""
    points = []
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # Sprawdzamy czy to oficjalny format TSPLIB (szukamy nagłówka)
    if any("NODE_COORD_SECTION" in line for line in lines):
        reading_nodes = False
        for line in lines:
            line = line.strip()
            if line == "EOF": break
            if line == "NODE_COORD_SECTION":
                reading_nodes = True
                continue
            if reading_nodes:
                parts = line.split()
                if len(parts) >= 3:
                    try:
                        points.append((float(parts[1]), float(parts[2])))
                    except ValueError:
                        pass
    else:
        # Uproszczony format uczelniany (pomijamy pierwszą linię - liczbę N)
        for line in lines[1:]:
            parts = line.split()
            # Format: ID X Y (3 kolumny)
            if len(parts) >= 3:
                try:
                    points.append((float(parts[1]), float(parts[2])))
                except ValueError:
                    pass
            # Format: X Y (2 kolumny - np. bayg29.txt)
            elif len(parts) == 2:
                try:
                    points.append((float(parts[0]), float(parts[1])))
                except ValueError:
                    pass

    if not points:
        print(f"UWAGA: Pusta lista punktów dla pliku {filepath}!")

    return points

def run_experiments():
    names = []
    errors = []

    print(f"| {'Instancja':<15} | {'Optimum':<10} | {'Twój Wynik':<10} | {'Błąd Wzgl.':<10} |")
    print("-" * 57)

    for filename, optimum in BENCHMARKS.items():
        filepath = os.path.join("instances", filename)
        if not os.path.exists(filepath):
            print(f"| {filename:<15} | BRAK PLIKU W FOLDERZE 'instances'! |")
            continue

        points = read_tsplib_file(filepath)

        # Uruchamiamy ACO+2opt (30 mrówek, 50 iteracji daje świetne wyniki i działa szybko)
        aco = AntColonyOptimizer(points, ants=30, iterations=50, rng_seed=42)

        # Wywołujemy run z ukrytymi wykresami
        _, best_dist = aco.run(show_plots=False)

        # Obliczanie błędu względnego w procentach
        error_percent = ((best_dist - optimum) / optimum) * 100

        # Jeśli różnica wynika tylko z zaokrągleń (float vs int), błąd może wyjść minimalnie ujemny, zerujemy go:
        error_percent = max(0.0, error_percent)

        names.append(filename.replace('.tsp', ''))
        errors.append(error_percent)

        print(f"| {filename:<15} | {optimum:<10} | {best_dist:<10.2f} | {error_percent:>8.2f}% |")

    # ==========================================================
    # 2. RYSOWANIE WYKRESU SŁUPKOWEGO
    # ==========================================================
    if errors:
        plt.figure(figsize=(12, 6))
        bars = plt.bar(names, errors, color='royalblue', edgecolor='black')

        plt.title('Błąd względny algorytmu ACO+2opt dla instancji TSPLIB', fontweight='bold', fontsize=14)
        plt.xlabel('Nazwa instancji (Problem)', fontsize=12)
        plt.ylabel('Błąd względny [%] (mniej = lepiej)', fontsize=12)

        # Dodanie etykiet z procentami bezpośrednio nad słupkami
        for bar in bars:
            yval = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2, yval + (max(errors) * 0.02 + 0.1),
                     f"{yval:.2f}%", ha='center', va='bottom', fontsize=10, fontweight='bold')

        # Kosmetyka wykresu
        plt.ylim(0, max(errors) * 1.3 if max(errors) > 0 else 5)
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    run_experiments()