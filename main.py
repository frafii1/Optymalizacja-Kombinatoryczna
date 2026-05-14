"""
main.py — Problem Komiwojażera rozwiązywany algorytmem ACO + 2-opt.

Zmiany względem poprzedniej wersji:
- Poprawiony 2-opt: pełne przeszukiwanie par bez przedwczesnego break
- Greedy TSP używany jako baseline i do inicjalizacji feromonów
- Mrówki startują z LOSOWYCH miast (lepsza eksploracja grafu)
- Normalizacja feromonów (clipping) zapobiegająca nieograniczonemu wzrostowi
- Reprodukowalność wyników przez parametr rng_seed
- steps_to_plot bez duplikatów (użycie zbioru)
- Wczytywanie punktów przeniesione do generator.py (DRY)
"""

import math
import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines

from generator_test import generate_points, load_points_from_file


# ---------------------------------------------------------------------------
# Macierz odległości
# ---------------------------------------------------------------------------

def calculate_distance_matrix(points: list[tuple]) -> np.ndarray:
    n = len(points)
    pts = np.array(points, dtype=float)
    # Wektoryzowane obliczenie — szybsze niż podwójna pętla
    diff = pts[:, np.newaxis, :] - pts[np.newaxis, :, :]
    matrix = np.sqrt((diff ** 2).sum(axis=2))
    return matrix


# ---------------------------------------------------------------------------
# Algorytm zachłanny (baseline)
# ---------------------------------------------------------------------------

def greedy_tsp(dist_matrix: np.ndarray) -> tuple[list[int], float]:

    #Zachłanny algorytm najbliższego sąsiada startujący z miasta 0.
    n = len(dist_matrix)
    unvisited = set(range(1, n))
    route = [0]
    current = 0
    total = 0.0

    while unvisited:
        # nieodwiedzone miasto o minimalnej odległości
        next_city = min(unvisited, key=lambda c: dist_matrix[current][c])
        total += dist_matrix[current][next_city]
        route.append(next_city)
        unvisited.remove(next_city)
        current = next_city

    total += dist_matrix[current][route[0]]
    return route, total


# ---------------------------------------------------------------------------
# Klasa ACO
# ---------------------------------------------------------------------------

class AntColonyOptimizer:
    def __init__(
        self,
        points: list[tuple],
        ants: int = 10,
        alpha: float = 1.0,
        beta: float = 2.0,
        rho: float = 0.1,
        q: float = 1000.0,
        iterations: int = 50,
        pheromone_min: float = 0.01,
        pheromone_max: float = 100.0,
        candidate_count: int | None = None,
        local_search_ants: int | None = None,
        local_search_interval: int | None = None,
        two_opt_passes: int | None = None,
        rng_seed: int | None = None,
    ):
        self.points = points
        self.n = len(points)
        self.dist_matrix = calculate_distance_matrix(points)

        # Parametry ACO
        self.ants = ants
        self.alpha = alpha          # waga feromonów
        self.beta = beta            # waga heurystyki (1/d)
        self.rho = rho              # współczynnik parowania
        self.q = q                  # stała depozycji feromonów
        self.pheromone_min = pheromone_min
        self.pheromone_max = pheromone_max
        self.iterations = iterations
        self.candidate_count = candidate_count or min(20 if self.n >= 400 else 25, max(10, self.n // 20))
        if local_search_ants is None:
            if self.n >= 400:
                default_local_search = max(1, min(self.ants, self.ants // 6))
            else:
                default_local_search = max(1, min(self.ants, self.ants // 3))
            self.local_search_ants = default_local_search
        else:
            self.local_search_ants = local_search_ants
        self.local_search_interval = local_search_interval or (2 if self.n >= 400 else 1)
        self.two_opt_passes = two_opt_passes or (2 if self.n >= 400 else 3 if self.n >= 200 else 10)

        if rng_seed is not None:
            random.seed(rng_seed)
            np.random.seed(rng_seed)

        # Inicjalizacja feromonów wzmocniona rozwiązaniem zachłannym
        greedy_route, greedy_dist = greedy_tsp(self.dist_matrix)
        improved_greedy_route = self.apply_2_opt(
            greedy_route, max_passes=max(5, self.two_opt_passes)
        )
        improved_greedy_dist = self.route_dist(improved_greedy_route)
        self.greedy_route = improved_greedy_route
        self.greedy_dist = improved_greedy_dist
        init_pheromone = self.q / improved_greedy_dist
        self.pheromone = np.full((self.n, self.n), init_pheromone)
        np.fill_diagonal(self.pheromone, 0.0)

        # Macierz heurystyczna (1/d), unikamy dzielenia przez 0
        with np.errstate(divide="ignore"):
            self.eta = np.where(self.dist_matrix > 0, 1.0 / self.dist_matrix, 0.0)

        self.nearest_neighbors = np.argsort(
            self.dist_matrix, axis=1
        )[:, 1 : self.candidate_count + 1]

        self.best_route: list[int] = improved_greedy_route
        self.best_dist: float = improved_greedy_dist

    # ------------------------------------------------------------------
    # Budowanie trasy przez mrówkę
    # ------------------------------------------------------------------

    def build_route(self) -> list[int]:
        """Mrówka buduje trasę probabilistycznie, startując z losowego miasta."""
        start = random.randint(0, self.n - 1)
        route = [start]

        # POPRAWKA inicjalizujemy pełną listę i usuwamy z niej wylosowany start
        unvisited = set(range(self.n))
        unvisited.remove(start)

        current = start
        while unvisited:
            candidates = [
                int(city) for city in self.nearest_neighbors[current] if int(city) in unvisited
            ]
            if not candidates:
                candidates = list(unvisited)

            tau = self.pheromone[current][candidates] ** self.alpha
            eta = self.eta[current][candidates] ** self.beta
            weights = tau * eta
            total = weights.sum()

            if total == 0:
                next_city = random.choice(candidates)
            else:
                probs = weights / total
                next_city = int(np.random.choice(candidates, p=probs))

            route.append(next_city)
            unvisited.remove(next_city)
            current = next_city

        return route

    # ------------------------------------------------------------------
    # Lokalna optymalizacja 2-opt
    # ------------------------------------------------------------------

    def apply_2_opt(self, route: list[int], max_passes: int | None = None) -> list[int]:
        """
        pełna implementacja 2-opt: sprawdza WSZYSTKIE pary (i, j) w każdej
        iteracji i akceptuje najlepszą zamianę (strategia best improvement).
        """
        max_passes = self.two_opt_passes if max_passes is None else max_passes
        best = route[:]

        for _ in range(max_passes):
            improved = False
            best_delta = 0.0
            best_i = best_j = -1

            for i in range(1, self.n - 1):
                for j in range(i + 1, self.n):
                    a, b = best[i - 1], best[i]
                    c, d = best[j], best[(j + 1) % self.n]
                    delta = (
                        self.dist_matrix[a][b] + self.dist_matrix[c][d]
                        - self.dist_matrix[a][c] - self.dist_matrix[b][d]
                    )
                    if delta > best_delta:
                        best_delta = delta
                        best_i, best_j = i, j
                        improved = True

            if improved:
                best[best_i: best_j + 1] = best[best_i: best_j + 1][::-1]
            else:
                break

        return best

    def maybe_apply_local_search(
        self, iteration: int, all_routes: list[list[int]], all_dists: list[float]
    ) -> None:
        if self.local_search_ants <= 0:
            return
        if iteration % self.local_search_interval != 0:
            return

        top_k = min(self.local_search_ants, len(all_routes))
        best_indices = np.argsort(all_dists)[:top_k]

        for idx in best_indices:
            improved_route = self.apply_2_opt(all_routes[idx])
            improved_dist = self.route_dist(improved_route)
            all_routes[idx] = improved_route
            all_dists[idx] = improved_dist

    # ------------------------------------------------------------------
    # obliczanie długości trasy
    # ------------------------------------------------------------------

    def route_dist(self, route: list[int]) -> float:
        dist = sum(
            self.dist_matrix[route[i]][route[i + 1]] for i in range(self.n - 1)
        )
        dist += self.dist_matrix[route[-1]][route[0]]
        return dist

    # ------------------------------------------------------------------
    # aktualizacja feromonów
    # ------------------------------------------------------------------

    def update_pheromone(
        self, all_routes: list[list[int]], all_dists: list[float]
    ) -> None:
        self.pheromone *= 1 - self.rho

        for route, dist in zip(all_routes, all_dists):
            deposit = self.q / dist
            for i in range(self.n):
                fr, to = route[i], route[(i + 1) % self.n]
                self.pheromone[fr][to] += deposit
                self.pheromone[to][fr] += deposit

        np.clip(self.pheromone, self.pheromone_min, self.pheromone_max, out=self.pheromone)
        np.fill_diagonal(self.pheromone, 0.0)

    # ------------------------------------------------------------------
    # główna pętla optymalizacji
    # ------------------------------------------------------------------

    def run(self, show_plots: bool = True) -> tuple[list[int], float]:
        """Uruchamia ACO i zwraca (najlepsza_trasa, najlepszy_dystans)."""
        plot_iters = sorted(
            {1, max(1, self.iterations // 4), max(1, self.iterations // 2), self.iterations}
        )

        for iteration in range(1, self.iterations + 1):
            all_routes, all_dists = [], []

            for _ in range(self.ants):
                route = self.build_route()
                dist = self.route_dist(route)

                all_routes.append(route)
                all_dists.append(dist)

            self.maybe_apply_local_search(iteration, all_routes, all_dists)

            for route, dist in zip(all_routes, all_dists):
                if dist < self.best_dist:
                    self.best_dist = dist
                    self.best_route = route[:]

            self.update_pheromone(all_routes, all_dists)

            # TUTAJ DODANO show_plots do warunku:
            if show_plots and iteration in plot_iters:
                self._plot(
                    all_routes,
                    self.best_route,
                    f"ACO + 2-opt — iteracja {iteration}/{self.iterations}  "
                    f"(najlepsza trasa: {self.best_dist:.2f})",
                )

        return self.best_route, self.best_dist

    def run_and_plot_steps(self):
        return self.run()

    # ------------------------------------------------------------------
    # wizualizacja
    # ------------------------------------------------------------------

    def _plot(
        self,
        all_routes: list[list[int]],
        best_route: list[int],
        title: str,
    ) -> None:
        fig, ax = plt.subplots(figsize=(14, 9))

        for route in all_routes:
            xs = [self.points[i][0] for i in route] + [self.points[route[0]][0]]
            ys = [self.points[i][1] for i in route] + [self.points[route[0]][1]]
            ax.plot(xs, ys, linestyle="--", color="gray", alpha=0.12, linewidth=0.8)

        cycle = best_route + [best_route[0]]
        for i in range(len(cycle) - 1):
            fr, to = cycle[i], cycle[i + 1]
            x1, y1 = self.points[fr]
            x2, y2 = self.points[to]
            ax.annotate(
                "",
                xy=(x2, y2),
                xytext=(x1, y1),
                arrowprops=dict(
                    arrowstyle="-|>", color="royalblue", lw=2.0,
                    shrinkA=8, shrinkB=8,
                ),
            )

        xs_all = [p[0] for p in self.points]
        ys_all = [p[1] for p in self.points]
        ax.scatter(xs_all, ys_all, color="orange", edgecolor="black", s=80, zorder=3)

        ax.plot(
            self.points[best_route[0]][0],
            self.points[best_route[0]][1],
            marker="s", color="red", markersize=12, zorder=4,
        )

        visit_order = {city: step + 1 for step, city in enumerate(best_route)}
        for idx, (x, y) in enumerate(self.points):
            step = visit_order[idx]
            label = f"ID:{idx}\n({'START' if step == 1 else f'Krok {step}'})"
            ax.text(
                x, y + 15, label,
                fontsize=8, fontweight="bold", ha="center", va="bottom",
                bbox=dict(facecolor="white", edgecolor="gray", alpha=0.85,
                          boxstyle="round,pad=0.3"),
                zorder=5,
            )

        arrow_handle = mlines.Line2D(
            [], [], color="royalblue", marker=">", markersize=8,
            label="Kierunek optymalnej trasy", linewidth=2.0,
        )
        start_handle = mlines.Line2D(
            [], [], color="red", marker="s", linestyle="None",
            markersize=10, label="Start (Krok 1)",
        )
        ax.legend(handles=[arrow_handle, start_handle], loc="upper right", fontsize=10)

        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Współrzędna X", fontsize=11)
        ax.set_ylabel("Współrzędna Y", fontsize=11)
        ax.grid(True, linestyle=":", alpha=0.5)
        plt.tight_layout()
        plt.show()


# ---------------------------------------------------------------------------
# punkt wejścia
# ---------------------------------------------------------------------------

def ask_int(prompt: str, min_val: int = 1) -> int:
    while True:
        s = input(prompt).strip()
        if not s:
            return None
        try:
            v = int(s)
        except ValueError:
            print("Błąd: podaj prawidłową liczbę całkowitą.")
            continue
        if v < min_val:
            print(f"Błąd: wartość musi być >= {min_val}.")
            continue
        return v


if __name__ == "__main__":
    print("=" * 50)
    print("   PROBLEM KOMIWOJAŻERA")
    print("=" * 50)

    print("\nWybierz źródło danych:")
    print("  1. Generuj losowo")
    print("  2. Wczytaj z pliku")

    points = None
    while points is None:
        choice = input("\nTwój wybór (1 lub 2): ").strip()
        if choice == "1":
            while True:
                try:
                    n_cities = int(input("Liczba miast (min. 3): ").strip())
                    if n_cities < 3:
                        print("Minimum 3 miasta.")
                        continue
                    seed_s = input("Ziarno losowości (Enter = losowe): ").strip()
                    rng_seed = int(seed_s) if seed_s.lstrip("-").isdigit() else None
                    points = generate_points(n_cities, rng_seed=rng_seed)
                    print(f"Wygenerowano {n_cities} miast.")
                    break
                except ValueError as e:
                    print(f"Błąd: {e}")
        elif choice == "2":
            while True:
                filename = input("Nazwa pliku (np. instances.txt): ").strip()
                try:
                    points = load_points_from_file(filename)
                    print(f"Wczytano {len(points)} miast z '{filename}'.")
                    break
                except (FileNotFoundError, ValueError) as e:
                    print(f"Błąd: {e}")
        else:
            print("Nieprawidłowy wybór — wpisz 1 lub 2.")

    print("\n--- Parametry algorytmu ---")
    default_ants = len(points)

    raw = ask_int(f"Liczba mrówek (Enter = {default_ants}): ", min_val=1)
    num_ants = raw if raw is not None else default_ants

    raw = ask_int("Liczba iteracji (Enter = 50): ", min_val=1)
    num_iters = raw if raw is not None else 50

    print("\nGreedy baseline (nearest neighbour)...")
    dm = calculate_distance_matrix(points)
    g_route, g_dist = greedy_tsp(dm)
    print(f"  Dystans zachłanny: {g_dist:.2f}")

    print("\nUruchamianie ACO...")
    aco = AntColonyOptimizer(
        points,
        ants=num_ants,
        iterations=num_iters,
    )
    best_route, best_dist = aco.run(show_plots=False)

    improvement = (g_dist - best_dist) / g_dist * 100

    print("\n" + "=" * 50)
    print("  WYNIKI")
    print("=" * 50)
    print(f"  Dystans zachłanny : {g_dist:.2f}")
    print(f"  Dystans ACO+2opt  : {best_dist:.2f}")
    print(f"  Poprawa           : {improvement:.1f}%")
    print(f"  Najlepsza trasa   : {best_route}")
    print("=" * 50)
