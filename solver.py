import numpy as np
import matplotlib.pyplot as plt
import math
import random
import matplotlib.lines as mlines
from generator import generate_points


def load_points_from_file(filename):
    points = []
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            for line in lines[1:]:
                parts = line.split()
                if len(parts) >= 3:
                    try:
                        x = float(parts[1])
                        y = float(parts[2])
                        points.append((x, y))
                    except ValueError:
                        continue
        return points
    except FileNotFoundError:
        print(f"Błąd: Nie znaleziono pliku o nazwie '{filename}'.")
        return None


def calculate_distance_matrix(points):
    n = len(points)
    matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                dist = math.hypot(points[i][0] - points[j][0], points[i][1] - points[j][1])
                matrix[i][j] = dist
    return matrix


def greedy_tsp(dist_matrix):
    n = len(dist_matrix)
    unvisited = set(range(1, n))
    route = [0]
    total_dist = 0.0

    current_city = 0
    while unvisited:
        next_city = min(unvisited, key=lambda city: dist_matrix[current_city][city])
        total_dist += dist_matrix[current_city][next_city]
        route.append(next_city)
        unvisited.remove(next_city)
        current_city = next_city

    total_dist += dist_matrix[current_city][route[0]]
    return route, total_dist


class AntColonyOptimizer:
    def __init__(self, points, ants=10, alpha=1.0, beta=2.0, rho=0.1, q=1000, iterations=50):
        self.points = points
        self.num_points = len(points)
        self.dist_matrix = calculate_distance_matrix(points)
        self.pheromone = np.ones((self.num_points, self.num_points)) * 0.1
        self.ants = ants
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.q = q
        self.iterations = iterations
        self.best_route = None
        self.best_dist = float('inf')

    def apply_2_opt(self, route):
        """
        Lokalna optymalizacja trasy algorytmem 2-opt.
        Odwraca fragmenty trasy, aby usunąć samoprzecięcia.
        """
        best_route = route.copy()
        best_dist = self.calculate_route_dist(best_route)

        improved = True
        iterations = 0

        # Zgodnie z wytycznymi zatrzymujemy gdy brak poprawy lub po 10 iteracjach
        while improved and iterations < 10:
            improved = False
            for i in range(1, len(best_route) - 1):
                for j in range(i + 1, len(best_route)):
                    # Odwracanie kolejności elementów od i do j
                    new_route = best_route[:i] + best_route[i:j][::-1] + best_route[j:]
                    new_dist = self.calculate_route_dist(new_route)

                    # Jeśli nowa trasa jest krótsza, akceptujemy ją
                    if new_dist < best_dist:
                        best_route = new_route
                        best_dist = new_dist
                        improved = True
                        break  # Przerwanie wewnętrznej pętli, aby zacząć szukać od nowa
                if improved:
                    break  # Przerwanie zewnętrznej pętli
            iterations += 1

        return best_route

    def run_and_plot_steps(self):
        steps_to_plot = sorted(set([1, max(1, self.iterations // 5), self.iterations]))

        for iteration in range(1, self.iterations + 1):
            all_routes = []
            all_dists = []

            for _ in range(self.ants):
                # 1. Mrówka buduje trasę probabilistycznie
                route = self.build_route()

                # 2. Ulepszenie trasy za pomocą algorytmu 2-opt
                route = self.apply_2_opt(route)

                # 3. Obliczenie finalnego dystansu po poprawkach
                dist = self.calculate_route_dist(route)

                all_routes.append(route)
                all_dists.append(dist)

                if dist < self.best_dist:
                    self.best_dist = dist
                    self.best_route = route.copy()

            self.update_pheromone(all_routes, all_dists)

            if iteration in steps_to_plot:
                self.plot_route(
                    all_routes,
                    self.best_route,
                    f"ACO + 2-opt - Iteracja {iteration} (Dystans: {self.best_dist:.2f})"
                )

        return self.best_route, self.best_dist

    def build_route(self):
        route = [random.randint(0, self.num_points - 1)]
        unvisited = set(range(self.num_points)) - {route[0]}

        while unvisited:
            current = route[-1]
            probs = []

            for city in unvisited:
                tau = self.pheromone[current][city] ** self.alpha
                eta = (1.0 / self.dist_matrix[current][city]) ** self.beta
                probs.append(tau * eta)

            probs = np.array(probs) / sum(probs)
            next_city = np.random.choice(list(unvisited), p=probs)
            route.append(next_city)
            unvisited.remove(next_city)

        return route

    def calculate_route_dist(self, route):
        dist = sum(self.dist_matrix[route[i]][route[i + 1]] for i in range(self.num_points - 1))
        dist += self.dist_matrix[route[-1]][route[0]]
        return dist

    def update_pheromone(self, all_routes, all_dists):
        self.pheromone *= (1 - self.rho)

        for route, dist in zip(all_routes, all_dists):
            for i in range(self.num_points):
                fr = route[i]
                to = route[(i + 1) % self.num_points]
                self.pheromone[fr][to] += self.q / dist
                self.pheromone[to][fr] += self.q / dist

    def plot_route(self, all_routes, best_route, title):
        plt.figure(figsize=(14, 9))

        for route in all_routes:
            x = [self.points[i][0] for i in route] + [self.points[route[0]][0]]
            y = [self.points[i][1] for i in route] + [self.points[route[0]][1]]
            plt.plot(x, y, linestyle='--', color='gray', alpha=0.15, linewidth=1)

        route_cycle = best_route + [best_route[0]]
        for i in range(len(route_cycle) - 1):
            fr = route_cycle[i]
            to = route_cycle[i + 1]
            x1, y1 = self.points[fr]
            x2, y2 = self.points[to]

            plt.annotate(
                "",
                xy=(x2, y2), xycoords='data',
                xytext=(x1, y1), textcoords='data',
                arrowprops=dict(arrowstyle="-|>", color="blue", lw=2.5, shrinkA=8, shrinkB=8)
            )

        x_points = [p[0] for p in self.points]
        y_points = [p[1] for p in self.points]
        plt.scatter(x_points, y_points, color='orange', edgecolor='black', s=80, zorder=3)

        plt.plot(
            self.points[best_route[0]][0],
            self.points[best_route[0]][1],
            marker='s', color='red', markersize=12, zorder=4
        )

        visit_order = {city: step + 1 for step, city in enumerate(best_route)}

        for idx, (x, y) in enumerate(self.points):
            step = visit_order[idx]

            if step == 1:
                label_text = f"ID: {idx}\n(START)"
            else:
                label_text = f"ID: {idx}\n(Krok {step})"

            plt.text(
                x, y + 15,
                label_text,
                fontsize=9,
                fontweight='bold',
                ha='center',
                va='bottom',
                color='black',
                bbox=dict(facecolor='white', edgecolor='gray', alpha=0.9, boxstyle='round,pad=0.3'),
                zorder=5
            )

        plt.title(title, fontsize=14, fontweight='bold')

        blue_arrow = mlines.Line2D([], [], color='blue', marker='>', markersize=8, label="Kierunek optymalnej trasy",
                                   linewidth=2.5)
        red_square = mlines.Line2D([], [], color='red', marker='s', linestyle='None', markersize=10,
                                   label="Start (Krok 1)")
        plt.legend(handles=[blue_arrow, red_square], loc='upper right', fontsize=10)

        plt.grid(True, linestyle=':', alpha=0.6)
        plt.xlabel("Współrzędna X", fontsize=11)
        plt.ylabel("Współrzędna Y", fontsize=11)
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    print("=" * 45)
    print("   PROBLEM KOMIWOJAŻERA - ALGORYTM ACO")
    print("=" * 45)
    print("Wybierz źródło danych (instancji):")
    print("1. Instancja wygenerowana losowo przez program")
    print("2. Instancja wczytana z pliku tekstowego")

    test_points = None

    while True:
        wybor = input("\nTwój wybór (1 lub 2): ").strip()

        if wybor == '1':
            while True:
                try:
                    n_cities = int(input("Podaj ilość miast do wygenerowania: "))
                    if n_cities < 3:
                        print("Liczba miast musi wynosić co najmniej 3!")
                        continue
                    test_points = generate_points(n_cities)
                    print(f"Pomyślnie wygenerowano {n_cities} losowych miast.")
                    break
                except ValueError:
                    print("Błąd: Proszę podać prawidłową liczbę całkowitą.")
            break

        elif wybor == '2':
            while True:
                filename = input("Podaj nazwę pliku (np. instance.txt lub bayg29.tsp): ").strip()
                test_points = load_points_from_file(filename)

                if test_points is not None:
                    if len(test_points) < 3:
                        print("Błąd: Plik zawiera za mało punktów (minimum 3). Spróbuj inny plik.")
                        continue
                    print(f"Pomyślnie wczytano {len(test_points)} miast z pliku '{filename}'.")
                    break
            break

        else:
            print("Nieprawidłowy wybór. Proszę wpisać 1 lub 2.")

    print("\n--- Parametry Algorytmu Mrówkowego ---")

    while True:
        ants_input = input(f"Podaj liczbę mrówek (wciśnij Enter, aby użyć domyślnej [{len(test_points)}]): ").strip()
        if not ants_input:
            num_ants = len(test_points)
            break
        try:
            num_ants = int(ants_input)
            if num_ants < 1:
                print("Liczba mrówek musi być większa od zera!")
                continue
            break
        except ValueError:
            print("Błąd: Proszę podać prawidłową liczbę całkowitą.")

    while True:
        iter_input = input("Podaj liczbę iteracji (wciśnij Enter, aby użyć domyślnej [50]): ").strip()
        if not iter_input:
            num_iterations = 50
            break
        try:
            num_iterations = int(iter_input)
            if num_iterations < 1:
                print("Liczba iteracji musi być większa od zera!")
                continue
            break
        except ValueError:
            print("Błąd: Proszę podać prawidłową liczbę całkowitą.")

    print("\nUruchamianie procesu optymalizacji...")
    aco = AntColonyOptimizer(test_points, ants=num_ants, iterations=num_iterations)
    best_route, best_dist = aco.run_and_plot_steps()

    print("\n================ WYNIKI ================")
    print(f"Najlepsza trasa: {best_route}")
    print(f"Najlepszy dystans: {round(best_dist, 2)}")
    print("========================================")