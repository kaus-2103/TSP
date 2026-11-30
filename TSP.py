
import argparse
import math
import random
import time


def make_seed():
    return random.SystemRandom().randrange(1, 2**32)


def generate_cities(n, rng, size=100):
    return [(rng.uniform(0, size), rng.uniform(0, size)) for _ in range(n)]


def distance_matrix(cities):
    n = len(cities)
    return [[math.dist(cities[i], cities[j]) for j in range(n)] for i in range(n)]


def tour_length(tour, d):
    return sum(d[tour[i]][tour[(i + 1) % len(tour)]] for i in range(len(tour)))


# ---------- GA operators ----------
def random_tour(n, rng):
    tour = list(range(n))
    rng.shuffle(tour)
    return tour


def tournament(pop, fits, k, rng):
    """Pick k random individuals, return the one with the shortest tour."""
    idx = min(rng.sample(range(len(pop)), k), key=lambda i: fits[i])
    return pop[idx]


def order_crossover(p1, p2, rng):
    n = len(p1)
    a, b = sorted(rng.sample(range(n), 2))
    child = [None] * n
    child[a:b + 1] = p1[a:b + 1]            # copy a slice from parent 1
    used = set(child[a:b + 1])
    fill = [c for c in p2 if c not in used]  # remaining cities in parent 2's order
    it = iter(fill)
    for i in range(n):
        if child[i] is None:
            child[i] = next(it)
    return child


def mutate(tour, rate, rng):
    n = len(tour)
    if rng.random() < rate:                  # swap two cities
        i, j = rng.sample(range(n), 2)
        tour[i], tour[j] = tour[j], tour[i]
    if rng.random() < rate:                  # reverse a segment
        i, j = sorted(rng.sample(range(n), 2))
        tour[i:j + 1] = reversed(tour[i:j + 1])
    return tour


def genetic_algorithm(d, rng, pop_size=200, generations=500,
                      mutation_rate=0.2, elite=2, tournament_k=5, log_every=50):
    n = len(d)
    pop = [random_tour(n, rng) for _ in range(pop_size)]
    best_tour, best_len = None, float("inf")
    history = []

    for gen in range(generations + 1):
        fits = [tour_length(t, d) for t in pop]
        order = sorted(range(pop_size), key=lambda i: fits[i])

        if fits[order[0]] < best_len:
            best_len = fits[order[0]]
            best_tour = pop[order[0]][:]
        history.append(best_len)

        if gen % log_every == 0:
            print(f"  gen {gen:4d}  best = {best_len:8.2f}")
        if gen == generations:
            break

        new_pop = [pop[i][:] for i in order[:elite]]  # elitism
        while len(new_pop) < pop_size:
            p1 = tournament(pop, fits, tournament_k, rng)
            p2 = tournament(pop, fits, tournament_k, rng)
            child = order_crossover(p1, p2, rng)
            new_pop.append(mutate(child, mutation_rate, rng))
        pop = new_pop

    return best_tour, best_len, history


def main():
    ap = argparse.ArgumentParser(description="TSP using a Genetic Algorithm")
    ap.add_argument("-n", "--cities", type=int, default=30)
    ap.add_argument("--seed", type=int, default=None, help="auto-generated if omitted")
    ap.add_argument("--pop", type=int, default=200, help="population size")
    ap.add_argument("--gens", type=int, default=500, help="number of generations")
    ap.add_argument("--mut", type=float, default=0.2, help="mutation rate")
    args = ap.parse_args()

    seed = args.seed if args.seed is not None else make_seed()
    print(f"Seed: {seed}   (rerun with --seed {seed} to reproduce)")
    rng = random.Random(seed)

    cities = generate_cities(args.cities, rng)
    d = distance_matrix(cities)

    print(f"\nCities: {args.cities} | population: {args.pop} | "
          f"generations: {args.gens} | mutation rate: {args.mut}\n")
    t0 = time.perf_counter()
    tour, length, _ = genetic_algorithm(d, rng, args.pop, args.gens, args.mut)
    elapsed = time.perf_counter() - t0

    # rotate so the tour starts at city 0
    k = tour.index(0)
    tour = tour[k:] + tour[:k]
    print(f"\nBest tour length: {length:.2f}  (time {elapsed:.2f}s)")
    print(" -> ".join(map(str, tour + [tour[0]])))


if __name__ == "__main__":
    main()
