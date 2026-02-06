import random
from collections import Counter
import matplotlib.pyplot as plt

# --------------------------- Part 1: Hash Function Implementation --------------------------- #

class BloomFilterHashFunctions:
    def __init__(self, data_universe, bitset_size, hash_fn_count, seed=None):
        self.data_universe = data_universe
        self.bitset_size = bitset_size
        self.hash_fn_count = hash_fn_count

        if seed is not None:
            random.seed(seed)

        self.prime = self._find_large_prime(data_universe)
        self.coefficients = [(random.randint(1, self.prime - 1), random.randint(0, self.prime - 1))
                             for _ in range(hash_fn_count)]
        self.seeds = [random.randint(0, 10000) for _ in range(hash_fn_count)]

    def _find_large_prime(self, greater_than):
        for num in range(greater_than, greater_than + 10000):
            if self._is_prime(num):
                return num
        raise ValueError("No prime found in range.")

    @staticmethod
    def _is_prime(num):
        if num < 2:
            return False
        for i in range(2, int(num ** 0.5) + 1):
            if num % i == 0:
                return False
        return True

    def hash_mersenne(self, x, i):
        a, b = self.coefficients[i]
        return ((a * x + b) % self.prime) % self.bitset_size

    def hash_seeded(self, x, i):
        random.seed(self.seeds[i] + x)
        return random.randint(0, self.bitset_size - 1)


def plot_side_by_side(seq_bin_counts, rand_bin_counts, seq_metrics, rand_metrics, data_count, bitset_size, hash_fn_count, hash_type):
    fig, axs = plt.subplots(1, 2, figsize=(16, 6), sharey=True)

    axs[0].bar(seq_bin_counts.keys(), seq_bin_counts.values(), alpha=0.7, color='skyblue')
    axs[0].set_title(f"{hash_type.capitalize()} Hash: SEQUENTIAL numbers\n"
                     f"Max Load = {seq_metrics['max_load']:.2f}, Avg Load = {seq_metrics['avg_load']:.2f}\n"
                     f"Empty Bins = {seq_metrics['empty_percentage']:.2f}%, N={data_count}, m={bitset_size}, k={hash_fn_count}")
    axs[0].set_xlabel("Bin Number")
    axs[0].set_ylabel("Load (Number of Hits)")
    axs[0].grid(axis='y', linestyle='--', alpha=0.7)

    axs[1].bar(rand_bin_counts.keys(), rand_bin_counts.values(), alpha=0.7, color='salmon')
    axs[1].set_title(f"{hash_type.capitalize()} Hash: RANDOM numbers\n"
                     f"Max Load = {rand_metrics['max_load']:.2f}, Avg Load = {rand_metrics['avg_load']:.2f}\n"
                     f"Empty Bins = {rand_metrics['empty_percentage']:.2f}%, N={data_count}, m={bitset_size}, k={hash_fn_count}")
    axs[1].set_xlabel("Bin Number")
    axs[1].grid(axis='y', linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.show()


def calculate_metrics(bin_counts, data_count, bitset_size, hash_fn_count):
    max_load = max(bin_counts.values())
    avg_load = (data_count * hash_fn_count) / bitset_size
    empty_bins = bitset_size - len(bin_counts)
    empty_percentage = (empty_bins / bitset_size) * 100
    return {"max_load": max_load, "avg_load": avg_load, "empty_percentage": empty_percentage}


if __name__ == "__main__":
    data_universe = 10_000_000
    bitset_size = 10_000
    hash_fn_count = 3
    data_count = 1_000_000

    bloom_hash = BloomFilterHashFunctions(data_universe, bitset_size, hash_fn_count)

    for hash_type in ["mersenne", "seeded"]:
        seq_bin_counts = Counter()
        for x in range(data_count):
            for i in range(hash_fn_count):
                seq_bin_counts[getattr(bloom_hash, f"hash_{hash_type}")(x, i)] += 1
        seq_metrics = calculate_metrics(seq_bin_counts, data_count, bitset_size, hash_fn_count)

        rand_bin_counts = Counter()
        random_data = random.sample(range(data_universe), data_count)
        for x in random_data:
            for i in range(hash_fn_count):
                rand_bin_counts[getattr(bloom_hash, f"hash_{hash_type}")(x, i)] += 1
        rand_metrics = calculate_metrics(rand_bin_counts, data_count, bitset_size, hash_fn_count)

        plot_side_by_side(seq_bin_counts, rand_bin_counts, seq_metrics, rand_metrics, data_count, bitset_size, hash_fn_count, hash_type)
