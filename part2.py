import random
import numpy as np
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
        """
        Improved hash function using the Mersenne prime approach.
        """
        a, b = self.coefficients[i]
        return ((a * x + b) % self.prime) % self.bitset_size


# --------------------------- Part 2: Optimized Bloom Filter --------------------------- #

class BloomFilter:
    def __init__(self, bitset_size, hash_fn_count, data_universe):
        """
        Initialize the Bloom Filter with the given parameters.
        """
        self.bitset_size = bitset_size
        self.hash_fn_count = hash_fn_count
        self.bit_array = np.zeros(bitset_size, dtype=bool)  
        self.hash_functions = BloomFilterHashFunctions(data_universe, bitset_size, hash_fn_count)

    def add(self, element):
        """
        Adds an element to the Bloom Filter.
        """
        for i in range(self.hash_fn_count):
            hash_value = self.hash_functions.hash_mersenne(element, i)
            self.bit_array[hash_value] = True

    def contains(self, elements):
        """
        Checks if the elements are possibly in the set.
        """
        presence = np.ones(len(elements), dtype=bool)
        for i in range(self.hash_fn_count):
            hash_values = np.array([self.hash_functions.hash_mersenne(element, i) for element in elements])
            presence &= self.bit_array[hash_values]
        return presence


# --------------------------- Part 3: Analyze False Positive Rate --------------------------- #

def calculate_theoretical_fp_rate(bitset_size, hash_fn_count, element_count):
    """
    Calculates the theoretical false positive rate for a Bloom filter.
    """
    P_bit_not_set = (1 - 1 / bitset_size) ** (hash_fn_count * element_count)  
    P_bit_set = 1 - P_bit_not_set          
    return P_bit_set ** hash_fn_count                 


def analyze_false_positive_rate(scaling_factors, hash_fn_range, element_count, data_universe, num_trials=10, use_seeded_rng=False):
    """
    Analyzes the false positive rate for different values of c and k for both hash function types.
    """
    results = []

    for c in scaling_factors:
        bitset_size = c * element_count  
        for k in hash_fn_range:
            empirical_fp_rates = []
            for _ in range(num_trials):
                bloom_filter = BloomFilter(bitset_size, k, data_universe)
                bloom_filter.hash_functions.use_seeded_rng = use_seeded_rng
                elements_to_insert = random.sample(range(data_universe), element_count)
                for element in elements_to_insert:
                    bloom_filter.add(element)
                test_elements = random.sample(range(data_universe), 2 * element_count)
                test_results = bloom_filter.contains(test_elements)
                true_negatives = set(test_elements) - set(elements_to_insert)
                false_positives = sum([test_results[i] for i, elem in enumerate(test_elements) if elem in true_negatives])
                fp_rate = false_positives / len(test_elements)
                empirical_fp_rates.append(fp_rate)
            median_fp_rate = np.median(empirical_fp_rates)

            theoretical_fp_rate = calculate_theoretical_fp_rate(bitset_size, k, element_count)
            results.append((c, k, median_fp_rate, theoretical_fp_rate, use_seeded_rng))

    return results


def plot_results(results, scaling_factors):
    """
    Plots the empirical and theoretical false positive rates for each hash function type.
    """
    for c in scaling_factors:
        plt.figure()
        for use_seeded_rng in [False, True]:
            filtered_results = [(k, emp_fp, theo_fp) for c_val, k, emp_fp, theo_fp, rng in results 
                                if c_val == c and rng == use_seeded_rng]
            hash_fn_range = [res[0] for res in filtered_results]
            empirical_fp = [res[1] for res in filtered_results]
            theoretical_fp = [res[2] for res in filtered_results]
            label = "Seeded RNG" if use_seeded_rng else "Mersenne Prime"
            plt.plot(hash_fn_range, empirical_fp, label=f"Empirical ({label})", marker='o')
            plt.plot(hash_fn_range, theoretical_fp, label=f"Theoretical ({label})", linestyle='--')

        plt.title(f"False Positive Rate vs. k (c = {c})")
        plt.xlabel("Number of Hash Functions (k)")
        plt.ylabel("False Positive Rate")
        plt.legend()
        plt.grid()
        plt.show()


if __name__ == "__main__":
    data_universe = 10_000_000
    element_count = 100_000 
    scaling_factors = [5, 10, 15, 20] 
    hash_fn_range = range(1, 11)
    num_trials = 10  
    mersenne_results = analyze_false_positive_rate(scaling_factors, hash_fn_range, element_count, data_universe, num_trials, use_seeded_rng=False)
    seeded_results = analyze_false_positive_rate(scaling_factors, hash_fn_range, element_count, data_universe, num_trials, use_seeded_rng=True)
    combined_results = mersenne_results + seeded_results
    plot_results(combined_results, scaling_factors)
