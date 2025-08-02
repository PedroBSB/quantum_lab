from braket.circuits import Circuit
from braket.devices import LocalSimulator
import numpy as np

# --- MT19937 Implementation ---
class MT19937:
    def __init__(self, seed: int):
        self.w, self.n, self.m, self.r = 32, 624, 397, 31
        self.a = 0x9908B0DF
        self.u, self.d = 11, 0xFFFFFFFF
        self.s, self.b = 7, 0x9D2C5680
        self.t, self.c = 15, 0xEFC60000
        self.l = 18
        self.f = 1812433253

        self.lower_mask = (1 << self.r) - 1
        self.upper_mask = (~self.lower_mask) & 0xFFFFFFFF

        self.MT = np.zeros(self.n, dtype=np.uint32)
        self.index = self.n
        self.MT[0] = np.uint32(seed)
        for i in range(1, self.n):
            self.MT[i] = np.uint32(
                self.f * (self.MT[i - 1] ^ (self.MT[i - 1] >> (self.w - 2))) + i
            )

    def twist(self):
        for i in range(self.n):
            x = (self.MT[i] & self.upper_mask) + (self.MT[(i + 1) % self.n] & self.lower_mask)
            xA = x >> 1
            if x % 2 != 0:
                xA ^= self.a
            self.MT[i] = self.MT[(i + self.m) % self.n] ^ xA
        self.index = 0

    def extract_number(self) -> int:
        if self.index >= self.n:
            self.twist()
        y = self.MT[self.index]
        y ^= (y >> self.u) & self.d
        y ^= (y << self.s) & self.b
        y ^= (y << self.t) & self.c
        y ^= (y >> self.l)
        self.index += 1
        return y & 0xFFFFFFFF

    def random(self) -> float:
        return self.extract_number() / 2**32

# --- Toy PRNG using MT19937 ---
def toy_prng(seed: int, round: int) -> int:
    combined_seed = (seed << 16) + round
    mt = MT19937(combined_seed)
    return mt.extract_number() % 69 + 1

# --- Oracle builder for multiple trials ---
def build_multi_trial_oracle(seed_bits: int, observed_trials: list[list[int]]) -> Circuit:
    oracle = Circuit()
    for seed in range(2**seed_bits):
        match = True
        for t, trial in enumerate(observed_trials):
            for r, val in enumerate(trial):
                global_round = t * len(trial) + r
                if toy_prng(seed, global_round) != val:
                    match = False
                    break
            if not match:
                break
        if match:
            bits = format(seed, f'0{seed_bits}b')
            for i, bit in enumerate(bits):
                if bit == '0':
                    oracle.x(i)
            # Phase oracle with ancilla and helper
            oracle.h(seed_bits).z(seed_bits)
            oracle.ccnot(0, 1, seed_bits + 1)
            oracle.ccnot(seed_bits + 1, 2, seed_bits)
            oracle.ccnot(0, 1, seed_bits + 1)
            oracle.z(seed_bits).h(seed_bits)
            for i, bit in enumerate(bits):
                if bit == '0':
                    oracle.x(i)
            break
    return oracle

# --- Diffusion operator for 3-qubit seed space ---
def build_diffusion(seed_bits: int) -> Circuit:
    diff = Circuit()
    for i in range(seed_bits):
        diff.h(i)
        diff.x(i)
    diff.h(seed_bits - 1)
    diff.ccnot(0, 1, seed_bits)
    diff.h(seed_bits - 1)
    for i in range(seed_bits):
        diff.x(i)
        diff.h(i)
    return diff

# --- Main Grover Execution ---

seed_bits = 3  # small demo: 3-bit seed = 0–7
SECRET_SEED = 5
NUM_TRIALS = 3
TRIAL_LENGTH = 3

# Generate multiple PRNG sequences from same seed
observed_trials = [
    [toy_prng(SECRET_SEED, r + t * TRIAL_LENGTH) for r in range(TRIAL_LENGTH)]
    for t in range(NUM_TRIALS)
]

print(f"Observed output sequences from secret seed {SECRET_SEED}:")
for i, seq in enumerate(observed_trials):
    print(f"  Trial {i}: {seq}")

grover = Circuit()
for i in range(seed_bits):
    grover.h(i)
oracle_qubit = seed_bits
helper_qubit = seed_bits + 1
grover.h(oracle_qubit).z(oracle_qubit)

num_iterations = int(np.floor(np.pi / 4 * np.sqrt(2 ** seed_bits)))
for _ in range(num_iterations):
    grover.add_circuit(build_multi_trial_oracle(seed_bits, observed_trials))
    grover.add_circuit(build_diffusion(seed_bits))

for i in range(seed_bits):
    grover.measure(i)

device = LocalSimulator()
result = device.run(grover, shots=1000).result()
counts = result.measurement_counts
most_likely = max(counts, key=counts.get)
recovered_seed = int(most_likely, 2)

print(f"\nMost likely bitstring: {most_likely}")
print(f"Recovered seed: {recovered_seed}")
print(f"Check sequence: {[toy_prng(recovered_seed, r) for r in range(NUM_TRIALS * TRIAL_LENGTH)]}")


