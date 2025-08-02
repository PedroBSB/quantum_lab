from braket.circuits import Circuit
from braket.devices import LocalSimulator
import numpy as np

# Use 7 qubits to cover numbers up to 127 (2^7)
num_qubits = 7
max_value = 69

# Create the circuit
circuit = Circuit()

# Apply Hadamard gate to all qubits to create superposition
for q in range(num_qubits):
    circuit.h(q)

# Measure all qubits
for q in range(num_qubits):
    circuit.measure(q)

# Simulate the circuit
device = LocalSimulator()
result = device.run(circuit, shots=1000).result()

# Extract measurement counts
counts = result.measurement_counts

# Filter results between 1 and 69
valid_counts = {int(k, 2): v for k, v in counts.items() if 1 <= int(k, 2) <= max_value}

# Normalize to get probabilities
total_valid = sum(valid_counts.values())
probabilities = {k: v / total_valid for k, v in valid_counts.items()}

# Draw a sample based on the normalized distribution
random_number = np.random.choice(list(probabilities.keys()), p=list(probabilities.values()))

print(f"Simulated random number between 1 and 69: {random_number}")
