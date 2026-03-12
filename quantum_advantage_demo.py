import pennylane as qml
from pennylane import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import time
import urllib.request

print("==================================================")
print(" QUANTUM ADVANTAGE PROJECT: HYPERPLANES DATASET")
print("==================================================")

# ==========================================
# 1. LOAD AND PREPARE THE DATASET
# ==========================================
print("\n[1] Loading the 'hyperplanes' dataset...")
try:
    [ds] = qml.data.load("other", name="hyperplanes")
except Exception as e:
    print(f"Error loading data from qml.data: {e}")
    print("Please ensure you have an active internet connection and pennylane-data installed.")
    exit()

# We use the dataset engineered for a large difference between classical and quantum
# This dataset lives in a 10-dimensional space for 4 hidden hyperplanes
X = ds.diff_train['4']['inputs']  # Shape: (number of samples, 10)
y = ds.diff_train['4']['labels']  # Shape: (number of samples,)

print(f"Dataset loaded! Number of samples: {len(X)}")
print(f"Number of features per sample: {len(X[0])}")

# Split into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Training samples: {len(X_train)}, Testing samples: {len(X_test)}")


# ==========================================
# 2. CLASSICAL BASELINE (The Control Group)
# ==========================================
print("\n[2] Training Classical SVM (RBF Kernel)...")
start_time = time.time()

# Train a classical SVM with an RBF (Gaussian) Kernel
classical_svm = SVC(kernel='rbf')
classical_svm.fit(X_train, y_train)

# Test the accuracy
classical_predictions = classical_svm.predict(X_test)
classical_accuracy = accuracy_score(y_test, classical_predictions)

classical_time = time.time() - start_time
print(f"Classical RBF SVM Accuracy: {classical_accuracy * 100:.2f}%")
print(f"Time taken: {classical_time:.2f} seconds")


# ==========================================
# 3. QUANTUM FEATURE MAP (The Core of QKE)
# ==========================================
print("\n[3] Setting up the Quantum Feature Map and Kernel...")

n_qubits = 10 # 10 dimensions = 10 qubits
# We use the default local simulator. 
# To run on real hardware, change this to: qml.device('qiskit.ibmq', wires=10, backend='ibm_brisbane')
dev = qml.device("default.qubit", wires=n_qubits)

def quantum_feature_map(x):
    """Encodes classical data into a highly entangled quantum state."""
    # Layer 1: Hadamard gates (creates equal superposition over all basis states)
    for i in range(n_qubits):
        qml.Hadamard(wires=i)
        
    # Layer 2: Encode the data using Z-rotations
    for i in range(n_qubits):
        qml.RZ(x[i], wires=i)
        
    # Layer 3: Entanglement! (This makes the state hard to simulate classically)
    for i in range(n_qubits - 1):
        qml.IsingZZ(x[i] * x[i+1], wires=[i, i+1])


# ==========================================
# 4. QUANTUM KERNEL CIRCUIT
# ==========================================
@qml.qnode(dev)
def kernel_circuit(x1, x2):
    """Calculates the similarity (inner product squared) between two encoded states."""
    # 1. Apply feature map forward for x1
    quantum_feature_map(x1)
    
    # 2. Apply feature map backward (adjoint) for x2
    qml.adjoint(quantum_feature_map)(x2)
    
    # 3. Measure the probability of the states returning to all zeros |00...0>
    return qml.probs(wires=range(n_qubits))

def quantum_kernel(x1, x2):
    """Extracts the specific probability of the |00...0> state."""
    return kernel_circuit(x1, x2)[0]


# ==========================================
# 5. TRAIN & EVALUATE THE QUANTUM SVM
# ==========================================
print("\n[4] Computing Quantum Kernel Matrices (This may take a few minutes)...")
start_time = time.time()

# We wrap it in PennyLane's convenient kernel matrix function
# Using subset of data if it takes too long on a local laptop
# Feel free to use X_train directly if you have a powerful machine!
subset_size_train = min(len(X_train), 200) 
subset_size_test = min(len(X_test), 50)

print(f"Computing training matrix for {subset_size_train} samples...")
K_train = qml.kernels.square_kernel_matrix(X_train[:subset_size_train], quantum_kernel)

# Train the SVM using the Precomputed Quantum Kernel
print("Training Quantum SVM...")
quantum_svm = SVC(kernel='precomputed')
quantum_svm.fit(K_train, y_train[:subset_size_train])

# Test the accuracy
print(f"Computing testing matrix for {subset_size_test} samples...")
K_test = qml.kernels.kernel_matrix(X_test[:subset_size_test], X_train[:subset_size_train], quantum_kernel)

quantum_predictions = quantum_svm.predict(K_test)
quantum_accuracy = accuracy_score(y_test[:subset_size_test], quantum_predictions)

quantum_time = time.time() - start_time

print("\n==================================================")
print("                 FINAL RESULTS                    ")
print("==================================================")
print(f"Classical RBF SVM Accuracy: {classical_accuracy * 100:.2f}%")
print(f"Quantum SVM Accuracy:       {quantum_accuracy * 100:.2f}%")
print("==================================================")

if quantum_accuracy > classical_accuracy:
    print("\n🎉 QUANTUM ADVANTAGE DEMONSTRATED! 🎉")
    print("The Quantum Kernel successfully captured patterns in the 10D space")
    print("that the classical RBF kernel could not untangle.")
else:
    print("\nThe classical model performed comparably on this subset.")
    print("Try increasing the subset size for training to see the advantage emerge!")
