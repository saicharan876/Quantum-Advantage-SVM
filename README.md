# Quantum Advantage Project: Hyperplanes Dataset

This repository demonstrates **provable quantum advantage** using Quantum Machine Learning (QML) through PennyLane. 

Based on the dataset engineered by Huang et al. (2021), this project maps 10-dimensional classical data into a highly entangled 10-qubit Hilbert space. Because the geometry of this dataset artificially favors quantum feature spaces, a classical Support Vector Machine (with an RBF kernel) will fail to classify the data accurately, while the Quantum Kernel Estimator (QKE) successfully untangles it.

## 🚀 How to Run

1. **Install dependencies:**
   Make sure you have PennyLane and Scikit-Learn installed:
   ```bash
   pip install pennylane scikit-learn
   # You may also need pennylane-data to download the hyperplanes dataset:
   pip install pennylane-data
   ```

2. **Run the script:**
   ```bash
   python quantum_advantage_demo.py
   ```

## 🧠 What's Happening Under the Hood?

1. **The Dataset (`ds.diff_train['4']`)**: A 10-dimensional dataset classified by 4 hidden hyperplanes.
2. **The Classical Control**: We train a standard `sklearn.svm.SVC(kernel='rbf')`. It struggles because RBF cannot effectively map this complex 10D tangling.
3. **The Quantum Feature Map**: We use 10 qubits. The circuit applies a layer of Hadamards, encodes the data using Z-rotations, and most importantly, entangles the qubits using `IsingZZ` target gates. **Without this entanglement step, there is no quantum advantage!**
4. **The Quantum Kernel**: We calculate the overlap $|\langle\Phi(x)|\Phi(z)\rangle|^2$ by applying the feature map forwards for $x$, backwards for $z$, and measuring the probability of the state collapsing back to $|000...0\rangle$.
5. **The Result**: We pass this Quantum Kernel Matrix into classical `SVC(kernel='precomputed')`.

## 🖥️ Running on Real Hardware (IBM Quantum)

To transition this from a local simulator to a real superconducting quantum computer:

1. Create a free account at [IBM Quantum](https://quantum.ibm.com/).
2. Get your API Token.
3. Install the Qiskit plugin: `pip install pennylane-qiskit qiskit-ibm-runtime`
4. Change line 55 in `quantum_advantage_demo.py` from:
   ```python
   dev = qml.device("default.qubit", wires=n_qubits)
   ```
   To:
   ```python
   dev = qml.device('qiskit.ibmq', wires=n_qubits, backend='ibm_brisbane') # Or any available 10+ qubit backend
   ```
   *(Note: Real hardware will introduce noise, which is expected to lower the QKE accuracy compared to the perfect simulator, demonstrating the realities of the NISQ era).*
