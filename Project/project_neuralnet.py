"""
Theoretical Foundations of Machine Learning - Assignment 2
Neural network from scratch (NumPy) for MNIST digit classification.

Team:
1. Ahmad Amin      20240750
2. Seif Lashin     20240270
3. Muhammed Esmail 20240460
4. Youssef Essam   20240698
Section: S1        TA: Eng. Rana Mohammed

Dependencies: numpy, scikit-learn, matplotlib, tensorflow
    pip install numpy scikit-learn matplotlib tensorflow
"""

import os

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
import sklearn as skl
from sklearn.metrics import ConfusionMatrixDisplay


# Activation functions

def sigmoid_activation(X):
    return 1 / (1 + np.exp(-X))

def sigmoid_activation_derivative(X):
    return sigmoid_activation(X) * (1 - sigmoid_activation(X))

def softmax_activation(X):
    _max_val = np.max(X, axis=0, keepdims=True)
    X = np.exp(X - _max_val)
    _sum = np.sum(X, axis=0, keepdims=True)
    X /= _sum
    return X

def relu_activation(X):
    return np.maximum(0, X)

def relu_activation_derivative(X):
    return (X > 0).astype(int)

# Losses

EPS = 1e-12  # avoids log(0) in cross-entropy
def cce(H_L, Y):
    '''
        Categorical cross-entropy, averaged over the batch.

        L = -(1/m) * sum_i sum_k  Y[k,i] * log(H_L[k,i])

        Assumptions:
            H_L : (n_classes, m)  softmax outputs. Each column is a probability
                  distribution (entries in [0,1], column sums to 1).
            Y   : (n_classes, m)  one-hot labels, same layout as H_L.

        Returns:
            float, the mean loss per sample.
    '''
    m = Y.shape[1]
    return -np.sum(Y * np.log(H_L + EPS)) / m


def mse(H_L, Y):
    '''
        Mean squared error, averaged over the batch.

        Per-sample loss:  L_i = 1/2 * sum_k (H_L[k,i] - Y[k,i])^2
        Returned value:   (1/m) * sum_i L_i

        (The 1/2 cancels the 2 from differentiation, so the gradient is clean.)

        Assumptions:
            H_L : (n_classes, m)  softmax outputs, one column per sample.
            Y   : (n_classes, m)  one-hot labels, same layout as H_L.

        Returns:
            float, the mean loss per sample.
    '''
    m = Y.shape[1]
    return 0.5 * np.sum((H_L - Y) ** 2) / m


# Output-layer deltas

def cce_init_delta(H_L, Y):
    '''
        Output-layer delta for softmax + categorical cross-entropy.

        Derivation: dL/dZ_j = H_j * sum_k(Y_k) - Y_j.
        For one-hot labels sum_k(Y_k) = 1, so this reduces to H_L - Y.

        Assumptions:
            H_L : (n_classes, m)  softmax outputs, one column per sample.
            Y   : (n_classes, m)  one-hot labels.
            The output activation MUST be softmax and the loss MUST be `cce`.

        Returns:
            delta_L : (n_classes, m), column i is delta for sample i.
    '''
    return H_L * np.sum(Y, axis=0, keepdims=True) - Y


def mse_init_delta(H_L, Y):
    '''
        Output-layer delta for softmax + MSE (L_i = 1/2 * ||H_L - Y||^2).

        Here the softmax Jacobian does NOT cancel, so it must be applied:
            d       = H_L - Y                      (dL/dH)
            dL/dZ_j = H_j * (d_j - sum_k H_k * d_k)

        Assumptions:
            H_L : (n_classes, m)  softmax outputs, one column per sample.
            Y   : (n_classes, m)  one-hot labels, same layout as H_L.
            The output activation MUST be softmax.

        Returns:
            delta_L : (n_classes, m), column i is delta for sample i.
    '''
    d = H_L - Y
    weighted = np.sum(H_L * d, axis=0, keepdims=True)  # (1, m): sum_k H_k d_k per sample
    return H_L * (d - weighted)


# Neural network class implementation

class NeuralNetwork:

    activation_map = {
        'relu' : relu_activation,
        'sigmoid' : sigmoid_activation
    }

    activation_derivative_map = {
        'relu' : relu_activation_derivative,
        'sigmoid' : sigmoid_activation_derivative
    }

    loss_map = {
        'mse' : mse,
        'cce' : cce
    }

    initial_delta_map = {
        'mse' : mse_init_delta,
        'cce': cce_init_delta
    }

    def __init__(self, layer_topology : list, activation_func : str, loss_func : str, seed=42):
        '''
            Constructor for the Neural Network Class

            The activation function in the output layer is always `softmax`

            ## Parameters:

            `layer_topology` a list that specifies the number of layers and the width of each layer

            `activation_func` a string that specifies the activation function in the hidden layers:
- "relu" for using rectified linear unit
- "sigmoid" for using the sigmoid function

            `loss_func` a string that specified the loss function used:
- "cce" categorical cross entropy loss
- "mse" mean square error (square of loss)
        '''

        self.topology = layer_topology

        self.num_layers = len(self.topology)

        self.activation = activation_func
        self.loss = loss_func

        self.w = list()
        self.b = list()

        self.rng = np.random.default_rng(seed)
        for i in range(self.num_layers-1):
            fan_in = self.topology[i]
            self.w.append(
                self.rng.uniform(-1, 1, (self.topology[i+1], fan_in)) / np.sqrt(fan_in)
            ) # Weights_i of size N(i+1) x N(i)


            self.b.append(
                np.zeros((self.topology[i+1], 1))
            ) # bias_i of size N(i+1) x 1


    def _activate(self, X):
        return self.activation_map[self.activation](X)

    def _activate_derivative(self, X):
        return self.activation_derivative_map[self.activation](X)


    def forward(self, X):
        '''
            > m = number of samples
            > n_features = number of features in the data (size of input layer)

            X:
                Shape: (m, n_features)
                Each row represents one sample.

            Returns:
                y_hat: (m, n_outputs)

                H,Z of size (num_layers, n_i, m)

                H: Post-activation cache.
                    H[i] has shape (n_i, m).
                Z: Pre-activation cache.
                    Z[i] has shape (n_i, m).
        '''
        X = np.atleast_2d(X)

        H = [X.T] # H[0]: (n_features, m)
        Z = [None]

        for i in range(self.num_layers - 1):
            Z_next = self.w[i] @ H[i] + self.b[i]
            Z.append(Z_next)

            if i == self.num_layers - 2:  # Output layer
                H_next = softmax_activation(Z_next)
            else:
                H_next = self._activate(Z_next)

            H.append(H_next)

        return H[-1].T, H, Z


    def _initial_delta(self, H_l, Y):
        '''
            Batch calculation for initial delta

            H_l = predictions for each sample
                Column (i) is y_hat for sample (i)

            Y = labels for each sample
                Column (i) is y for sample (i)

            ---

            Returns:

            delta = initial delta for each sample
                Column (i) is delta[L] for sample (i)
        '''
        return self.initial_delta_map[self.loss](H_l, Y)


    def train(self, X, Y, learning_rate=0.1, epochs=200, batch_size=32, X_val=None, Y_val=None):
        '''
            Training data

            m = number of samples
            n_features = number of features in dataset

            X
                shape: (m, n_features)

            Y
                shape: (m, n_lables)
        '''
        self.train_losses = []
        self.train_accuracies = []

        self.val_losses = []
        self.val_accuracies = []

        m = X.shape[0]

        for epoch in range(epochs):

            # Shuffle samples
            idx = self.rng.permutation(m)
            X_shuffled = X[idx]
            Y_shuffled = Y[idx]

            # Process all batches
            for start in range(0, m, batch_size):

                end = min(start + batch_size, m)

                X_batch = X_shuffled[start:end]
                y_batch = Y_shuffled[start:end]

                current_batch_size = X_batch.shape[0]

                # Convert labels to column representation
                y_batch = y_batch.T

                # Forward propagation
                y_hat, H, Z = self.forward(X_batch)

                # Backpropagation
                delta = [None] * self.num_layers

                # Initial output delta
                delta[self.num_layers - 1] = self._initial_delta(
                    H[self.num_layers - 1],
                    y_batch
                )

                # Calculate hidden layer deltas
                for i in range(self.num_layers - 2, 0, -1): # There is no delta[0]

                    delta[i] = (
                        self.w[i].T @ delta[i + 1]
                    ) * self._activate_derivative(Z[i])

                # Calculate gradients and update weights
                for i in range(self.num_layers - 1):
                    self.w[i] -= learning_rate * (delta[i + 1] @ H[i].T) / current_batch_size
                    self.b[i] -= learning_rate * np.sum(delta[i + 1], axis=1, keepdims=True) / current_batch_size # type: ignore

            # Append loss, accuracy values to plot after training
            train_loss, train_acc = self.evaluate(X, Y)
            self.train_losses.append(train_loss)
            self.train_accuracies.append(train_acc)

            val_loss = None
            if X_val is not None and Y_val is not None:
                val_loss, val_acc = self.evaluate(X_val, Y_val)
                self.val_losses.append(val_loss)
                self.val_accuracies.append(val_acc)

            if (epoch + 1) % 10 == 0:
                if val_loss is not None:
                    print(f"Epoch {epoch+1}/{epochs} - loss: {val_loss:.4f}")
                else:
                    print(f"Epoch {epoch+1}/{epochs}")


    def predict_proba(self, X):
        '''
            API method to ease interface (train/predict) rather than (train/forward)

            ----

            X shape:
- Each row is a sample

            Shapes must match given layer topology in the constructor.

            Returns:
            Y_hat shape:
- Each row is a prediction
        '''
        y_hat, _, _ = self.forward(X)

        return y_hat

    def predict(self, X):
            '''
                API method to ease interface (train/predict) rather than (train/forward)

                ----

                X shape:
- Each row is a sample

                Shapes must match given layer topology in the constructor.

                Returns:
                Y_hat shape:
- Each row is a prediction
            '''
            y_hat, _, _ = self.forward(X)

            return np.argmax(y_hat, axis=1)

    def _accuracy(self, X, Y):
        y_hat = self.predict(X)
        y = np.argmax(Y, axis=1)
        acc = np.mean(y_hat == y)
        return acc

    def evaluate(self, X, y):
        '''
            Returns loss, accuracy of the network over the passed dataset.
        '''
        y_hat, _, _ = self.forward(X)

        loss = self.loss_map[self.loss](y_hat.T, y.T)

        preds = np.argmax(y_hat, axis=1)
        correct_labels = np.argmax(y, axis=1)
        accuracy = np.mean(preds == correct_labels)

        return loss, accuracy


# Data loading, cleaning and preprocessing

DATA_DIR = "data"
FEATURES_PATH = os.path.join(DATA_DIR, "mnist_features.npy")
LABELS_PATH = os.path.join(DATA_DIR, "mnist_labels.npy")


def load_mnist():
    '''Loads MNIST (downloads once, then caches as .npy). Returns (features, labels).'''
    os.makedirs(DATA_DIR, exist_ok=True)

    if os.path.exists(FEATURES_PATH) and os.path.exists(LABELS_PATH):
        print("Loading MNIST from local cache...")
        features = np.load(FEATURES_PATH)
        labels = np.load(LABELS_PATH, allow_pickle=True)
    else:
        print("Downloading MNIST...")
        features, labels = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)
        np.save(FEATURES_PATH, features)
        np.save(LABELS_PATH, labels)
        print("MNIST downloaded and cached!")

    return features, labels.astype(int)


def inspect_data(features, labels):
    '''Prints basic data quality checks (missing values, pixel range, duplicates).'''
    print(f"Missing values = {np.isnan(features).sum()}")
    print(f"Pixel range: {features.min()} to {features.max()}")
    combined = np.column_stack((
        features.astype(np.float32, copy=False),
        labels.astype(np.float32, copy=False),
    ))
    num_duplicates = len(combined) - len(np.unique(combined, axis=0))
    print(f"Number of duplicated samples = {num_duplicates}")

def plot_results(train_losses, val_losses, train_accuracies, val_accuracies, model_name="Model"):
        '''
            Uses the training and validation loss/accuracy values generated
            during model training and plots them in a single figure.
        '''
        epochs = range(1, len(train_losses) + 1)
        fig, axes = plt.subplots(1, 2, figsize=(16, 8))

        axes[0].plot(epochs, train_losses, label="Training Loss")
        if val_losses:
            axes[0].plot(epochs, val_losses, label="Validation Loss")
        axes[0].set_title(f"{model_name} Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].legend()

        axes[1].plot(epochs, train_accuracies, label="Training Accuracy")
        if val_accuracies:
            axes[1].plot(epochs, val_accuracies, label="Validation Accuracy")
        axes[1].set_title(f"{model_name} Accuracy")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy")
        axes[1].legend()

        plt.tight_layout()
        plt.show()

def clean_and_preprocess(features, labels):
    X = features.astype(np.float32) / 255.0
    Y = np.eye(10)[labels]
    return X, Y


def split_data(X, Y, test_frac=0.15, val_frac=0.15, seed=42):
    labels = np.argmax(Y, axis=1)

    X_tmp, X_test, Y_tmp, Y_test, l_tmp, _ = train_test_split(X, Y, labels, test_size=test_frac, stratify=labels, random_state=seed)

    X_train, X_val, Y_train, Y_val = train_test_split(X_tmp, Y_tmp, test_size=val_frac / (1 - test_frac), stratify=l_tmp, random_state=seed)

    return X_train, X_val, X_test, Y_train, Y_val, Y_test


# Feature extraction

def extract_features(X):
    """
    Extracts image important features using 2x2 average pooling.

    Input:
        X: Array of images with shape (n_samples, 784)
    Returns:
        Extracted features with shape (n_samples, 196)
    """
    X = np.asarray(X, dtype=np.float32)

    if X.ndim == 1:
        X = X.reshape(1, -1)

    # reshape to original 28x28 form
    images = X.reshape(-1, 28, 28)

    # divide each image into 2x2 blocks holding their average value
    pooled_images = images.reshape(-1, 14, 2, 14, 2).mean(axis=(2, 4))

    extracted_features = pooled_images.reshape(X.shape[0], -1)

    return extracted_features


# Built-in neural network (TensorFlow/Keras)

def build_builtin_nn(layer_topology, activation='relu', loss_function='categorical_crossentropy'):
    model = tf.keras.Sequential()
    model.add(tf.keras.layers.Input(shape=(layer_topology[0],)))
    for i in range(1, len(layer_topology) - 1):
        model.add(tf.keras.layers.Dense(layer_topology[i], activation=activation))

    model.add(tf.keras.layers.Dense(layer_topology[-1], activation='softmax'))
    model.compile(
        optimizer=tf.keras.optimizers.SGD(learning_rate=0.01),
        loss=loss_function,
        metrics=['accuracy']
    )
    return model


# User input

def ask_int(prompt, minimum=1):
    while True:
        try:
            value = int(input(prompt))
            if value >= minimum:
                return value
        except ValueError:
            pass
        print(f"  Please enter an integer >= {minimum}.")


def ask_architecture(n_inputs, n_outputs):
    '''Asks the user for the hidden layers, their widths and the activation.'''
    n_hidden = ask_int("Number of hidden layers: ")
    sizes = [ask_int(f"Neurons in hidden layer {i + 1}: ") for i in range(n_hidden)]

    activation = input("Hidden activation (relu / sigmoid): ").strip().lower()
    while activation not in ("relu", "sigmoid"):
        activation = input("  Please enter 'relu' or 'sigmoid': ").strip().lower()

    return [n_inputs] + sizes + [n_outputs], activation

def metrics_classification(y_hat, y, model_name="model"):
    print(f"{model_name} classification Report:\n")
    met = skl.metrics.classification_report(y_hat, y, digits=4, zero_division=0)
    print(met)
    
def metrics_confusion(y_hat, y, model_name="model"):
    ConfusionMatrixDisplay.from_predictions(
        y, y_hat, display_labels=list(range(10)), cmap=plt.cm.Blues
    )
    plt.title(f"{model_name}")
    plt.show()
# ============================================================================
# Main
# ============================================================================

def main():
    # --- data ---
    features, labels = load_mnist()
    inspect_data(features, labels)
    X, Y = clean_and_preprocess(features, labels)
    X_train, X_val, X_test, Y_train, Y_val, Y_test = split_data(X, Y)
    print(f"Train: {X_train.shape}, Validation: {X_val.shape}, Test: {X_test.shape}")

    # --- feature extraction (2x2 average pooling: 784 -> 196) ---
    X_train_features = extract_features(X_train)
    X_val_features = extract_features(X_val)
    X_test_features = extract_features(X_test)
    print(
        f"Extracted features - Train: {X_train_features.shape}, "
        f"Validation: {X_val_features.shape}, Test: {X_test_features.shape}"
    )

    # --- model (architecture and activation come from the user) ---
    topology, activation = ask_architecture(
        n_inputs=X_train_features.shape[1], n_outputs=Y_train.shape[1]
    )
    print(f"Topology: {topology}, hidden activation: {activation}, loss: cce")
    nn = NeuralNetwork(topology, activation_func=activation, loss_func="cce")

    # --- training (from-scratch NN) ---
    nn.train(
        X_train_features,
        Y_train,
        learning_rate=0.01,
        epochs=50,
        X_val=X_val_features,
        Y_val=Y_val,
    )

    # --- training (built-in Keras NN) ---
    print("\nTraining built-in Keras neural network...")
    builtin_nn = build_builtin_nn(
        topology,
        activation=activation,
        loss_function="categorical_crossentropy",
    )
    history = builtin_nn.fit(
        X_train_features,
        Y_train,
        validation_data=(X_val_features, Y_val),
        epochs=50,
        batch_size=32,
    )

    builtin_test_loss, builtin_test_acc = builtin_nn.evaluate(X_test_features, Y_test, verbose=0)
    print(f"Built-in Keras Test Loss = {builtin_test_loss:.4f}")
    print(f"Built-in Keras Test Accuracy = {builtin_test_acc * 100:.4f}%")

    # --- final evaluation on the held-out test set ---
    test_acc = nn._accuracy(X_test_features, Y_test)
    print(f"\nTest accuracy = {test_acc * 100:.4f}%")

    # --- predict a single test sample ---
    sample_idx = 10
    sample = X_test[sample_idx]
    sample_features = extract_features(sample)
    print(f"\nTrue label of test sample {sample_idx}: {np.argmax(Y_test[sample_idx])}")
    pred = nn.predict(sample_features)
    print(f"\nPredicted label of test sample {sample_idx}: {pred[0]}")

    # --- plots ---
    plot_results(nn.train_losses, nn.val_losses, nn.train_accuracies, nn.val_accuracies, model_name="From-Scratch NN")
    plot_results(history.history["loss"], history.history["val_loss"], history.history["accuracy"], history.history["val_accuracy"], model_name="Built-in Keras NN")

    plt.imshow(sample.reshape(28, 28), cmap="gray")
    plt.title(f"Test sample {sample_idx}")
    plt.show()
    
    #--- metrics ---
    correct_labels = np.argmax(Y_test, axis=1)
    pred = nn.predict(X_test_features)
    print("=" * 58)
    metrics_classification(pred, correct_labels, model_name="From-Scratch NN")
    metrics_confusion(pred, correct_labels, model_name="From-Scratch NN")
    print("=" * 58)
    
    pred_keras = np.argmax(builtin_nn.predict(X_test_features), axis=1)
    print("=" * 58)
    metrics_classification(pred_keras, correct_labels, model_name="Built-in Keras NN")
    metrics_confusion(pred_keras, correct_labels, model_name="Built-in Keras NN")
    print("=" * 58)

if __name__ == "__main__":
    main()