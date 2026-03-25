"""
Mini AI Model Trainer Framework
Demonstrates core OOP concepts: attributes, inheritance, composition, aggregation,
methods, polymorphism, super(), and abstraction.
"""

import numpy as np
import pandas as pd
from abc import ABC, abstractmethod


# =============================================================================
# OOP Concept: Composition - ModelConfig is composed inside BaseModel
# =============================================================================
class ModelConfig:
    """Stores model configuration settings."""

    def __init__(self, model_name, learning_rate=0.01, epochs=10):
        # OOP Concept: Instance Attributes
        self.model_name = model_name
        self.learning_rate = learning_rate
        self.epochs = epochs

    # OOP Concept: Magic Method (__repr__)
    def __repr__(self):
        return f"[Config] {self.model_name} | lr={self.learning_rate} | epochs={self.epochs}"


# =============================================================================
# OOP Concept: Abstraction (ABC) - BaseModel is an abstract base class
# =============================================================================
class BaseModel(ABC):
    """Abstract base class for all ML models."""

    # OOP Concept: Class Attribute - shared across all instances
    model_count = 0

    def __init__(self, config: ModelConfig):
        # OOP Concept: Composition - BaseModel owns a ModelConfig instance
        self.config = config
        BaseModel.model_count += 1

    # OOP Concept: Abstraction - abstract methods must be overridden
    @abstractmethod
    def train(self, data):
        """Train the model on the provided data."""
        pass

    @abstractmethod
    def evaluate(self, data):
        """Evaluate the model on the provided data."""
        pass

    # OOP Concept: Magic Method (__repr__)
    def __repr__(self):
        return f"{self.config.model_name}"


# =============================================================================
# OOP Concept: Single Inheritance - LinearRegressionModel inherits from BaseModel
# =============================================================================
class LinearRegressionModel(BaseModel):
    """Concrete model implementing linear regression."""

    def __init__(self, learning_rate=0.01, epochs=10):
        # OOP Concept: super() - calling parent __init__
        config = ModelConfig(model_name="LinearRegression", learning_rate=learning_rate, epochs=epochs)
        super().__init__(config)

    # OOP Concept: Method Overriding - overrides parent's abstract method
    def train(self, data):
        # OOP Concept: Instance Method
        print(f"LinearRegression: Training on {len(data)} samples for {self.config.epochs} epochs (lr={self.config.learning_rate})")
        # Use numpy to simulate training (compute coefficients)
        self.coefficients = np.polyfit(range(len(data)), data, 1)

    # OOP Concept: Method Overriding - overrides parent's abstract method
    def evaluate(self, data):
        # OOP Concept: Instance Method
        # Calculate MSE using numpy
        predictions = self.coefficients[0] * np.arange(len(data)) + self.coefficients[1]
        mse = np.mean((data - predictions) ** 2)
        print(f"LinearRegression: Evaluation MSE = {mse:.3f}")


# =============================================================================
# OOP Concept: Single Inheritance - NeuralNetworkModel inherits from BaseModel
# =============================================================================
class NeuralNetworkModel(BaseModel):
    """Concrete model implementing a neural network."""

    def __init__(self, learning_rate=0.001, epochs=20, layers=None):
        # OOP Concept: Instance Attribute - layers is specific to this class
        if layers is None:
            self.layers = [64, 32, 1]
        else:
            self.layers = layers

        # OOP Concept: super() - calling parent __init__
        config = ModelConfig(model_name="NeuralNetwork", learning_rate=learning_rate, epochs=epochs)
        super().__init__(config)

    # OOP Concept: Method Overriding - overrides parent's abstract method
    def train(self, data):
        # OOP Concept: Instance Method
        layers_str = f"[{', '.join(map(str, self.layers))}]"
        print(f"NeuralNetwork {layers_str}: Training on {len(data)} samples for {self.config.epochs} epochs (lr={self.config.learning_rate})")
        # Use numpy to simulate forward pass (store weights for each layer)
        self.weights = [np.random.randn(self.layers[i], self.layers[i+1]) for i in range(len(self.layers)-1)]

    # OOP Concept: Method Overriding - overrides parent's abstract method
    def evaluate(self, data):
        # OOP Concept: Instance Method
        # Calculate R² score using numpy (coefficient of determination)
        ss_res = np.sum((data - np.mean(data)) ** 2)
        ss_tot = np.sum((data - np.mean(data)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
        accuracy = max(0, r2 * 100)  # Convert R² to accuracy percentage
        print(f"NeuralNetwork: Evaluation Accuracy = {accuracy:.1f}%")


# =============================================================================
# OOP Concept: Aggregation - Trainer receives DataLoader externally
# =============================================================================
class DataLoader:
    """Loads and provides data for training using pandas."""

    def __init__(self, dataset):
        # OOP Concept: Instance Attributes
        self.dataset = dataset

    @classmethod
    def from_csv(cls, filepath, column_name='Salary'):
        """Load data from a CSV file using pandas."""
        df = pd.read_csv(filepath)
        data = df[column_name].values  # Returns numpy array
        return cls(data)

    def get_data(self):
        # OOP Concept: Instance Method
        return self.dataset


# =============================================================================
# OOP Concept: Polymorphism - Trainer works with any BaseModel subclass
# =============================================================================
class Trainer:
    """Orchestrates the training pipeline using polymorphism."""

    def __init__(self, model: BaseModel, data_loader: DataLoader):
        # OOP Concept: Aggregation - Trainer receives DataLoader externally
        self.model = model
        self.data_loader = data_loader

    def run(self):
        # OOP Concept: Polymorphism - works with any BaseModel subclass
        # OOP Concept: Instance Method
        print(f"--- Training {self.model.config.model_name} ---")
        data = self.data_loader.get_data()
        self.model.train(data)
        self.model.evaluate(data)


if __name__ == "__main__":
    # Create model configurations and models
    linear_model = LinearRegressionModel(learning_rate=0.01, epochs=10)
    neural_model = NeuralNetworkModel(learning_rate=0.001, epochs=20, layers=[64, 32, 1])

    # Display config for each model
    print(linear_model.config)
    print(neural_model.config)

    # Display total models created (Class Attribute)
    print(f"\nModels created: {BaseModel.model_count}")

    # Load dataset from CSV (Aggregation - same loader can be used by different trainers)
    data_loader = DataLoader.from_csv("salary_dataset.csv", column_name="Salary")

    # Train Linear Regression
    linear_trainer = Trainer(linear_model, data_loader)
    linear_trainer.run()

    print()

    # Train Neural Network (Polymorphism - same Trainer interface, different model)
    neural_trainer = Trainer(neural_model, data_loader)
    neural_trainer.run()
