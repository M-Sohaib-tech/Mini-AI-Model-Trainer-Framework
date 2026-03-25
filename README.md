# AI Trainer Framework

A mini AI model trainer framework that demonstrates core OOP concepts in Python including attributes, inheritance, composition, aggregation, methods, polymorphism, super(), and abstraction.

## Features

- **ModelConfig**: Composition pattern for storing model configuration
- **BaseModel**: Abstract base class demonstrating abstraction
- **LinearRegressionModel**: Single inheritance implementation
- **NeuralNetworkModel**: Single inheritance with custom layers
- **DataLoader**: Data loading using pandas
- **Trainer**: Polymorphism - works with any BaseModel subclass

## Installation

### Using uv (Recommended)

```bash
# Install uv if not already installed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create virtual environment and install dependencies
uv venv

# Activate virtual environment
# Windows:
.venv\Scripts\activate
# Unix/macOS:
source .venv/bin/activate

# Install all dependencies
uv pip install -r requirements.txt
```

### Alternative: Direct uv install

```bash
# Install dependencies directly
uv pip install numpy pandas python-dotenv
```

## Configuration

1. Copy the example environment file:
```bash
cp .env.example .env
```

2. Edit `.env` to customize settings:
- `LEARNING_RATE`: Model learning rate
- `EPOCHS`: Number of training epochs
- `DATA_FILE_PATH`: Path to the dataset CSV
- `DATA_COLUMN_NAME`: Column to use for training
- `RANDOM_SEED`: For reproducibility

## Usage

```bash
python ai_trainer_framework.py
```

## Project Structure

```
oop-project/
├── ai_trainer_framework.py    # Main framework code
├── salary_dataset.csv         # Training data
├── .env                       # Environment configuration
├── .env.example              # Example environment file
├── pyproject.toml            # Project metadata and config
├── requirements.txt          # Python dependencies
├── .gitignore                # Git ignore patterns
└── README.md                 # This file
```

## OOP Concepts Demonstrated

1. **Attributes**: Instance and class attributes
2. **Inheritance**: Single inheritance from BaseModel
3. **Composition**: ModelConfig composed in BaseModel
4. **Aggregation**: Trainer receives DataLoader externally
5. **Polymorphism**: Trainer works with any BaseModel subclass
6. **Abstraction**: Abstract base class with abstract methods
7. **super()**: Calling parent class methods
8. **Magic Methods**: __repr__ implementation

## License

MIT License
