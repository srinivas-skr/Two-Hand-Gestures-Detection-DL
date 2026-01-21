# Two-Hand Gestures Detection using Deep Learning

A gesture phase segmentation system using deep learning techniques for temporal segmentation and classification of hand gestures. This project implements multiple neural network architectures including LSTM, LTC (Liquid Time-Constant), CTRNN, NODE, and CTGRU.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## 📋 Overview

This project addresses the **Gesture Phase Segmentation** problem, which involves temporal segmentation of gestures to identify distinct phases:

| Phase | Code | Description |
|-------|------|-------------|
| **D** | 0 | Rest position (default) |
| **P** | 1 | Preparation |
| **S** | 2 | Stroke |
| **H** | 3 | Hold |
| **R** | 4 | Retraction |

## 🏗️ Model Architectures

The project implements several state-of-the-art recurrent neural network architectures:

- **LSTM** - Long Short-Term Memory networks
- **LTC** - Liquid Time-Constant networks (with Semi-Implicit, Explicit, and Runge-Kutta solvers)
- **CTRNN** - Continuous-Time Recurrent Neural Networks
- **NODE** - Neural Ordinary Differential Equations
- **CTGRU** - Continuous-Time Gated Recurrent Units

## 📁 Project Structure

```
├── gestures.py          # Main training script
├── ltc_model.py         # LTC cell implementation
├── ctrnn_model.py       # CTRNN, NODE, CTGRU implementations
├── data/
│   └── gesture/
│       ├── *_raw.csv    # Raw gesture data
│       ├── *_va3.csv    # Processed gesture data
│       └── data_description.txt
└── results/
    └── gesture/         # Training results and saved models
```

## 🚀 Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/srinivas-skr/Two-Hand-Gestures-Detection-DL.git
   cd Two-Hand-Gestures-Detection-DL
   ```

2. **Create virtual environment**
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # Linux/Mac
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install numpy pandas tensorflow
   ```

## 💻 Usage

### Basic Training

```bash
# Train with default LSTM model
python gestures.py

# Train with specific model type
python gestures.py --model lstm --size 32 --epochs 200

# Train with LTC model
python gestures.py --model ltc --size 32 --epochs 200
```

### Command Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--model` | `lstm` | Model type: `lstm`, `ltc`, `ltc_rk`, `ltc_ex`, `ctrnn`, `node`, `ctgru` |
| `--size` | `32` | Number of hidden units |
| `--epochs` | `200` | Number of training epochs |
| `--log` | `1` | Logging frequency (every N epochs) |

### Example Commands

```bash
# LSTM with 64 units
python gestures.py --model lstm --size 64 --epochs 300

# LTC with Runge-Kutta solver
python gestures.py --model ltc_rk --size 32 --epochs 200

# CTRNN model
python gestures.py --model ctrnn --size 32 --epochs 200

# Neural ODE
python gestures.py --model node --size 32 --epochs 200
```

## 📊 Dataset

The dataset consists of gesture recordings from multiple participants:

- **Training files**: `a1_va3.csv`, `a2_va3.csv`, `a3_va3.csv`, `b1_va3.csv`, `b3_va3.csv`, `c1_va3.csv`, `c3_va3.csv`
- **Features**: 32 input features per timestep
- **Sequence length**: 32 timesteps
- **Classes**: 5 gesture phases (D, P, S, H, R)

### Data Split
- Training: 75%
- Validation: 10%
- Test: 15%

## 📈 Results

Results are saved to `results/gesture/` directory:
- `{model}_{size}.csv` - Training metrics
- `{model}_{size}_best.weights.h5` - Best model weights

### Sample Output

```
Epochs 000, train loss: 1.59, train accuracy: 26.08%, valid accuracy: 34.38%
Epochs 050, train loss: 0.85, train accuracy: 65.23%, valid accuracy: 62.50%
Epochs 100, train loss: 0.52, train accuracy: 78.45%, valid accuracy: 75.21%
```

## 🔬 Technical Details

### LTC (Liquid Time-Constant) Networks
- Implements biologically-inspired neural dynamics
- Supports multiple ODE solvers: Semi-Implicit, Explicit, Runge-Kutta
- Adaptive time constants for handling temporal sequences

### CTRNN (Continuous-Time RNN)
- Models continuous dynamics with configurable time constants
- Global feedback option for enhanced temporal modeling

### NODE (Neural ODE)
- Fourth-order Runge-Kutta integration
- Continuous-depth neural networks

## 📚 References

1. Madeo, R. C. B., Lima, C. A. M., & Peres, S. M. (2013). *Gesture Unit Segmentation using Support Vector Machines*. SAC '13.

2. Wagner, P. K., Peres, S. M., Madeo, R. C. B., Lima, C. A. M., & Freitas, F. A. (2014). *Gesture Unit Segmentation Using Spatial-Temporal Information and Machine Learning*. FLAIRS.

3. Hasani, R., et al. (2021). *Liquid Time-constant Networks*. AAAI.

## 📄 License

This project is licensed under the MIT License.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

---

**Dataset Source**: University of São Paulo, School of Arts, Sciences and Humanities
