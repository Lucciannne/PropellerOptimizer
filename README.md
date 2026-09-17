# Propeller Optimizer

A Python-based propeller geometry generator and optimizer that combines **genetic algorithm optimization**, **Blade Element Momentum (BEM) theory** performance prediction, and **3D mesh generation** to design and evaluate propeller configurations.

## Features

- **Airfoil Database**: Loads and parses 1600+ airfoil profiles from a local database, supporting both Selig and Lednicer `.dat` formats
- **Spanwise Airfoil Interpolation**: Smooth PCHIP (monotone cubic) interpolation between airfoil profiles along the blade span
- **Blade Geometry**: Computes smooth chord and twist distributions using monotone cubic interpolation
- **3D Mesh Generation**: Generates watertight, triangulated blade surfaces with proper hub blending
- **Hub Generation**: Creates closed hub geometry with optional nose/tail cone fairings
- **Genetic Algorithm Optimization**: Searches for optimal airfoil selections at each blade station using a population-based GA
- **BEM Performance Prediction**: Evaluates propeller performance (thrust, torque, efficiency) using Blade Element Momentum theory with tip/root loss corrections
- **STL Export**: Exports complete propeller geometry to binary STL for 3D printing or CFD
- **Interactive Visualization**: Matplotlib-based 3D and 2D visualization of airfoils, span distributions, and full propeller

## Architecture

The project follows a modular pipeline architecture:

```
Airfoil Database → Airfoil Loader → Spanwise Interpolation → Blade Mesh → Propeller Assembly → STL Export
                     ↑                       ↑                    ↑
                Config.json ←── BEM Scoring ←── Genetic Algorithm Optimization
```

### Module Overview

| Module | Description |
|--------|-------------|
| `main.py` | Entry point orchestrating the full design pipeline |
| `config.py` | Central configuration with typed dataclasses for propeller, performance, and optimization settings |
| `airfoil_loader.py` | Parses, normalizes, and resamples airfoil `.dat` files (Selig/Lednicer formats) |
| `airfoil_interp.py` | Interpolates airfoil profiles along blade span using PCHIP |
| `blade_geometry.py` | Computes smooth chord/twist distributions from discrete station definitions |
| `blade_mesh.py` | Generates 3D triangulated blade surface from airfoil profiles and geometry |
| `hub.py` | Creates closed hub mesh with ellipsoidal fairings |
| `propeller.py` | Assembles full propeller (blades + hub) and exports to STL |
| `ga_optimizer.py` | Genetic algorithm for airfoil selection + BEM performance prediction |
| `visualize.py` | Matplotlib-based 2D/3D plotting utilities |

## Installation

```bash
git clone https://github.com/Lucciannne/PropellerOptimizer.git
cd PropellerOptimizer

# Create virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate
# Activate (Linux/Mac)
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Requirements

- Python 3.13+
- numpy >= 2.0
- scipy >= 1.13
- matplotlib >= 3.9

## Usage

### Basic Run

```bash
python main.py
```

This will:
1. Load the airfoil database
2. Read configuration from `propeller_config.json`
3. Run the genetic algorithm to optimize airfoil selections
4. Generate the 3D propeller mesh
5. Export `propeller.stl`
6. Display visualization windows for airfoils, span distributions, and the complete propeller

### Configuration

Edit `propeller_config.json` to customize the design. The config has three main sections:

#### Propeller Geometry
```json
{
  "n_blades": 3,
  "radius": 0.5,           // Propeller radius in meters
  "hub_radius": 0.06,      // Hub radius in meters
  "d_to_D": 8.33,          // Radius ratio (propeller radius / hub radius)
  "hub_length": 0.14,      // Hub axial length in meters
  "hub_blend_length": 0.03, // Blend distance for blade-hub transition
  "stations": [...],       // Blade station definitions
  "n_span_points": 80,     // Spanwise mesh resolution
  "n_profile_points": 160  // Airfoil profile resolution
}
```

#### Blade Station Definition
Each station specifies geometry at a radial position (0.0 = hub, 1.0 = tip):
```json
{
  "r_frac": 0.5,          // Fractional radial position
  "chord": 0.055,         // Chord length in meters
  "twist": 18.0,          // Twist angle in degrees
  "airfoil_name": "naca2412" // Airfoil from local database
}
```

#### Performance Settings (BEM)
```json
{
  "objective": "efficiency",  // "efficiency" or "thrust"
  "rpm": 2200,
  "advance_speed": 8.0,       // m/s
  "annuli": 40,               // Number of BEM annuli
  "include_tip_loss": true,
  "include_root_loss": true,
  "minimum_thrust_ratio": 0.9
}
```

#### Optimization Settings (GA)
```json
{
  "enabled": true,
  "population_size": 24,
  "max_generations": 40,
  "patience": 8,              // Early stopping
  "mutation_rate": 0.25,
  "crossover_rate": 0.85,
  "root_thickness_target": 0.18,  // Airfoil shape targets
  "tip_thickness_target": 0.08
}
```

## BEM Theory Implementation

The optimizer uses Blade Element Momentum theory to predict propeller performance:

- **Axial and tangential induction factors** solved iteratively per annulus
- **Prandtl tip and root loss corrections** for realistic performance prediction
- **Cl-alpha relationship** with stall modeling
- **Drag polar** based on airfoil thickness, camber, and trailing-edge gap
- **Convergence criteria**: tolerance of 1e-6, max 60 iterations per annulus

## Genetic Algorithm

The GA optimizes airfoil selection at each blade station:

- **Encoding**: Each individual is a list of airfoil names (one per station)
- **Fitness**: BEM-predicted performance metric (efficiency or thrust)
- **Selection**: Tournament selection (size 3)
- **Crossover**: Uniform crossover (rate 0.85)
- **Mutation**: Random airfoil swap (rate 0.25)
- **Elitism**: Top 4 individuals preserved per generation
- **Termination**: Target score, required improvement, or patience limit

## Visualization

The project provides multiple visualization modes:

- **2D Airfoil Profiles**: Overlay comparison of station airfoils
- **Spanwise Distributions**: Chord and twist vs. span position
- **Interpolated Profiles**: Airfoil shapes at selected span positions
- **3D Blade Wireframe**: Cross-section curves and spanwise lines
- **Full 3D Propeller**: Interactive 3D surface rendering

## Output

- `propeller.stl` - Binary STL file ready for 3D printing or CFD analysis
- Console output with optimization history and BEM performance metrics
- Interactive visualization windows

## References

- Blade Element Momentum theory for propeller design
- Genetic algorithms for aerodynamic optimization
- UIUC Airfoil Database format specifications