# PropellerOptimizer

A Python, genetic-algorithm-driven propeller geometry optimizer.

It searches a large airfoil database to find a better station-by-station airfoil assignment for a propeller blade. The optimizer can target either efficiency or thrust, then evaluates candidates with a BEM-style objective using the operating point defined in `propeller_config.json`.

## What it does

- Optimizes the `airfoil_name` at each blade station
- Keeps the spanwise geometry from your config
- Scores candidates with a BEM objective
- Supports either efficiency or thrust as the optimization target
- Builds a 3D propeller mesh and exports `propeller.stl`
- Visualizes airfoils, span distributions, and the finished propeller
- Uses a local database of 1600+ airfoils

## Repository layout

- `main.py` - entry point
- `config.py` - propeller, performance, and GA settings
- `ga_optimizer.py` - genetic optimizer and BEM scoring
- `propeller_config.json` - editable project configuration
- `airfoils/` - airfoil database
- `visualize.py` - plotting helpers

## Setup

```bash
git clone https://github.com/Lucciannne/PropellerOptimizer.git
cd PropellerOptimizer
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

## Configure

Edit `propeller_config.json` to tune the design and optimization:

- `propeller` - blade stations, blade count, radius, hub size, mesh resolution
- `performance` - objective mode and BEM operating point
- `optimization` - GA population, mutation, stopping criteria, verbosity

## Requirements

- Python 3.13 or newer 