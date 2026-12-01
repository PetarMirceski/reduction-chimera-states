# Adjoint-based reduction approach for position and phase control of chimera states

Research code for Ott-Antonsen (OA) reduced-order modeling and control of chimera states in nonlocally coupled Kuramoto-Sakaguchi oscillator rings: the stationary chimera and its adjoint (position- and phase-response) functions, an optimal static trap for the chimera core, capture by weak frequency heterogeneity, and checks of all of these against direct simulations of the finite-$N$ oscillator ring.

## Setup

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.13.

```bash
uv sync
uv run --with jupyterlab jupyter lab
```

The figures use LaTeX (`text.usetex: True` in [matplotlibrc](matplotlibrc)), so a LaTeX installation with `amsmath`, `bm`, `lmodern` and `siunitx` is needed. 
Run the notebooks from the repository root.

## Contents

Shared code lives in [oa_model.py](oa_model.py) (Kuramoto and OA right-hand sides, the stationary chimera solver, the adjoint and the response functions $Q$ and $R$, core position and drift zeros) and [plotting.py](plotting.py) (the figure that compares OA and finite-$N$ core capture under a control).

The notebooks, in the order of the paper's figures:

- [chimera.ipynb](chimera.ipynb) grows a chimera from random phases in an $N = 50\,000$ ring and plots it (`paper_plots/1.pdf`).

- [oa_response.ipynb](oa_response.ipynb) computes the stationary OA chimera and its response functions $Q$ and $R$, checks their biorthogonality, and tests them against point kicks in the OA equation (`paper_plots/2.pdf`). 

- [kick_response.ipynb](kick_response.ipynb) kicks blocks of oscillators in the $N = 200\,000$ ring and compares the measured shifts of the core position $X$ and phase $\varphi$ with the predictions $S_Q$ and $S_R$ (`paper_plots/3.pdf`). The kick runs are expensive may take a couple of hours; see below.

- [sine_control.ipynb](sine_control.ipynb) moves the core to a target position with the control $u(x) = \varepsilon \sin x$ (`paper_plots/4.pdf`).

- [optimal_control.ipynb](optimal_control.ipynb) does the same with the optimal trap $u \propto S_Q'(x - X^\ast)$ at equal control energy (`paper_plots/5.pdf`).

## Running

Each notebook runs top to bottom and writes its figure to `paper_plots/`.

The finite-$N$ kick experiment is expensive. 
It runs in parallel and caches its result in `data/`, so later runs only load it. 
It is run from [kick_response.ipynb](kick_response.ipynb) (cache `data/micro_kick_response_ring.npz`) .

Delete the cache file to force a fresh run.
