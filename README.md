# WAXS Tool (Streamlit)

This repository contains a Streamlit application for working with 1D WAXS linecuts:

- background / solvent / glass subtraction  
- peak fitting (Gaussian, Lorentzian, Gauss+Lorentz)  
- figure export and CSV reporting  
- basic post-fit trend visualization

The application is designed to keep plot styling consistent across all figures via a single global style configuration.

---

## What it does

### Background subtraction (Tab 1)
- Loads 1D linecuts for sample, solvent, and glass
- Applies scaling factors and an optional ROI
- Displays the subtraction result and allows saving the figure

### Peak fitting (Tab 2)
- Fits a selected model (Gaussian / Lorentzian / Gauss+Lorentz) within a chosen q-range
- Visualizes the fit components and residual
- Reports fit parameters, R², and FWHM
- Saves the fit figure and appends results into a CSV file

### Trends (Tab 3)
- Generates scatter-style plots from stored fit results (e.g., peak position, intensity, FWHM, derived spacing)

---

## Repository structure

- `app/` : Streamlit UI (tabs)
- `core/` : fitting, plotting, reporting, naming, style utilities
- `preprocess/` : I/O and subtraction backend
- `outputs/` : generated figures and CSV files (git-ignored)

---

## Input format

The app expects 1D linecuts stored as `.txt` files (two columns recommended):

- column 1: q
- column 2: intensity

---

## Installation (Windows / Git Bash)

From the repository root:

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install -U pip
python -m pip install -e .
python -m pip install streamlit

```

## Usage
Start the Streamlit application from the repository root:

```bash
streamlit run app/app.py

```
## Academic context

This tool was developed and used as part of the WAXS linecut analysis workflow presented in the author’s PhD thesis (University of Groningen, 2026).  
A stable snapshot corresponding to the thesis can be referenced via a tagged release.
