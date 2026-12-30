# individual_mobility_network_analysis

This repository contains the analysis code for the paper *Scale-invariant and compressible core-periphery structure in human mobility*.

[GitHub repository](https://github.com/ZPGuiGroupWhu/individual-mobility-network-analysis)

## Repository Layout

```text
individual_mobility_network_analysis/
├── README.md
├── requirements.txt
├── requirements-preprocessing.txt
├── data/
│   ├── D1_YJMob100K/
│   │   ├── IMN/
│   │   └── location_sequence/
│   └── D3_Foursquare/
│       ├── IMN/
│       └── location_sequence/
├── scripts/
│   ├── 01_feature_analysis.py
│   ├── 02_multiscale_core_periphery.py
│   ├── 03_network_compressibility.py
│   ├── _common.py
│   └── run_all.py
└── src/
    ├── data_preprocess/
    │   └── preprocess_utils/
    ├── features/
    ├── multiscale/
    │   └── methods/
    │       ├── container_model/
    │       └── core_periphery/
    ├── compressibility/
    │   └── methods/
    └── utils/
```

## Data

The repository includes preprocessed examples from two datasets used in the paper:

- **D1 — YJMob100K** (`D1_YJMob100K`): anonymized mobile phone positioning data from a metropolitan area in Japan. Each location corresponds to a 500 m × 500 m grid cell.
- **D3 — Foursquare** (`D3_Foursquare`): social media check-ins from cities around the world. Each check-in records a visit to a location.

The private vehicle GPS dataset **D2 — VehicleStaySeq** is not included because access is restricted.

Each example consists of two files:

- `location_sequence/L_*.csv` records the locations an individual visited in chronological order.
- `IMN/G_*.json` stores the corresponding individual mobility network (IMN). Nodes represent visited locations, and edges represent observed movements between them. The network is undirected and has no self-loops. Each edge weight is the number of movements between its endpoints.

## Analysis Steps

### 01. Compare spatial and topological features (`01_feature_analysis.py`)

To assess how mobility patterns vary across individuals, the script measures the number of visited locations, number of trips, average trip length, and radius of gyration. It characterizes network topology using average degree, the power-law exponent of the degree distribution, average clustering coefficient, average path length, and assortativity by degree and visit count. The dispersion index quantifies inter-individual variability in each feature.

### 02. Assess core-periphery structure across spatial scales (`02_multiscale_core_periphery.py`)

The container model uses the spatial proximity of visited locations and the sequence of movements among them to identify nested spatial containers. Each container defines a subnetwork of the locations it encloses and the movements between them. The outermost container represents the full IMN.

The script identifies core and peripheral locations in each subnetwork and tests the observed structure against random networks with the same numbers of nodes and edges. After applying the Benjamini–Hochberg correction within each dataset, it estimates the proportion of subnetworks with significant core-periphery structure in each container-size interval. It reports the overall proportion across all retained subnetworks and the difference between the highest and lowest interval proportions, with confidence intervals obtained by resampling individuals.

### 03. Measure network compressibility (`03_network_compressibility.py`)

Using the subnetworks retained in step 02, the script applies rate-distortion theory to measure how much information can be removed by grouping nodes into clusters. It defines compressibility as the mean entropy reduction across clustering scales divided by the random-walk entropy of the original network. It also computes entropy and mean entropy reduction for Erdős–Rényi random networks for comparison.

## Environment and Usage

### Set up the environment

The analysis was tested with Python 3.12.3. Run the following commands from `individual_mobility_network_analysis/`:

```bash
conda create -n imn python=3.12.3 pip
conda activate imn
python -m pip install -r requirements.txt
```

The included examples are ready to analyze. `requirements-preprocessing.txt` is only needed to preprocess raw trajectories with the scripts in `src/data_preprocess/`.

### Run the analysis

Run all three steps on both example datasets:

```bash
python scripts/run_all.py --dataset all
```

Alternatively, run the scripts individually in the following order. Step 03 reads the filtered subnetwork table from step 02.

```bash
python scripts/01_feature_analysis.py --dataset all
python scripts/02_multiscale_core_periphery.py --dataset all
python scripts/03_network_compressibility.py --dataset all
```

To analyze one dataset, replace `all` with `D1_YJMob100K` or `D3_Foursquare`.

Results are saved in `results/<dataset>/`, with a separate directory for each step. Set the `IMN_RESULTS_DIR` environment variable to change the output directory.
