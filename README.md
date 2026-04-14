# Analysis Code

This directory contains the neutral analysis-code scaffold for the manuscript:

`Directional dependence as an early structural precursor of systemic fragility in global EV mass-flow trade networks`

## Core scientific question

The analysis is organized around one discriminating question:

- does `directional dependence` explain later systemic fragility in the EV mass-flow network better than standard `undirected concentration/connectivity` summaries?

## Main script groups

### Benchmark layer

- `run_ev_benchmark.py`

### Mechanism-discrimination layer

- `run_ev_mechanism_lock.py`
- `run_ev_directional_dose_response.py`

### Ordered-propagation and consequence layer

- `run_ev_incremental_inference.py`
- `run_ev_stage_propagation.py`
- `run_ev_midstream_episode_consequence.py`

## Shared package

The `analysis/` subpackage defines the generic path layout, dataset assembly, and benchmark helpers.

## Scope note

This public stub starts at the analysis layer rather than the full raw-data engineering layer.

Some downstream scripts assume that a small set of intermediate tables already exists in `outputs/`, especially:

- `ev_modeling_dataset.csv`
- `ev_mass_segment_mechanism_cross_target_stability.csv`
- `ev_mass_segment_mechanism_multitarget_map.csv`

## Expected non-public input layout

The scripts assume that user-supplied source data are staged at:

- `../data_source/EV_SupplyChain_Strategy/src/comtrade_csv/`
- `../data_source/EV_SupplyChain_Strategy/src/历年逐月/`
- `../data_source/EV_SupplyChain_Strategy/src/outputs_dwrc/`
- `../data_source/EV_SupplyChain_Strategy/src/outputs_micro_fragmentation/`

Optional Natural Earth shapefiles for the world-map context panel should be placed at:

- `../third_party_geodata/ne_110m_admin_0_countries/`

## Outputs

All reproduced analysis outputs are written to:

- `outputs/`

## Minimal run order

1. `python run_ev_benchmark.py`
2. provide the precomputed mechanism tables required by the downstream scripts
3. `python run_ev_mechanism_lock.py`
4. `python run_ev_directional_dose_response.py`
5. `python run_ev_incremental_inference.py`
6. `python run_ev_stage_propagation.py`
7. `python run_ev_midstream_episode_consequence.py`
