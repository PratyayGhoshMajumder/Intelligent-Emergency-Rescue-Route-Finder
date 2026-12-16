# Intelligent Emergency Rescue Route Finder

CIS4049-N — Artificial Intelligence Foundations | research prototype

## What is included
- `emergency_rescue.py`: complete standalone training, EDA, routing, testing and plot pipeline.
- `emergency_rescue.ipynb`: self-contained equivalent notebook, with explanatory Markdown and inline plots.
- `app.py`: optional Streamlit dashboard; it reads the saved experimental outputs and calculates new routes on demand.
- `requirements.txt`, `requirements_optional.txt`: Python dependencies.
- `results/` (when supplied in the results archive or generated locally): metrics, plots, maps, model artifacts and trial-level data.

## Install and run (Windows, macOS, Linux)
Use Python 3.10–3.12 in a new environment. Put the original uploaded `dft-road-casualty-statistics-collision-2025.csv` beside the source files (it is not duplicated in the source ZIP). Open a terminal in the extracted folder.

```bash
python -m venv .venv
```
Windows: `.venv\Scripts\activate`  
macOS/Linux: `source .venv/bin/activate`

```bash
python -m pip install -r requirements.txt
python emergency_rescue.py --no-show
```
Without `--no-show`, plots display in your Python GUI and may pause until closed. With `--no-show` every plot is still saved in `results/`. For a quick trial, use `--epochs 5 --pairs 3`; the default performs up to 18 ANN epochs and 10 OD pairs × 4 scenarios × 4 algorithms. The full CSV is used, not an artificial subset.

## Notebook / Google Colab
Open `emergency_rescue.ipynb` and Run All. Install dependencies first (the first notebook cell shows the command). In Colab upload the CSV and place it in `/content`, then set `DATA_PATH` in the configuration cell if needed. All charts and reports are displayed as cells execute. The notebook contains the whole implementation, not a dependency on the .py file.

## Real-road option (recommended for final report)
STATS19 is a collision-event database. It has no connected road graph, travel speeds, travel-time labels, live traffic or closures. Therefore the default offline network is an explicitly **simulated grid** centred on a data-derived historical collision cluster. It is not a road map. The optional OSM mode adds actual directional road topology, with estimated free-flow time and simulated disruptions.

```bash
python -m pip install -r requirements_optional.txt
python emergency_rescue.py --network osm --output results_osm --no-show
```
The first OSM run needs network access to the Overpass API; a GraphML source cache is created in the output folder. You can reuse a compatible WGS84 OSMnx driving graph using `--graphml path/to/graph.graphml`. For notebook execution change `NETWORK_MODE` to `osm` and `OUTPUT_DIR` to `results_osm`. Internet/API availability is not guaranteed; no automatic switch to demo mode is made. Use separate output folders for different runs or remove outdated cached source graphs when changing the radius. OSM mode collapses parallel edges to the fastest estimated edge and retains the largest strongly connected component. Maps use schematic straight node-to-node lines, not full road geometries. Real emergency deployment is out of scope.

## Optional Streamlit
```bash
python -m pip install -r requirements_optional.txt
python -m streamlit run app.py
```
Select `results` or `results_osm` in the sidebar after executing the corresponding pipeline. Choose origin, destination, scenario, algorithm and risk weight. The map uses online basemap tiles. No model retraining is required in Streamlit.

## Methods and interpretation
- Target: DfT collision severity codes 1=fatal, 2=serious, 3=slight. It is the severity of an already reported collision, NOT probability of collision occurrence or ambulance journey time. The raw official collision file may be provisional or revised; check the publication and data guide.
- Negative categorical codes become missing; legitimate negative longitude remains. Other published unknown categories are kept as nominal codes. Missing numerical values are imputed using training medians; categorical missing uses a separate category. Date features are cyclic; no casualty counts, casualty-derived severity, police response, IDs or post-outcome features are predictors.
- Splits use disjoint chronological dates (70/15/15 approximately); preprocessing fits on train only. Random Forest and XGBoost use balanced sample weights; the ANN uses class-weighted cross entropy, dropout and validation macro-F1 early stopping. Majority class baseline is included. The best nonbaseline classifier is selected on validation macro-F1, not test accuracy. Calibration is fitted on the same validation set and test log loss is reported. It is an approximate calibration, not independently validated external calibration.
- The model predicts historical collision severity probabilities on training observations. The routing proxy uses nearby predictions (350 m midpoint radius), smoothed toward the training mean; weights 1 for fatal, 0.5 for serious and 0 for slight are illustrative. This is not an exposure-adjusted crash rate. No traffic volume or non-collision examples are present. The historical scores are in-sample model estimates; external validation is needed.
- Time cost = estimated seconds. Risk objective = seconds × (1 + risk weight × severity proxy). Compare Dijkstra/A* with identical costs, and Risk Dijkstra/Risk A* with identical risk costs. A* heuristic = geodesic distance / maximum edge speed (lower bound); paired optimality checks are assertions. Default weight 2 is a configurable experiment parameter. The risk score need not fall on every route; it is one part of a time/risk trade-off.
- Scenarios: normal, simulated congestion, single directed road closure, unreachable destination. Repeated seeded OD trials, success rate, distance, estimated minutes, time-weighted severity proxy, weighted cost, expanded nodes, execution time and weight sensitivity. No real operational response-time improvement is claimed.
- 8 EDA plots, 4 confusion matrices, 2 model evaluation charts, 4 routing plots plus interactive map. CSVs contain the computed metrics. `ml_pipeline.joblib` and `ann.pt` are locally trained artifacts; never load untrusted serialized model files.
- Limitations: severe class imbalance, single-year data, location proxy bias, provisional records, no live traffic or hospital/vehicle availability, no non-collision exposure, simplified graph/edge geometry, simulation and hardware-specific timing. ANN is appropriate for tabular data; LSTM is omitted because independent collision events are not a traffic sensor time series.

## Brief alignment and report tasks still required
The code supports implementation, evidence and experimental validation (40 marks). It does not replace the systematic scientific literature review (40 marks), or your critical commercial/professional discussion (20 marks) and personal reflection. Include literature search strategy and synthesis, limitations, reliability and safety, ethical/privacy/security issues, cost and deployment feasibility. Use your actual figures and discuss the results honestly, including poor minority-class performance if observed. Report limit: 4,000 words. The brief conflicts on video duration (5–10 minutes on pp. 2–3; 2–3 minutes on p. 7); confirm with module leader. Submit report, Python source, supporting experimental files and voice-over video with student ID/name in filenames.

## Data and reference links
- UK Department for Transport: https://www.gov.uk/government/statistical-data-sets/road-safety-open-data (download and official data guide)
- OpenStreetMap: https://www.openstreetmap.org/copyright (ODbL; attribution)
- OSMnx: https://osmnx.readthedocs.io/en/stable/user-reference.html
- Scikit-learn: https://scikit-learn.org/stable/
- PyTorch: https://pytorch.org/docs/stable/

Use these as technical/data sources and conduct your own systematic literature review of peer-reviewed papers on severity prediction, cost-sensitive classification, A* routing and emergency decision support.

## Verification performed
The standalone script and notebook were both executed against the supplied 101,525-row collision CSV in offline demo mode. The notebook contains actual executed outputs. `verify_routes.py` independently cross-checks each route against NetworkX's Dijkstra implementation:

```bash
python verify_routes.py --output results
# For actual OSM experiment results, use --output results_osm.
```

The supplied demo run passed all 160 independent checks, including intentionally unreachable destinations. The optional OSM download and Streamlit UI were not executed in the build environment because those optional packages/services were not available; their source was syntax-checked (where applicable). Do not treat the demo results as performance evidence on real roads. The full results are saved in the complete ZIP. Retain your original CSV separately and rename submission files according to the university's student-ID convention.
