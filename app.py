"""Optional Streamlit interface: load completed experiment outputs and run new searches."""
# Import dashboard and reusable routing functions.
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
import folium
import streamlit as st
import streamlit.components.v1 as components
# Routing-only dependencies: no scikit-learn, SciPy, XGBoost or PyTorch imports.
import heapq
import itertools
import math
import time

# The original search algorithms are preserved here to avoid importing the training pipeline.
SEED=42

ALGORITHMS=['Dijkstra','A*','Risk Dijkstra','Risk A*']

def haversine(a,b):
    la,lo=np.radians(a); lb,lp=np.radians(b)  # Convert coordinates.
    z=np.sin((lb-la)/2)**2+np.cos(la)*np.cos(lb)*np.sin((lp-lo)/2)**2  # Great-circle expression.
    return float(6371000*2*np.arcsin(np.sqrt(np.clip(z,0,1))))

def search(G,source,target,algorithm,risk_weight=2.):
    start=time.perf_counter(); risk_mode='Risk' in algorithm  # Select objective and measure runtime.
    if source not in G or target not in G: raise ValueError('Unknown source or target.')  # Validate inputs.
    if risk_weight<0: raise ValueError('Risk weight must be nonnegative.')  # Maintain nonnegative costs.
    vmax=max((d['length']/d['seconds'] for _,_,d in G.edges(data=True)),default=1.)  # Upper bound on edge speeds.
    def heuristic(n):  # Admissible lower bound for both cost functions.
        return haversine((G.nodes[n]['lat'],G.nodes[n]['lon']),(G.nodes[target]['lat'],G.nodes[target]['lon']))/vmax if 'A*' in algorithm else 0.  # Zero for Dijkstra.
    tie=itertools.count(); q=[(heuristic(source),next(tie),0.,source)]; best={source:0.}; parent={}; expanded=0; path=[]  # Frontier state.
    while q:  # Explore nodes by priority.
        _,_,g,u=heapq.heappop(q)  # Lowest f-score.
        if g>best.get(u,math.inf)+1e-9: continue  # Ignore stale entries.
        expanded+=1  # Count expanded nodes.
        if u==target:  # Reconstruct valid route.
            path=[u]
            while u!=source: u=parent[u]; path.append(u)  # Trace predecessors.
            path.reverse(); break  # Source to target.
        for v,d in G[u].items():  # Outgoing unblocked edges.
            new=g+d['seconds']*(1+risk_weight*d['risk'] if risk_mode else 1)  # Seconds-equivalent objective.
            if new<best.get(v,math.inf)-1e-9:  # Relax edge.
                best[v]=new; parent[v]=u; heapq.heappush(q,(new+heuristic(v),next(tie),new,v))  # Queue update.
    elapsed=(time.perf_counter()-start)*1000; es=[G[u][v] for u,v in zip(path,path[1:])]  # Timed result and edges.
    sec=sum(d['seconds'] for d in es); risk=sum(d['seconds']*d['risk'] for d in es)  # Time-weighted proxy.
    return path,dict(success=bool(path),distance_km=sum(d['length'] for d in es)/1000 if path else np.nan,estimated_minutes=sec/60 if path else np.nan,severity_proxy=risk/sec if sec else (0. if path else np.nan),risk_weighted_minutes=(sec+risk_weight*risk)/60 if path else np.nan,objective_seconds=best[target] if path else np.nan,expanded_nodes=expanded,runtime_ms=elapsed)

def scenario_graph(G,scenario,source,target,rng):
    H=G.copy()  # Preserve original graph.
    if scenario=='Congestion':  # Simulated slowdown.
        edges=list(H.edges()); chosen=rng.choice(len(edges),max(1,len(edges)//4),replace=False)  # Seeded quarter of roads.
        for i in chosen: u,v=edges[i]; H[u][v]['seconds']*=2  # Double time.
    elif scenario=='Blockage':  # Close an actual baseline path segment.
        path,_=search(G,source,target,'A*'); edges=list(zip(path,path[1:]))  # Identify road.
        if edges: H.remove_edge(*edges[len(edges)//2])  # Force rerouting.
    elif scenario=='Unreachable': H.remove_edges_from(list(H.in_edges(target)))  # Failure scenario.
    return H

# Configure a wide, clearly labelled research interface.
st.set_page_config(page_title='Emergency Rescue Route Finder',layout='wide')
st.title('Intelligent Emergency Rescue Route Finder')
st.caption('Academic research prototype — not for live emergency navigation.')
# Resolve relative result paths against this app's folder, not the current terminal directory.
base = Path(__file__).resolve().parent
# Identify the directory containing app.py
base = Path(__file__).resolve().parent

# Automatically detect the results folder
default_folder = (
    'results'
    if (base / 'results' / 'routing_network.graphml').exists()
    else '.'
)

# Select the available experiment output directory
folder = Path(
    st.sidebar.text_input(
        'Experiment output folder',
        default_folder
    )
).expanduser()
if not folder.is_absolute():
    folder = base / folder
if not (folder/'routing_network.graphml').exists():  # Require completed experiment first.
    st.error(f'No saved routing graph found at {folder / "routing_network.graphml"}. Extract the original project ZIP including its results folder, or generate results using the training notebook.')
    st.stop()

@st.cache_data
def read_graph(path,modified):
    return nx.read_graphml(path)  # Cache the graph until the file changes.

# Load graph and show its provenance before offering routes.
file=folder/'routing_network.graphml'
G=read_graph(str(file),file.stat().st_mtime)
mode=G.graph.get('network_mode','unknown')
st.warning('SIMULATED GRID: lines are not real roads.' if mode=='demo' else 'OSM road topology with estimated speeds; map lines connect nodes schematically.')
st.info('Hazard score represents predicted severity conditional on a recorded collision, not crash probability. Closures and congestion are simulated.')
route_tab,model_tab,analysis_tab=st.tabs(['Route finder','Model evaluation','Data and experiments'])
with route_tab:
    nodes=list(G.nodes)  # Use actual graph node IDs.
    def node_label(n):  # Show useful coordinates in selectors.
        d=G.nodes[n]
        return f"{n} ({d['lat']:.5f}, {d['lon']:.5f})"
    col1,col2=st.columns(2)  # Origin and destination controls.
    source=col1.selectbox('Origin',nodes,format_func=node_label)
    target=col2.selectbox('Destination',nodes,index=len(nodes)-1,format_func=node_label)
    scenario=st.selectbox('Scenario',['Normal','Congestion','Blockage','Unreachable'])  # Change network conditions.
    algorithm=st.selectbox('Search algorithm',ALGORITHMS,index=3)  # Select algorithm.
    weight=st.slider('Risk weight',0.,8.,2.,.5)  # Explore trade-offs.
    if source==target:  # Prevent meaningless experiment.
        st.warning('Choose different origin and destination nodes.')
    else:
        H=scenario_graph(G,scenario,source,target,np.random.default_rng(SEED))  # Reproducible scenario.
        rows=[]; paths={}  # Compare each algorithm on the same graph.
        for alg in ALGORITHMS:
            path,metrics=search(H,source,target,alg,weight)  # Compute dynamically.
            rows.append({'Algorithm':alg,**metrics}); paths[alg]=path
        result=pd.DataFrame(rows).set_index('Algorithm'); chosen=result.loc[algorithm]  # Selected result.
        if not chosen.success: st.error('No feasible route under these conditions.')  # Handle blocked destinations.
        else:
            a,b,c,d=st.columns(4)  # Actual computed KPIs.
            a.metric('Distance',f"{chosen.distance_km:.2f} km")
            b.metric('Estimated time',f"{chosen.estimated_minutes:.2f} min")
            c.metric('Severity proxy',f"{chosen.severity_proxy:.3f}")
            d.metric('Search runtime',f"{chosen.runtime_ms:.2f} ms")
        center=[G.nodes[source]['lat'],G.nodes[source]['lon']]  # Map centre.
        m=folium.Map(location=center,zoom_start=13)  # Online tiles are optional for viewing.
        for label,n in [('Origin',source),('Destination',target)]:  # Show endpoints.
            p=G.nodes[n]; folium.Marker([p['lat'],p['lon']],tooltip=label).add_to(m)
        for alg,color in zip(ALGORITHMS,['blue','orange','purple','green']):  # Display route alternatives.
            path=paths[alg]
            if path:
                coords=[(G.nodes[n]['lat'],G.nodes[n]['lon']) for n in path]
                layer=folium.FeatureGroup(name=alg,show=alg==algorithm)
                folium.PolyLine(coords,color=color,weight=5,tooltip=alg).add_to(layer); layer.add_to(m)
        folium.LayerControl().add_to(m); components.html(m._repr_html_(),height=530)  # Interactive map.
        st.dataframe(result, use_container_width=True)  # Full comparison.
        st.download_button('Download route comparison',result.to_csv(),'route_comparison.csv')  # Export current run.
with model_tab:
    metrics=folder/'model_metrics.csv'  # Actual saved test metrics.
    if metrics.exists():
        df=pd.read_csv(metrics); st.dataframe(df,use_container_width=True)
        st.bar_chart(df.set_index('model')[['accuracy','macro_f1','kappa','macro_roc_auc']])
    for report in sorted(folder.glob('report_*.csv')):  # Read saved classification reports without importing ML libraries.
        with st.expander(report.stem.replace('report_', 'Classification report: ').replace('_', ' ')):
            st.dataframe(pd.read_csv(report), use_container_width=True)
    for file in sorted(folder.glob('cm_*.png')): st.image(str(file),caption=file.stem)  # Confusion matrices.
    if (folder/'09_ann_loss.png').exists(): st.image(str(folder/'09_ann_loss.png'))  # Learning curves.
with analysis_tab:
    if (folder/'route_summary.csv').exists(): st.dataframe(pd.read_csv(folder/'route_summary.csv'),use_container_width=True)  # Scenario results.
    for file in sorted(folder.glob('[0-9][0-9]_*.png')): st.image(str(file),caption=file.stem)  # Saved analysis figures.
