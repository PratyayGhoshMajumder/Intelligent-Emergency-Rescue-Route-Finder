"""STATS19 collision severity and emergency routing research prototype."""
# Imports and reproducible CPU configuration.
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('MKL_NUM_THREADS','2')
import argparse, itertools, heapq, math, time, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from scipy.spatial import cKDTree
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (classification_report, confusion_matrix, ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score, cohen_kappa_score, f1_score, precision_score, recall_score, roc_auc_score, log_loss)
from xgboost import XGBClassifier
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import folium
import joblib

# Official DfT labels; use context features, excluding casualties and severity derivatives.
SEED=42
DATA_NAME='dft-road-casualty-statistics-collision-2025.csv'
LABELS=['Fatal','Serious','Slight']
CAT=['first_road_class','road_type','junction_detail','junction_control','light_conditions','weather_conditions','road_surface_conditions','urban_or_rural_area']
NUM=['speed_limit','latitude','longitude','hour_sin','hour_cos','weekday_sin','weekday_cos']
FEATURES=CAT+NUM
ALGORITHMS=['Dijkstra','A*','Risk Dijkstra','Risk A*']

# %% 1. Cleaning and descriptive analysis

def clean_data(path):
    """Validate the dataset, remove duplicates, clean sentinel codes and derive time features."""
    raw=pd.read_csv(path,low_memory=False,dtype={'collision_index':str})  # Load real observations.
    print('RAW SHAPE:',raw.shape,'\n',raw.head().to_string(index=False))  # Inspect source.
    print('\nTYPES:\n',raw.dtypes.to_string(),'\nMISSING:\n',raw.isna().sum().to_string())  # Audit columns.
    print('\nNEGATIVE NUMERIC VALUES:\n',raw.select_dtypes('number').lt(0).sum().to_string())  # Sentinel audit (includes legitimate longitude).
    required=set(CAT+['collision_index','collision_severity','speed_limit','latitude','longitude','date','time'])  # Required schema.
    if required-set(raw): raise ValueError(f'Missing columns: {required-set(raw)}')  # Fail clearly.
    df=raw.drop_duplicates('collision_index').copy()  # One record per collision.
    df['date_parsed']=pd.to_datetime(df.date,dayfirst=True,errors='coerce')  # Parse UK dates.
    clock=pd.to_datetime(df.time,format='%H:%M',errors='coerce')  # Parse time safely.
    df['hour']=clock.dt.hour+clock.dt.minute/60  # Decimal hours.
    df['weekday']=df.date_parsed.dt.dayofweek; df['month']=df.date_parsed.dt.month  # Calendar features.
    df=df.loc[df.collision_severity.isin([1,2,3]) & df.date_parsed.notna()].copy()  # Valid labels and dates.
    for c in CAT:  # Clean categorical codes without ordinal assumptions.
        v=pd.to_numeric(df[c],errors='coerce'); df[c]=v.mask(v<0).astype(float)  # Negative codes are missing.
    df['speed_limit']=pd.to_numeric(df.speed_limit,errors='coerce').where(lambda x:x.between(1,100))  # MPH.
    for c,lo,hi in [('latitude',49,61),('longitude',-9,3)]:  # Broad GB bounds.
        df[c]=pd.to_numeric(df[c],errors='coerce').where(lambda x:x.between(lo,hi))  # Reject invalid coordinates.
    for c,period in [('hour',24),('weekday',7)]:  # Encode periodic time.
        df[c+'_sin']=np.sin(2*np.pi*df[c]/period); df[c+'_cos']=np.cos(2*np.pi*df[c]/period)  # Cyclic features.
    df['target']=df.collision_severity.astype(int)-1  # Zero-based labels.
    df['severity_label']=df.target.map(dict(enumerate(LABELS)))  # Readable labels.
    df=df.sort_values(['date_parsed','collision_index']).reset_index(drop=True)  # Chronological order.
    print('\nCLEAN SHAPE:',df.shape,'Removed:',len(raw)-len(df),'\nDate range:',df.date_parsed.min(),df.date_parsed.max())  # Audit.
    print('\nFEATURE MISSING:\n',df[FEATURES].isna().sum().to_string(),'\nSUMMARY:\n',df[NUM].describe().round(3).to_string())  # Summary.
    print('\nCLASS COUNTS:\n',df.severity_label.value_counts().to_string())  # Imbalance.
    return df  # Preserve missing features for train-only imputation.


def finish(fig,name,out,show=True):
    fig.tight_layout(); fig.savefig(out/f'{name}.png',dpi=140,bbox_inches='tight')  # Save report evidence.
    if show: plt.show()  # Render all plots in notebook / GUI.
    plt.close(fig)  # Free memory.


def eda(df,out,show=True):
    counts=df.severity_label.value_counts().reindex(LABELS,fill_value=0)  # Severity counts.
    fig,ax=plt.subplots(figsize=(7,4)); counts.plot.bar(ax=ax,rot=0); ax.set(title='Collision severity counts',ylabel='Collisions'); finish(fig,'01_severity_columns',out,show)  # Column chart.
    fig,ax=plt.subplots(figsize=(6,5)); counts.plot.pie(ax=ax,autopct='%1.1f%%',ylabel=''); ax.set_title('Reported collision severity share'); finish(fig,'02_severity_pie',out,show)  # Pie chart.
    month=pd.crosstab(df.month,df.severity_label).reindex(columns=LABELS,fill_value=0)  # Monthly counts.
    fig,ax=plt.subplots(figsize=(9,4)); month.plot.bar(stacked=True,ax=ax,rot=0); ax.set(title='Monthly collisions by severity',xlabel='Month',ylabel='Collisions'); finish(fig,'03_month_stacked',out,show)  # Stacked bars.
    road=pd.crosstab(df.road_type.fillna(-1),df.severity_label).reindex(columns=LABELS,fill_value=0)  # Road code groups.
    fig,ax=plt.subplots(figsize=(9,4)); road.plot.bar(ax=ax,rot=0); ax.set(title='Severity by DfT road type code',xlabel='Road type (-1 missing)',ylabel='Collisions'); finish(fig,'04_road_clustered_columns',out,show)  # Grouped columns.
    weather=pd.crosstab(df.weather_conditions.fillna(-1),df.severity_label,normalize='index').reindex(columns=LABELS,fill_value=0)  # Conditional proportions.
    fig,ax=plt.subplots(figsize=(9,5)); weather.plot.barh(ax=ax); ax.set(title='Severity proportions by DfT weather code',xlabel='Share of recorded collisions',ylabel='Weather code'); finish(fig,'05_weather_clustered_bars',out,show)  # Clustered horizontal bars.
    fig,ax=plt.subplots(figsize=(9,4)); df.groupby(df.hour.floordiv(1)).size().plot(ax=ax,marker='o'); ax.set(title='Collisions by hour',xlabel='Hour',ylabel='Collisions'); finish(fig,'06_hourly',out,show)  # Temporal line.
    corr=df[NUM].corr(); fig,ax=plt.subplots(figsize=(8,6)); im=ax.imshow(corr,vmin=-1,vmax=1,cmap='coolwarm')  # Correlation heatmap.
    ax.set_xticks(range(len(corr)),corr.columns,rotation=45,ha='right'); ax.set_yticks(range(len(corr)),corr.columns); fig.colorbar(im,ax=ax); ax.set_title('Numeric feature correlations'); finish(fig,'07_correlation',out,show)  # Labels.
    geo=df.dropna(subset=['latitude','longitude']); fig,ax=plt.subplots(figsize=(7,8))  # Real collision coordinates.
    for label in reversed(LABELS):  # Rare classes drawn above common classes.
        s=geo[geo.severity_label==label]; ax.scatter(s.longitude,s.latitude,s=2,alpha=.4,label=label,rasterized=True)  # Geographic points.
    ax.set(title='Geographical distribution of reported collisions',xlabel='Longitude',ylabel='Latitude'); ax.set_aspect(1.65); ax.legend(markerscale=4); finish(fig,'08_geography',out,show)  # Geographic plot.
    print('\nMONTHLY TABLE:\n',month.to_string(),'\nROAD TYPE TABLE:\n',road.to_string(),'\nWEATHER PROPORTIONS:\n',weather.round(3).to_string())  # Show underlying values.
    month.to_csv(out/'monthly_counts.csv'); road.to_csv(out/'road_type_counts.csv'); weather.to_csv(out/'weather_proportions.csv')  # Export data.

# %% 2. Leakage-aware preprocessing

def prepare(df):
    dates=np.sort(df.date_parsed.unique())  # Ordered distinct dates.
    if len(dates)<10: raise ValueError('Insufficient date coverage.')  # Guard.
    a,b=dates[int(.70*len(dates))],dates[int(.85*len(dates))]  # 70/15/15 by date.
    splits=[df[df.date_parsed<a],df[(df.date_parsed>=a)&(df.date_parsed<b)],df[df.date_parsed>=b]]  # Non-overlapping sets.
    for name,s in zip(['Train','Validation','Test'],splits):  # Audit split integrity.
        print(name,len(s),s.date_parsed.min(),s.date_parsed.max(),s.target.value_counts().sort_index().to_dict())  # Actual counts.
        if set(s.target)!={0,1,2}: raise ValueError(f'{name} lacks a class.')  # Require all classes.
    cat=Pipeline([('impute',SimpleImputer(strategy='constant',fill_value=-1)),('onehot',OneHotEncoder(handle_unknown='ignore',sparse_output=False,dtype=np.float32))])  # Nominal encoding.
    num=Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())])  # Numeric preprocessing.
    pre=ColumnTransformer([('cat',cat,CAT),('num',num,NUM)])  # Shared transform.
    X=[pre.fit_transform(splits[0][FEATURES]).astype(np.float32)]  # Fit on training only.
    X += [pre.transform(s[FEATURES]).astype(np.float32) for s in splits[1:]]  # Transform validation/test.
    y=[s.target.to_numpy(dtype=np.int64) for s in splits]  # Targets.
    print('Encoded inputs:',X[0].shape[1])  # Feature count.
    return splits,pre,X,y

# %% 3. Deep neural network

class SeverityANN(nn.Module):
    def __init__(self,n_features):
        super().__init__()  # Initialize neural module.
        self.net=nn.Sequential(nn.Linear(n_features,64),nn.ReLU(),nn.Dropout(.15),nn.Linear(64,32),nn.ReLU(),nn.Dropout(.1),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,3))  # Three hidden layers.
    def forward(self,x): return self.net(x)  # Raw logits for cross-entropy.


def ann_probs(model,x):
    model.eval()  # Disable dropout.
    with torch.no_grad(): return torch.softmax(model(torch.from_numpy(x)),dim=1).numpy()  # Probabilities.


def train_ann(X,y,epochs,seed):
    torch.manual_seed(seed); torch.set_num_threads(2)  # CPU reproducibility.
    model=SeverityANN(X[0].shape[1]); counts=np.bincount(y[0],minlength=3)  # Infer input size and class frequencies.
    loss_fn=nn.CrossEntropyLoss(weight=torch.tensor(len(y[0])/(3*counts),dtype=torch.float32))  # Class-weighted loss.
    opt=torch.optim.Adam(model.parameters(),lr=.001)  # Adam optimizer.
    loader=DataLoader(TensorDataset(torch.from_numpy(X[0]),torch.from_numpy(y[0])),batch_size=512,shuffle=True,generator=torch.Generator().manual_seed(seed))  # Mini-batches.
    best=-1.; state=None; patience=0; history=[]  # Early stopping state.
    for epoch in range(epochs):  # Train for configured maximum epochs.
        model.train(); total=0.  # Enable dropout.
        for xb,yb in loader:  # Batch updates.
            opt.zero_grad(); loss=loss_fn(model(xb),yb); loss.backward(); opt.step()  # Backpropagation.
            total+=loss.item()*len(xb)  # Accumulate weighted batch loss.
        model.eval()  # Validation mode.
        with torch.no_grad():  # No validation gradients.
            logits=model(torch.from_numpy(X[1])); vl=loss_fn(logits,torch.from_numpy(y[1])).item(); pred=logits.argmax(1).numpy()  # Validation outputs.
        score=f1_score(y[1],pred,average='macro',zero_division=0)  # Early stopping metric.
        history.append(dict(epoch=epoch+1,train_loss=total/len(y[0]),val_loss=vl,val_macro_f1=score))  # Actual history.
        print(f'ANN epoch {epoch+1}: train loss {total/len(y[0]):.4f}, val loss {vl:.4f}, val macro F1 {score:.4f}')  # Progress.
        if score>best+1e-5:  # Save best validation checkpoint.
            best=score; patience=0; state={k:v.detach().clone() for k,v in model.state_dict().items()}  # Copy weights.
        else:  # Stop after four non-improving epochs.
            patience+=1
            if patience>=4: break
    model.load_state_dict(state)  # Restore best checkpoint.
    return model,pd.DataFrame(history)

# %% 4. Train and evaluate all classifiers

def evaluate_models(X,y,pre,out,epochs=18,show=True):
    weights=compute_sample_weight('balanced',y[0])  # Training-only weights.
    models={'Majority baseline':DummyClassifier(strategy='most_frequent'),'Random Forest':RandomForestClassifier(n_estimators=100,max_depth=13,min_samples_leaf=5,n_jobs=2,random_state=SEED),'XGBoost':XGBClassifier(n_estimators=110,max_depth=5,learning_rate=.12,tree_method='hist',n_jobs=2,random_state=SEED,objective='multi:softprob',num_class=3,eval_metric='mlogloss')}  # Model configurations.
    times={}; vp={}; tp={}  # Store timed results.
    for name,m in models.items():  # Fit classical models.
        start=time.perf_counter(); m.fit(X[0],y[0],**({} if name=='Majority baseline' else {'sample_weight':weights})); times[name]=time.perf_counter()-start  # Measured training duration.
        vp[name]=m.predict_proba(X[1])  # Validation only.
    start=time.perf_counter(); ann,hist=train_ann(X,y,epochs,SEED); times['Deep ANN']=time.perf_counter()-start; models['Deep ANN']=ann; vp['Deep ANN']=ann_probs(ann,X[1])  # Deep learning.
    scores={n:f1_score(y[1],p.argmax(1),average='macro',zero_division=0) for n,p in vp.items()}  # Validation scores.
    selected=max((n for n in models if n!='Majority baseline'),key=scores.get)  # Choose before test evaluation.
    print('\nVALIDATION MACRO F1:',scores,'\nSELECTED:',selected)  # Report selection.
    calibrator=LogisticRegression(max_iter=300).fit(np.log(np.clip(vp[selected],1e-7,1)),y[1])  # Validation-only approximate probability calibration.
    rows=[]  # Collect actual metrics.
    for name,m in models.items():  # Evaluate same held-out dates.
        start=time.perf_counter(); p=ann_probs(m,X[2]) if name=='Deep ANN' else m.predict_proba(X[2]); elapsed=time.perf_counter()-start  # Inference timing.
        tp[name]=p; pred=p.argmax(1); cm=confusion_matrix(y[2],pred,labels=[0,1,2])  # Predictions and matrix.
        print('\n',name,'\n',classification_report(y[2],pred,labels=[0,1,2],target_names=LABELS,zero_division=0),'\nCONFUSION MATRIX:\n',cm)  # Full results.
        pd.DataFrame(classification_report(y[2],pred,labels=[0,1,2],target_names=LABELS,zero_division=0,output_dict=True)).T.to_csv(out/f'report_{name.replace(" ","_")}.csv')  # Export report.
        rows.append(dict(model=name,validation_macro_f1=scores[name],accuracy=accuracy_score(y[2],pred),balanced_accuracy=balanced_accuracy_score(y[2],pred),macro_precision=precision_score(y[2],pred,average='macro',zero_division=0),macro_recall=recall_score(y[2],pred,average='macro',zero_division=0),macro_f1=f1_score(y[2],pred,average='macro',zero_division=0),weighted_f1=f1_score(y[2],pred,average='weighted',zero_division=0),kappa=cohen_kappa_score(y[2],pred),macro_roc_auc=roc_auc_score(y[2],p,multi_class='ovr',average='macro'),log_loss=log_loss(y[2],p,labels=[0,1,2]),train_seconds=times[name],inference_seconds=elapsed))  # Metrics.
        fig,ax=plt.subplots(figsize=(5,4)); ConfusionMatrixDisplay(cm,display_labels=LABELS).plot(ax=ax,colorbar=False); ax.set_title(name); finish(fig,'cm_'+name.replace(' ','_'),out,show)  # Each matrix.
    metrics=pd.DataFrame(rows); metrics.to_csv(out/'model_metrics.csv',index=False); print('\nMODEL COMPARISON:\n',metrics.round(4).to_string(index=False))  # Full table.
    hist.to_csv(out/'ann_history.csv',index=False)  # Training evidence.
    fig,ax=plt.subplots(figsize=(8,4)); hist.plot(x='epoch',y=['train_loss','val_loss'],ax=ax,marker='o'); ax.set(title='ANN training and validation loss',ylabel='Weighted cross-entropy'); finish(fig,'09_ann_loss',out,show)  # Learning curves.
    fig,ax=plt.subplots(figsize=(9,4)); metrics.set_index('model')[['accuracy','macro_f1','kappa','macro_roc_auc']].plot.bar(ax=ax,rot=15); ax.set(title='Held-out classifier performance',ylabel='Metric'); finish(fig,'10_model_comparison',out,show)  # Comparison.
    cal=calibrator.predict_proba(np.log(np.clip(tp[selected],1e-7,1)))  # Test calibration only for audit.
    audit=dict(selected_model=selected,raw_test_log_loss=log_loss(y[2],tp[selected]),calibrated_test_log_loss=log_loss(y[2],cal)); print('CALIBRATION:',audit); (out/'calibration.json').write_text(json.dumps(audit,indent=2))  # Save audit.
    joblib.dump(dict(preprocessor=pre,calibrator=calibrator,selected=selected,classical_models={k:v for k,v in models.items() if k!='Deep ANN'}),out/'ml_pipeline.joblib')  # Trusted local artefact.
    torch.save(dict(state_dict=ann.state_dict(),n_features=X[0].shape[1]),out/'ann.pt')  # Save trained network.
    return models,selected,calibrator,metrics

# %% 5. Geographic network and historical severity proxy

def haversine(a,b):
    la,lo=np.radians(a); lb,lp=np.radians(b)  # Convert coordinates.
    z=np.sin((lb-la)/2)**2+np.cos(la)*np.cos(lb)*np.sin((lp-lo)/2)**2  # Great-circle expression.
    return float(6371000*2*np.arcsin(np.sqrt(np.clip(z,0,1))))  # Metres.


def local_xy(lat,lon,center):
    return np.column_stack(((np.asarray(lon)-center[1])*111320*np.cos(np.radians(center[0])),(np.asarray(lat)-center[0])*111320))  # Local metre approximation.


def select_center(history):
    geo=history.dropna(subset=['latitude','longitude']); cell=np.floor(geo[['latitude','longitude']]*20).astype(int)  # Bin training coordinates.
    key=cell.value_counts().idxmax(); s=geo[(cell.latitude==key[0])&(cell.longitude==key[1])]  # Densest historical cell.
    return float(s.latitude.median()),float(s.longitude.median())  # Data-derived centre.


def build_network(center,mode,radius,out,graphml=None):
    G=nx.DiGraph()  # Directed topology.
    if mode=='osm':  # Real road graph; optional dependency and internet/cache.
        import osmnx as ox  # Only needed in real-road mode.
        cache=Path(graphml) if graphml else out/'osm_source.graphml'  # Reusable file.
        if cache.exists(): raw=ox.load_graphml(cache)  # Load actual graph.
        else:
            if graphml: raise FileNotFoundError(cache)  # No silent substitution.
            raw=ox.graph.graph_from_point(center,dist=radius,network_type='drive')  # Fetch OSM driving roads.
            raw=ox.routing.add_edge_speeds(raw); raw=ox.routing.add_edge_travel_times(raw); ox.save_graphml(raw,cache)  # Free-flow estimate and cache.
        if any('travel_time' not in d for _,_,d in raw.edges(data=True)): raw=ox.routing.add_edge_travel_times(ox.routing.add_edge_speeds(raw))  # External source graph.
        for n,d in raw.nodes(data=True): G.add_node(str(n),lat=float(d['y']),lon=float(d['x']))  # Node positions.
        for u,v,d in raw.edges(data=True):  # Directed road segments.
            u,v=str(u),str(v); length=max(float(d['length']),haversine((G.nodes[u]['lat'],G.nodes[u]['lon']),(G.nodes[v]['lat'],G.nodes[v]['lon'])),.01); seconds=max(float(d['travel_time']),.01)  # Positive weights and lower-bound consistency.
            if not G.has_edge(u,v) or seconds<G[u][v]['seconds']: G.add_edge(u,v,length=length,seconds=seconds)  # Fastest parallel edge.
    elif mode=='demo':  # Explicitly synthetic offline topology, not actual roads.
        side=max(5,min(25,int(2*radius/250)+1)); rng=np.random.default_rng(SEED)  # Configurable grid.
        for i,j in itertools.product(range(side),repeat=2):  # Synthetic junctions.
            north=(i-(side-1)/2)*250; east=(j-(side-1)/2)*250; G.add_node(f'{i}:{j}',lat=center[0]+north/111320,lon=center[1]+east/(111320*np.cos(np.radians(center[0]))))  # Geographic anchors.
        for i,j in itertools.product(range(side),repeat=2):  # Neighbour links.
            for di,dj in [(0,1),(0,-1),(1,0),(-1,0)]:  # Four directions.
                if 0<=i+di<side and 0<=j+dj<side:  # Valid link.
                    u,v=f'{i}:{j}',f'{i+di}:{j+dj}'; length=haversine((G.nodes[u]['lat'],G.nodes[u]['lon']),(G.nodes[v]['lat'],G.nodes[v]['lon'])); speed=rng.choice([20,30,40])*1.609344/3.6; G.add_edge(u,v,length=length,seconds=length/speed)  # Simulated speeds, actual geometric lengths.
    else: raise ValueError('Choose demo or osm.')  # Validate.
    if G.number_of_edges()==0: raise ValueError('Empty network.')  # Guard.
    G=G.subgraph(max(nx.strongly_connected_components(G),key=len)).copy(); G.graph['network_mode']=mode  # Connected case study, provenance.
    print('NETWORK:',mode,'nodes:',len(G),'edges:',G.number_of_edges(),'center:',center)  # Actual counts.
    return G


def add_risk(G,history,pre,models,selected,calibrator,radius=350):
    hist=history.dropna(subset=['latitude','longitude']).copy()  # Historical records only.
    center=(np.mean([d['lat'] for _,d in G.nodes(data=True)]),np.mean([d['lon'] for _,d in G.nodes(data=True)]))  # Local projection.
    Xh=pre.transform(hist[FEATURES]).astype(np.float32); model=models[selected]  # Frozen model inputs.
    p=ann_probs(model,Xh) if selected=='Deep ANN' else model.predict_proba(Xh)  # Predict conditional severity.
    p=calibrator.predict_proba(np.log(np.clip(p,1e-7,1))); proxy=p[:,0]+.5*p[:,1]; prior=float(proxy.mean())  # Illustrative severity consequence proxy, not collision likelihood.
    tree=cKDTree(local_xy(hist.latitude,hist.longitude,center)); edges=list(G.edges())  # Spatial index.
    lat=[(G.nodes[u]['lat']+G.nodes[v]['lat'])/2 for u,v in edges]; lon=[(G.nodes[u]['lon']+G.nodes[v]['lon'])/2 for u,v in edges]  # Edge midpoints.
    near=tree.query_ball_point(local_xy(lat,lon,center),r=radius)  # Nearby historical incidents.
    for (u,v),ids in zip(edges,near):  # Smooth sparse local estimates.
        G[u][v]['risk']=float((proxy[ids].sum()+5*prior)/(len(ids)+5)); G[u][v]['support']=int(len(ids))  # Prior smoothing and support count.
    print('EDGE PROXY SUMMARY:',pd.Series([d['risk'] for _,_,d in G.edges(data=True)]).describe().to_dict())  # Print computed values.
    return G

# %% 6. Search algorithms and evaluation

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
    return path,dict(success=bool(path),distance_km=sum(d['length'] for d in es)/1000 if path else np.nan,estimated_minutes=sec/60 if path else np.nan,severity_proxy=risk/sec if sec else (0. if path else np.nan),risk_weighted_minutes=(sec+risk_weight*risk)/60 if path else np.nan,objective_seconds=best[target] if path else np.nan,expanded_nodes=expanded,runtime_ms=elapsed)  # Measured metrics.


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


def routing_experiments(G,out,pairs=10,show=True):
    rng=np.random.default_rng(SEED); nodes=list(G.nodes); rows=[]; examples={}  # Seeded OD pairs.
    for i in range(pairs):  # Repeat across origins/destinations.
        source,target=rng.choice(nodes,2,replace=False).tolist()  # Distinct nodes.
        for scenario in ['Normal','Congestion','Blockage','Unreachable']:  # Four controlled scenarios.
            H=scenario_graph(G,scenario,source,target,rng); results={}  # Identical conditions for all algorithms.
            for alg in ALGORITHMS:  # Compare matched objectives.
                path,m=search(H,source,target,alg); results[alg]=m; rows.append(dict(pair=i,source=source,target=target,scenario=scenario,algorithm=alg,**m))  # Record trial.
                if i==0: examples[(scenario,alg)]=path  # Demonstration routes.
            for d,a in [('Dijkstra','A*'),('Risk Dijkstra','Risk A*')]:  # Check exact optimality under same weights.
                md,ma=results[d],results[a]; assert md['success']==ma['success']  # Reachability parity.
                if md['success']: assert np.isclose(md['objective_seconds'],ma['objective_seconds'],rtol=1e-7)  # Matched costs.
    trials=pd.DataFrame(rows); trials.to_csv(out/'route_experiments.csv',index=False)  # Save every trial.
    summary=trials.groupby(['scenario','algorithm']).agg(success_rate=('success','mean'),mean_km=('distance_km','mean'),mean_minutes=('estimated_minutes','mean'),mean_proxy=('severity_proxy','mean'),mean_risk_weighted_minutes=('risk_weighted_minutes','mean'),mean_expanded=('expanded_nodes','mean'),mean_runtime_ms=('runtime_ms','mean')).reset_index()  # Aggregate.
    summary.to_csv(out/'route_summary.csv',index=False); print('\nROUTE RESULTS:\n',summary.round(4).to_string(index=False))  # All evaluation results.
    normal=summary[summary.scenario=='Normal'].set_index('algorithm'); fig,axes=plt.subplots(1,2,figsize=(11,4)); normal.mean_runtime_ms.plot.bar(ax=axes[0],rot=20); normal.mean_expanded.plot.bar(ax=axes[1],rot=20); axes[0].set_title('Runtime (ms)'); axes[1].set_title('Expanded nodes'); finish(fig,'11_search_efficiency',out,show)  # Search speed.
    fig,axes=plt.subplots(1,2,figsize=(12,4)); summary.pivot(index='scenario',columns='algorithm',values='mean_minutes').plot.bar(ax=axes[0],rot=15); summary.pivot(index='scenario',columns='algorithm',values='mean_proxy').plot.bar(ax=axes[1],rot=15); axes[0].set_title('Estimated route minutes'); axes[1].set_title('Conditional severity proxy'); finish(fig,'12_route_tradeoffs',out,show)  # Trade-offs.
    fig,ax=plt.subplots(figsize=(9,4)); summary.pivot(index='scenario',columns='algorithm',values='success_rate').plot.bar(ax=ax,rot=15); ax.set(title='Route success rate',ylabel='Proportion'); finish(fig,'13_route_success',out,show)  # Reliability.
    first=trials.iloc[0]; sensitivity=[]  # Reuse same OD pair.
    for w in [0.,.5,1.,2.,4.,8.]:  # Risk weight sensitivity.
        _,m=search(G,first.source,first.target,'Risk A*',w); sensitivity.append(dict(risk_weight=w,**m))  # Actual recomputation.
    sens=pd.DataFrame(sensitivity); sens.to_csv(out/'risk_sensitivity.csv',index=False); print('\nRISK SENSITIVITY:\n',sens.round(4).to_string(index=False))  # Print sensitivity.
    return trials,summary,examples


def route_map(G,examples,out,show=True):
    center=[np.mean([d['lat'] for _,d in G.nodes(data=True)]),np.mean([d['lon'] for _,d in G.nodes(data=True)])]  # Centre map.
    title='SIMULATED GRID — NOT REAL ROADS' if G.graph['network_mode']=='demo' else 'OSM topology — estimated costs'  # Provenance warning.
    m=folium.Map(location=center,zoom_start=13); folium.Marker(center,tooltip=title).add_to(m)  # Interactive map.
    fig,ax=plt.subplots(figsize=(8,7))  # Static route plot.
    for u,v in G.edges(): ax.plot([G.nodes[u]['lon'],G.nodes[v]['lon']],[G.nodes[u]['lat'],G.nodes[v]['lat']],color='0.8',lw=.4,zorder=0)  # Schematic network links.
    for scenario,alg,color in [('Normal','A*','blue'),('Normal','Risk A*','green'),('Blockage','Risk A*','red')]:  # Actual routes.
        path=examples.get((scenario,alg),[])  # No path on failure.
        if path:  # Render only feasible paths.
            coords=[(G.nodes[n]['lat'],G.nodes[n]['lon']) for n in path]; label=f'{scenario}: {alg}'; layer=folium.FeatureGroup(name=label); folium.PolyLine(coords,color=color,weight=5,tooltip=label).add_to(layer); layer.add_to(m)  # Map layer.
            ax.plot([p[1] for p in coords],[p[0] for p in coords],label=label,lw=2,alpha=.8)  # Static line.
    original=examples.get(('Normal','A*'),[])  # Baseline endpoints.
    if original:  # Mark route start and destination.
        for name,n in [('Origin',original[0]),('Destination',original[-1])]:
            d=G.nodes[n]; folium.Marker([d['lat'],d['lon']],tooltip=name).add_to(m); ax.scatter(d['lon'],d['lat'],label=name,s=50,zorder=4)  # Endpoint markers.
    folium.LayerControl().add_to(m); m.save(str(out/'route_map.html')); ax.set(title=title,xlabel='Longitude',ylabel='Latitude'); ax.legend(); finish(fig,'14_route_map',out,show)  # Export.
    if show:  # Display interactive map in Jupyter.
        try:
            from IPython import get_ipython
            from IPython.display import display
            if get_ipython() is not None: display(m)  # Inline map.
        except ImportError: pass  # CLI does not need IPython.
    print('MAP:',out/'route_map.html')  # Output location.
    return m

# %% 7. Full pipeline and command line

def run(data=DATA_NAME,output='results',epochs=18,network='demo',radius=1500,pairs=10,show=True,graphml=None):
    out=Path(output); out.mkdir(parents=True,exist_ok=True)  # Create outputs.
    df=clean_data(data); eda(df,out,show)  # Audit and EDA.
    splits,pre,X,y=prepare(df)  # Train-only preprocessing.
    models,selected,calibrator,metrics=evaluate_models(X,y,pre,out,epochs,show)  # Model comparison.
    center=select_center(splits[0]); G=build_network(center,network,radius,out,graphml); G=add_risk(G,splits[0],pre,models,selected,calibrator)  # Risk-enriched topology.
    nx.write_graphml(G,out/'routing_network.graphml')  # Save dashboard graph.
    trials,summary,examples=routing_experiments(G,out,pairs,show); route_map(G,examples,out,show)  # Search evaluation and map.
    print('\nDONE:',out.resolve(),'\nPrototype only: conditional severity proxy, estimated travel time and simulated disruptions; not emergency navigation.')  # Scope warning.
    return dict(cleaned=df,splits=splits,metrics=metrics,graph=G,route_trials=trials,route_summary=summary)  # Reusable outputs.


def main():
    p=argparse.ArgumentParser(description=__doc__)  # CLI.
    p.add_argument('--data',default=DATA_NAME); p.add_argument('--output',default='results'); p.add_argument('--epochs',type=int,default=18); p.add_argument('--network',choices=['demo','osm'],default='demo'); p.add_argument('--radius',type=int,default=1500); p.add_argument('--pairs',type=int,default=10); p.add_argument('--graphml',default=None); p.add_argument('--no-show',action='store_true')  # Settings.
    a=p.parse_args()  # Read options.
    if a.epochs<1 or a.pairs<1 or a.radius<250: p.error('Positive epochs/pairs and radius >=250 required.')  # Validate.
    run(a.data,a.output,a.epochs,a.network,a.radius,a.pairs,not a.no_show,a.graphml)  # Run pipeline.

if __name__=='__main__': main()  # Safe imports.
