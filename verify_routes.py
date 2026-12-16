"""Independent cross-check of custom searches against NetworkX on saved experiment graph."""
import argparse  # Read output location.
from pathlib import Path  # Filesystem paths.
import networkx as nx  # Independent reference implementation.
import numpy as np  # Numeric comparison.
import pandas as pd  # Trial table.
from emergency_rescue import search, scenario_graph, ALGORITHMS, SEED  # Custom search.


def verify(folder):
    root=Path(folder)  # Completed experiment directory.
    graph=nx.read_graphml(root/'routing_network.graphml')  # Load generated network.
    trials=pd.read_csv(root/'route_experiments.csv',dtype={'source':str,'target':str})  # Read actual OD pairs.
    rng=np.random.default_rng(SEED)  # Replay same random draws as original experiment.
    nodes=list(graph.nodes)  # Preserve GraphML insertion order.
    checks=[]  # Collect actual outcomes.
    for pair,group in trials.groupby('pair',sort=True):  # Repeat original sequence.
        source,target=rng.choice(nodes,2,replace=False).tolist()  # Advance RNG as original run.
        assert source==group.iloc[0].source and target==group.iloc[0].target, 'Graph/trial mismatch'  # Verify replay.
        for scenario in ['Normal','Congestion','Blockage','Unreachable']:  # Same scenarios.
            H=scenario_graph(graph,scenario,source,target,rng)  # Reconstruct scenario.
            for algorithm in ALGORITHMS:  # Check every search.
                _,m=search(H,source,target,algorithm)  # Custom outcome.
                def weight(u,v,d): return d['seconds']*(1+2*d['risk'] if 'Risk' in algorithm else 1)  # Matching objective.
                try:  # Independently evaluate optimum.
                    reference=nx.shortest_path_length(H,source,target,weight=weight,method='dijkstra')  # NetworkX reference.
                    passed=m['success'] and np.isclose(m['objective_seconds'],reference,rtol=1e-7)  # Cost agreement.
                except nx.NetworkXNoPath:  # Correctly handle failure case.
                    reference=np.nan; passed=not m['success']  # No false route.
                checks.append(dict(pair=pair,scenario=scenario,algorithm=algorithm,reference_cost=reference,custom_cost=m['objective_seconds'],passed=bool(passed)))  # Evidence.
    result=pd.DataFrame(checks); result.to_csv(root/'independent_search_checks.csv',index=False)  # Save evidence.
    print(result.groupby(['scenario','algorithm']).passed.agg(['sum','count']).to_string())  # Display results.
    assert result.passed.all(), 'At least one independent routing check failed.'  # Fail on discrepancies.
    print(f'Passed {result.passed.sum()} of {len(result)} independent checks.')  # Actual total.

if __name__=='__main__':  # CLI entrypoint.
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--output',default='results'); args=parser.parse_args()  # Output location.
    verify(args.output)  # Verify saved graph and trials.
