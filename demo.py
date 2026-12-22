import numpy as np
import pandas as pd
from voting import CounterfactualSimulator, DWTS_Bayesian_Sampler
names = ["A","B","C"]
judges = pd.DataFrame([[44,32,24]],columns=names,index=[1])
votes = np.array([[[.06],[.53],[.41]],[[.10],[.50],[.40]]])
sim = CounterfactualSimulator(judges,votes,names)
assert sim.simulate_season("rank").loc[1,"C"] == 1
assert sim.simulate_season("percentage").loc[1,"A"] == 1
print("PASS | synthetic rule comparison | rank: C | percentage: A")

np.random.seed(42)
sampler = DWTS_Bayesian_Sampler(judges, {1:["C"]}, method="rank")
draws = sampler.run(n_iterations=80, burn_in=20)
assert draws.shape == (60,3,1)
assert np.allclose(draws.sum(axis=1), 1)
assert all(sampler._is_valid_elimination(1, pd.Series(v[:,0],index=names)) for v in draws)
print("PASS | sampling |", len(draws), "feasible draws")
