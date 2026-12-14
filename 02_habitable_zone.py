import numpy as np 

nsamp = 10000
SEED = 42   # random seed, for reproducibility
rng = np.random.default_rng(SEED)

ms = rng.normal(0.98,0.04,nsamp)   # stellar mass (Msun), Harada et al. 2024a
rs = rng.normal(0.91,0.06,nsamp)   # stellar radius (Rsun), Harada et al. 2024a
ts = rng.normal(5846,59,nsamp)
ls = rng.normal(1.01,0.06,nsamp)

sin = 1.433
sout = 0.32

p_in = ((ls/sin)**(3/4)) * (1/np.sqrt(ms)) *365.25
p_out = ((ls/sout)**(3/4)) * (1/np.sqrt(ms)) *365.25


GM = 132712440033
MS = 1.988e30  ## KG
RS = 6.957e5  ## KM
AU = 149597871  ## KM
DtS = 86400
alb = 0.3

ps = p_in * DtS
semi_in = (GM * ms * ps ** 2 / (4 * np.pi ** 2)) ** 0.3333 / AU

ps = p_out * DtS
semi_out = (GM * ms * ps ** 2 / (4 * np.pi ** 2)) ** 0.3333 / AU