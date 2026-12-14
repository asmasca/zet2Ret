import os
import numpy as np
from matplotlib import pyplot as plt
from matplotlib import ticker as tk
from matplotlib import axes as ax

from PyAstronomy.pyasl import binningx0dt

filepath_save = "plots/"  #Set up the results folder
if not os.path.exists(filepath_save): os.makedirs(filepath_save)

import glob
from routines.plot_tools import style_axis
datafile = sorted(glob.glob("results/model/*/detection_limits/periods_local_plsub.dat"))[-1]  # most recent run

periods,amplitude_1,amplitude_99,msini_1,msini_99,mass_u_1,mass_u_99,mass_n_1,mass_n_99 = np.loadtxt(datafile,unpack=True,ndmin=2)
if len(periods) < 20:   # 08 still running: too few windows saved to bin
    raise SystemExit("Only %d period windows in %s, nothing to plot yet" % (len(periods), datafile))

l_periods = np.log10(periods)
nbins = min(100, len(periods)//10)   # 100 bins for the full run; fewer while 08 is still running
binsize = (max(l_periods)-min(l_periods))/nbins

r1, dt1 = binningx0dt(l_periods, amplitude_1, dt = binsize, x0=min(l_periods)-0.5,
                        useBinCenter=True,useMeanX=True,removeEmpty=True,removeNoError=True)
l_periods_b = r1[::,0]
amplitude_1_b = r1[::,1]

r1, dt1 = binningx0dt(l_periods, amplitude_99, dt = binsize, x0=min(l_periods)-0.5,
                        useBinCenter=True,useMeanX=True,removeEmpty=True,removeNoError=True)
amplitude_99_b = r1[::,1]

periods_b = 10**l_periods_b


r1, dt1 = binningx0dt(l_periods, mass_u_1, dt = binsize, x0=min(l_periods)-0.5,
                        useBinCenter=True,useMeanX=True,removeEmpty=True,removeNoError=True)
mass_u_1_b = r1[::,1]

r1, dt1 = binningx0dt(l_periods, mass_u_99, dt = binsize, x0=min(l_periods)-0.5,
                        useBinCenter=True,useMeanX=True,removeEmpty=True,removeNoError=True)
mass_u_99_b = r1[::,1]

r1, dt1 = binningx0dt(l_periods, mass_n_1, dt = binsize, x0=min(l_periods)-0.5,
                        useBinCenter=True,useMeanX=True,removeEmpty=True,removeNoError=True)
mass_n_1_b = r1[::,1]

r1, dt1 = binningx0dt(l_periods, mass_n_99, dt = binsize, x0=min(l_periods)-0.5,
                        useBinCenter=True,useMeanX=True,removeEmpty=True,removeNoError=True)
mass_n_99_b = r1[::,1]

r1, dt1 = binningx0dt(l_periods, msini_1, dt = binsize, x0=min(l_periods)-0.5,
                        useBinCenter=True,useMeanX=True,removeEmpty=True,removeNoError=True)
msini_1_b = r1[::,1]

r1, dt1 = binningx0dt(l_periods, msini_99, dt = binsize, x0=min(l_periods)-0.5,
                        useBinCenter=True,useMeanX=True,removeEmpty=True,removeNoError=True)
msini_99_b = r1[::,1]

axd = plt.figure(constrained_layout=True,figsize=(9, 6)).subplot_mosaic(
    """
    A
    B
    """
)
ax = axd["A"]
#ax.set_xlabel(r'Period (d)', fontsize=40, color='black')
ax.set_ylabel(r'K$_{\rm RV}$ (m/s)', fontsize=25, color='black')
ax.set_xscale("log")
#ax.set_yscale("log")
ax.xaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
ax.yaxis.set_major_formatter(tk.FormatStrFormatter("%.1f"))
ax.yaxis.set_tick_params(labelsize=20)
ax.xaxis.set_tick_params(labelsize=20)
ax.set_xlim(1,4000)
ax.set_ylim(0,2)

# Habitable zone: median inner and outer periods (d) from 02_habitable_zone.py
ax.fill_between([284,874],[0,0],[100,100],color="green",alpha=0.1,label="Habitable zone",zorder=0)

ax.fill_between(periods_b,amplitude_1_b,amplitude_99_b,color="grey",alpha=0.5,zorder=1)
ax.errorbar(periods_b,amplitude_99_b,color="grey",linewidth=2,zorder=4,label="99% limit")


ax.legend(loc="lower right", fontsize=11,ncol=2)

style_axis(ax, labelbottom=False)


ax = axd["B"]
ax.set_xlabel(r'Period (d)', fontsize=30, color='black')
ax.set_ylabel(r'mass (m$_{\oplus}$)', fontsize=25, color='black')
ax.set_xscale("log")
ax.set_yscale("log")
ax.xaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
ax.yaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
ax.yaxis.set_tick_params(labelsize=20)
ax.xaxis.set_tick_params(labelsize=20)
ax.set_xlim(1,4000)
ax.set_ylim(0.3,1000)

ax.fill_between([284,874],[0,0],[1000,1000],color="green",alpha=0.1,zorder=0)

ax.fill_between(periods_b,mass_u_1_b,mass_u_99_b,color="grey",alpha=0.2,zorder=1)
ax.fill_between(periods_b,mass_n_1_b,mass_n_99_b,color="grey",alpha=0.4,zorder=1)
ax.fill_between(periods_b,msini_1_b,msini_99_b,color="grey",alpha=0.6,zorder=1)
ax.errorbar(periods_b,mass_u_99_b,color="orange",linestyle=":",linewidth=1,zorder=3,label="99% limit$_{Mass~0-90^{o}}$")
ax.errorbar(periods_b,mass_n_99_b,color="blue",linestyle="--",linewidth=1,zorder=3,label="99% limit$_{Mass~52^{o}}$")
ax.errorbar(periods_b,msini_99_b,color="grey",linestyle="-",linewidth=2,zorder=3,label="99% limit$_{Msini}$")

ax.errorbar(409,406.5,fmt="^",color="red",markersize=10,label="Calpamos")

style_axis(ax)
ax.legend(loc="lower right", fontsize=11,ncol=4)
plt.savefig(filepath_save+'krv_lim_nopl.pdf', bbox_inches='tight')
plt.savefig(filepath_save+'krv_lim_nopl.png', bbox_inches='tight')
plt.close("all")



p1 = [1,10,100,1000,260,770]   # last two: around the HZ inner (284 d) and outer (874 d) edges
p2 = [10,100,1000,4000,310,980]
for i in range(len(p1)):
    d1 = np.where((periods_b>p1[i])&(periods_b<p2[i]))[0]
    amplitude_99_i = amplitude_99_b[d1]
    msini_99_i = msini_99_b[d1]
    mass_n_99_i = mass_n_99_b[d1]
    mass_u_99_i = mass_u_99_b[d1]

    print("")
    print("Period",p1[i],"-",p2[i],"Ndata",len(d1))
    if len(d1) == 0:   # period range not reached yet (08 still running)
        continue
    print("Amplitude",np.min(amplitude_99_i),np.max(amplitude_99_i))
    print("Msini",np.min(msini_99_i),np.max(msini_99_i))
    print("Mass_n",np.min(mass_n_99_i),np.max(mass_n_99_i))
    print("Mass_u",np.min(mass_u_99_i),np.max(mass_u_99_i))
    print("")


AU = 149597871 
DtS=86400 
GM=132712440033
MjMs= 0.000954588

periods_s= periods_b*DtS   #Planet period in seconds
a_b = (GM * 0.98 *periods_s**2 / (4*(np.pi)**2)) **0.3333 / (AU) 

m_p = 10*MjMs 
a_s = 1.08*m_p/0.98
dist = 12.03925
ang_amp = a_s/dist*1000
gaia_err = 0.030

G = 5.0796

ruwe = 1.202 
err_al_g = 1.8
ang_amp = err_al_g *np.sqrt(ruwe**2-1)