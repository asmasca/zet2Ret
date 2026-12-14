import os
import numpy as np
from matplotlib import pyplot as plt
from matplotlib import ticker as tk
from matplotlib import axes as ax



filepath_save = "plots/"  #Set up the results folder
if not os.path.exists(filepath_save): os.makedirs(filepath_save)

import glob
from routines.plot_tools import style_axis
datafile = sorted(glob.glob("results/model/*/injection_recovery/meas_amp_incl.dat"))[-1]  # most recent run

inclination,gen_amp,meas_amp,meas_amp_p,meas_amp_m = np.loadtxt(datafile,unpack=True)
inclination = inclination*180/np.pi

signi = np.abs(meas_amp/meas_amp_m)
accu = np.abs((meas_amp  - gen_amp)/meas_amp_p)

axd = plt.figure(constrained_layout=True,figsize=(9, 9)).subplot_mosaic(
    """
    A
    B
    C
    """
)
ax = axd["A"]
#ax.set_xlabel(r'Period (d)', fontsize=40, color='black')
ax.set_ylabel(r'K$_{\rm RV}$ (m/s)', fontsize=20, color='black')
#x.set_xscale("log")
#ax.set_yscale("log")
ax.xaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
ax.yaxis.set_major_formatter(tk.FormatStrFormatter("%.1f"))
ax.yaxis.set_tick_params(labelsize=20)
ax.xaxis.set_tick_params(labelsize=20)
ax.set_ylim(0.,2)
ax.set_xlim(0,0.32)
ax.errorbar(inclination,gen_amp,fmt="--",color="grey",linewidth=3,alpha=0.5,label="Expected")
ax.errorbar(inclination,meas_amp,yerr=[-meas_amp_m,meas_amp_p],fmt="o",color="blue",markersize=10,alpha=0.5,label="Measured")
ax.legend(loc="upper left", fontsize=16,ncol=2)

style_axis(ax, labelbottom=False)


ax = axd["B"]
#ax.set_xlabel(r'Inclination ($^\circ$)', fontsize=30, color='black')
ax.set_ylabel(r'Significance ($\sigma$)', fontsize=20, color='black')
#ax.set_yscale("log")
ax.xaxis.set_major_formatter(tk.FormatStrFormatter("%.2f"))
ax.yaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
ax.yaxis.set_tick_params(labelsize=20)
ax.xaxis.set_tick_params(labelsize=20)
ax.set_ylim(0.0,10)
ax.set_xlim(0,0.32)
ax.errorbar(inclination,gen_amp*0+3,fmt="--",color="grey",linewidth=3,alpha=0.5,label=r"3 $\sigma$")
ax.errorbar(inclination,signi,fmt="o",color="blue",markersize=10,alpha=0.5)
ax.legend(loc="upper left", fontsize=16,ncol=2)
style_axis(ax, labelbottom=False)




ax = axd["C"]
ax.set_xlabel(r'Inclination ($^\circ$)', fontsize=30, color='black')
ax.set_ylabel(r'Accuracy ($\sigma$)', fontsize=20, color='black')
#ax.set_yscale("log")
ax.xaxis.set_major_formatter(tk.FormatStrFormatter("%.2f"))
ax.yaxis.set_major_formatter(tk.FormatStrFormatter("%.1f"))
ax.yaxis.set_tick_params(labelsize=20)
ax.xaxis.set_tick_params(labelsize=20)
ax.set_ylim(0.0,2)
ax.set_xlim(0,0.32)
#x.errorbar(inclination,gen_amp*0+3,fmt="--",color="grey",linewidth=3,alpha=0.5)
ax.errorbar(inclination,accu,fmt="o",color="blue",markersize=10,alpha=0.5,label="Measured")

style_axis(ax)
#ax.set_xticks([0.001,0.01])
plt.savefig(filepath_save+'inj_rec_calp.pdf', bbox_inches='tight')
plt.savefig(filepath_save+'inj_rec_calp.png', bbox_inches='tight')
plt.close("all")


