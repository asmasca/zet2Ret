from matplotlib import pyplot as plt
from matplotlib import ticker as tk
from matplotlib import axes as ax

from PyAstronomy.pyTiming import pyPeriod
import numpy as np 
from routines.plot_tools import style_axis

def plot_spec_series(x,y,sy,xlabel,ylabel,filepath,filename):

    baseline = max(x)-min(x)

        
    axd = plt.figure(constrained_layout=True, figsize=(21, 9)).subplot_mosaic("""
        AB
        """)

    ax = axd["A"]
    ax.set_xlabel(xlabel, fontsize=35, color='black')
    ax.set_ylabel(ylabel, fontsize=30, color='black')
    ax.yaxis.set_tick_params(labelsize=25)
    ax.xaxis.set_tick_params(labelsize=25)
    ax.xaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
    ax.yaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
    if np.std(y) < 1:
        ax.yaxis.set_major_formatter(tk.FormatStrFormatter("%.1f"))
    ax.set_xlim(min(x)-0.05*baseline,max(x)+0.05*baseline)
    ax.set_ylim(min(y)-max(sy)*2,max(y)+max(sy)*2)

    ax.errorbar(x,y,yerr=sy, fmt='o', color="darkred",markersize=10, alpha=1.0)

    style_axis(ax)

    sy1 = np.sqrt(sy**2 + np.std(y)**2)
    clp = pyPeriod.Gls((x,y,sy1), Pbeg = 2, Pend=10000, norm="ZK",fast=False,ofac=10)
    fapLevels = np.array([0.1, 0.01, 0.001])
    plevels = clp.powerLevel(fapLevels)
    best_period = np.mean(1. / clp.freq[np.where(clp.power == max(clp.power))[0]])

    ax = axd["B"]
    ax.set_ylabel('PSD', fontsize=30, color='black')
    ax.set_xlabel('Period (d)', fontsize=30, color='black')
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
    ax.yaxis.set_major_formatter(tk.FormatStrFormatter("%.1f"))
    ax.yaxis.set_tick_params(labelsize=25)
    ax.xaxis.set_tick_params(labelsize=25)
    ax.set_xlim(1, 10000)
    ax.set_ylim(0,max(clp.power)*1.2)

    ax.axvline(best_period, color='violet', linestyle=':', linewidth=5, alpha=0.6, label="Period = %4.2f" % best_period)

    ax.plot([1,10000], [plevels[0]] * 2, '--',
            linewidth=2, color='red',label="FAP 10%")
    ax.plot([1,10000], [plevels[1]] * 2, '--',
            linewidth=3, color='green',label="FAP 1%")
    ax.plot([1,10000], [plevels[2]] * 2, '--',
            linewidth=4, color='blue',label="FAP 0.1%")
    ax.plot(1. / clp.freq, clp.power, '-', color='black',linewidth=3,alpha=1.0)
    ax.legend(loc="upper right", fontsize=20)
    style_axis(ax)



    plt.savefig(filepath + filename + ".pdf", bbox_inches='tight',dpi=300)
    plt.savefig(filepath + filename + ".png", bbox_inches='tight',dpi=150)
    plt.close("all")



    return 