"""
Plotting helpers shared by the plot scripts: axis tick style and the GLS
periodogram panel.
"""

from matplotlib import ticker
import numpy as np
from PyAstronomy.pyTiming import pyPeriod


def style_axis(ax, labelleft=True, labelbottom=True):
    """Ticks on all four sides, pointing in, with minor ticks.

    ``labelleft`` / ``labelbottom``: show the tick labels on that side
    (the right and top sides never have labels).
    """
    ax.tick_params(which='major', direction='in', right=True, top=True,bottom=True, length=10, width=2, colors='black', labelright=False,labelleft=labelleft, labelbottom=labelbottom)
    ax.tick_params(which='minor', direction='in', right=True, top=True,bottom=True, length=5, width=1, colors='black')
    ax.minorticks_on()


def plot_gls(ax, x, y, sy, residuals=False):
    """GLS periodogram (1 to 10000 d) of (x, y, sy) in ``ax``, with the 10%,
    1% and 0.1% FAP levels.

    residuals=False: panel for the data, with the best period marked and a
    legend, no x labels (another panel goes below).
    residuals=True: panel for the residuals, bottom of the figure (x label
    and tick labels), y range up to the 0.1% FAP level.
    """
    clp = pyPeriod.Gls((x,y,sy), Pbeg = 1, Pend=10000, norm="ZK",fast=False,ofac=10)
    fapLevels = np.array([0.1, 0.01, 0.001])
    plevels = clp.powerLevel(fapLevels)
    best_period = np.mean(1. / clp.freq[np.where(clp.power == max(clp.power))[0]])

    ax.set_ylabel('PSD', fontsize=30, color='black')
    if residuals:
        ax.set_xlabel('Period (d)', fontsize=30, color='black')
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.0f"))
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f" if residuals else "%.1f"))
    ax.yaxis.set_tick_params(labelsize=25)
    ax.xaxis.set_tick_params(labelsize=25)
    ax.set_xlim(1, 10000)
    if residuals:
        ax.set_ylim(0,plevels[2]*1.2)
    else:
        ax.set_ylim(0,max(clp.power)*1.2)
        ax.axvline(best_period, color='violet', linestyle=':', linewidth=5, alpha=0.6, label="Period = %4.2f" % best_period)

    ax.plot([1,10000], [plevels[0]] * 2, '--',
            linewidth=2, color='red',label="10% FAP")
    ax.plot([1,10000], [plevels[1]] * 2, '--',
            linewidth=3, color='green',label="1% FAP")
    ax.plot([1,10000], [plevels[2]] * 2, '--',
            linewidth=4, color='blue',label="0.1% FAP")
    ax.plot(1. / clp.freq, clp.power, '-', color='black',linewidth=2,alpha=1.0)
    if not residuals:
        ax.legend(loc="upper left", fontsize=14)
    nticks = 6
    maj_loc = ticker.LogLocator(numticks=nticks)
    min_loc = ticker.LogLocator(subs='auto', numticks=nticks)
    ax.xaxis.set_major_locator(maj_loc)
    ax.xaxis.set_minor_locator(min_loc)
    style_axis(ax, labelbottom=residuals)
