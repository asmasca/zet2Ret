import os
import numpy as np
from matplotlib import pyplot as plt
from matplotlib import ticker as tk
from matplotlib import axes as ax
from tqdm import trange
import glob 
from routines.plot_tools import style_axis

samples_files = sorted(glob.glob("results/model/*/blind_search/SAMPLES.dat"))   # completed runs
folder = os.path.dirname(samples_files[-1]) + "/"   # most recent


print("Making model plots for model",folder)

filepath_save = folder  #Set up the results folder
if not os.path.exists(filepath_save): os.makedirs(filepath_save)

samples_0_file = filepath_save+"SAMPLES.dat"
samples_0 = np.loadtxt(samples_0_file,unpack=False)




l_jit_dtemp_h03, l_jit_dtemp_h15,\
    l_jit_fwhm_h03, l_jit_fwhm_h15,\
    l_jit_rv_h03, l_jit_rv_h15, l_jit_rv_pf0,l_jit_rv_pf1,l_jit_rv_uc,l_jit_rv_cl,l_jit_rv_cv,\
    v0_dtemp_h03,v0_dtemp_h15,\
    v0_fwhm_h03,v0_fwhm_h15,\
    v0_rv_h03,v0_rv_h15,v0_rv_pf0,v0_rv_pf1,v0_rv_uc,v0_rv_cl,v0_rv_cv,\
    lin_dtemp,quad_dtemp,lin_fwhm,quad_fwhm,lin_rv,quad_rv,\
    l_p_cyc,ph1_cyc,ph2_cyc,\
    a1_cyc_dtemp,a2_cyc_dtemp,\
    a1_cyc_fwhm,a2_cyc_fwhm,\
    a1_cyc_rv,a2_cyc_rv,\
    prot_gp,l_ts_gp,l_scale_gp,\
    a_gp_dtemp,\
    a_gp_fwhm,b_gp_fwhm,\
    a_gp_rv,b_gp_rv,\
    l_k1,ang_freq1,ph1,\
    l_k2,ang_freq2,ph2 = samples_0.T


k1 = np.exp(l_k1)
k2 = np.exp(l_k2)

p1 = 2*np.pi/ang_freq1
p2 = 2*np.pi/ang_freq2  

p1_med = np.percentile(p1,50)
p1_ep  = np.percentile(p1,84) - p1_med 
p1_em  = np.percentile(p1,16) - p1_med

k1_med  = np.percentile(k1,50)
k1_ep   = np.percentile(k1,84) - k1_med
k1_em   = np.percentile(k1,16) - k1_med


p2_med = np.percentile(p2,50)
p2_ep  = np.percentile(p2,84) - p2_med 
p2_em  = np.percentile(p2,16) - p2_med 

k2_med  = np.percentile(k2,50)
k2_ep   = np.percentile(k2,84) - k2_med
k2_em   = np.percentile(k2,16) - k2_med


print("")
print("----------------------------")
print("Parameters All")
print("")
print("Period 1",p1_med,"[",p1_ep,p1_em,"]")
print("K1",k1_med,"[",k1_ep,k1_em,"]")
print("")
print("Period 2",p2_med,"[",p2_ep,p2_em,"]")
print("K2",k2_med,"[",k2_ep,k2_em,"]")
print("")
print("----------------------------")
print("")


baseline = 10000
oversampling = 10
omega = 2*np.pi/baseline
ang_freq_base = np.arange(2*np.pi/10000,2*np.pi/2,omega/oversampling)
frac_samples = ang_freq_base*0

ang_freq_1 = ang_freq1
ang_freq_2 = ang_freq2


factors = ang_freq_1*0+1/(len(ang_freq_1)+1)

ang_freq = np.array((ang_freq_1,ang_freq_2))

for i in trange(len(ang_freq_base)):    
        data_1 = np.where((ang_freq_1 > ang_freq_base[i] - omega / 2) & (ang_freq_1 < ang_freq_base[i] + omega / 2))[0]
        data_2 = np.where((ang_freq_2 > ang_freq_base[i] - omega / 2) & (ang_freq_2 < ang_freq_base[i] + omega / 2))[0]

        data = np.concatenate((data_1,data_2))
        data = list(set(data))
        if len(data) > 0:
            frac_samples[i] = frac_samples[i] + sum(factors[data])


period_base = 2*np.pi/ang_freq_base

fip =(1-frac_samples)#*100


axd = plt.figure(constrained_layout=True,figsize=(16, 6)).subplot_mosaic(
    """
    A
    """
)
ax = axd["A"]

ax.set_xlabel(r'Period (d)', fontsize=40, color='black')
ax.set_ylabel(r'FIP', fontsize=30, color='black')
ax.set_xscale("log")
ax.set_yscale("log")
ax.xaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
#ax.yaxis.set_major_formatter(tk.FormatStrFormatter("%.3f"))
ax.yaxis.set_tick_params(labelsize=25)
ax.xaxis.set_tick_params(labelsize=25)

ax.set_ylim(1,min([min(fip)*0.5,0.001]))
ax.set_xlim(1,10000)
#ax.plot(period_base,tip,color="orange",linewidth=2,label="TIP")
#ax.axvline(8.71,linewidth=20,color="green",alpha=0.2)
#ax.axvline(534,linewidth=20,color="green",alpha=0.2)
#ax.axvline(32.7,linewidth=20,color="green",alpha=0.2,label="Detected signals")

ax.plot(period_base,fip,color="black",linewidth=3)
#ax.plot(planet_periods,planet_peaks,'o',markersize=15,color='red')
ax.axhline(0.01,linestyle="-",linewidth=3,color="darkblue",label=r"1% FIP threshold")
ax.axhline(0.1,linestyle="--",linewidth=2,color="orange",label=r"10% FIP threshold")
ax.axhline(0.5,linestyle=":",linewidth=2,color="red",label=r"50% FIP threshold")

ax.legend(loc="upper right", fontsize=20)

style_axis(ax)

ax.text(1.5,0.4,"Hint",fontsize=18)
ax.text(1.5,0.08,"Candidate",fontsize=18)
ax.text(1.5,0.008,"Significant",fontsize=18)

plt.savefig(filepath_save+'fip_2p.pdf', bbox_inches='tight')
plt.savefig(filepath_save+'fip_2p.png', bbox_inches='tight')
plt.close("all")
