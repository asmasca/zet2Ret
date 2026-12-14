import os 

os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['RDMAV_FORK_SAFE'] = '1'


from math import exp as m_exp
from   matplotlib import pyplot as plt
from matplotlib import ticker as tk
from matplotlib import axes as ax
import numpy as np
from spleaf import cov,term
import glob 
from routines.plot_tools import style_axis, plot_gls
from routines.planet_tools import mass_to_k

maxx = 9472
midx = 9392.645
PI = np.pi
TWO_PI = 2*np.pi


samples_files = sorted(glob.glob("results/model/*/activity_model/SAMPLES.dat"))   # completed runs
folder = os.path.dirname(samples_files[-1]) + "/"   # most recent


print("Making model plots for model",folder)

filepath_save = folder  #Set up the results folder
if not os.path.exists(filepath_save): os.makedirs(filepath_save)

file_activity = "data/activity.dat"
x_act,fwhm,sfwhm,dtemp,sdtemp,inst = np.loadtxt(file_activity,unpack=True)

AC03 = np.where(inst == 0)[0]
AC15 = np.where(inst == 1)[0]

dtemp = dtemp*100
sdtemp = sdtemp*100


file_rv = "data/rvdata.dat"
x_rv,vrad,svrad,inst = np.loadtxt(file_rv,unpack=True)

RV03 = np.where(inst == 0)[0]
RV15 = np.where(inst == 1)[0]
RVPF0 = np.where(inst == 2)[0]
RVPF1 = np.where(inst == 3)[0]
RVUC = np.where(inst == 4)[0]
RVCL = np.where(inst == 5)[0]
RVCV = np.where(inst == 6)[0]


x_plot_rv = np.linspace(min(x_rv)-1000,max(x_rv)+1000,20000)
x_plot_act =np.linspace(min(x_rv)-1000,max(x_rv)+1000,20000)


T    = [x_act,x_act,x_rv]
Y    = [dtemp,fwhm,vrad]
Yerr = [sdtemp,sfwhm,svrad]
t_full, y_full, yerr_full, series_index = cov.merge_series(T, Y, Yerr)

# SHO kernels at P_rot and P_rot/2 summed in one MultiSeriesKernel: they share
# the alpha (G) and beta (G') coefficients of each series. The initial values
# are placeholders, overwritten at every call
GP = term.MultiSeriesKernel(term.SimpleSumKernel(a=term.SHOKernel(1, 43, 1),
                                                 b=term.SHOKernel(1, 21.5, 2)),
                            series_index, \
                            [1, 1, 1], \
                            [0 ,1, 1])


CS = cov.Cov(t_full,
                err             = term.Error(yerr_full),
                dtemp_jit_h03  = term.InstrumentJitter(series_index[0][AC03], 1.0),
                dtemp_jit_h15  = term.InstrumentJitter(series_index[0][AC15], 1.0),
                fwhm_jit_h03 = term.InstrumentJitter(series_index[1][AC03], 1.0),
                fwhm_jit_h15 = term.InstrumentJitter(series_index[1][AC15], 1.0),
                rv_jit_h03   = term.InstrumentJitter(series_index[2][RV03], 1.0),
                rv_jit_h15   = term.InstrumentJitter(series_index[2][RV15], 1.0),
                rv_jit_pf0   = term.InstrumentJitter(series_index[2][RVPF0], 1.0),
                rv_jit_pf1   = term.InstrumentJitter(series_index[2][RVPF1], 1.0),
                rv_jit_uc   = term.InstrumentJitter(series_index[2][RVUC], 1.0),
                rv_jit_cl   = term.InstrumentJitter(series_index[2][RVCL], 1.0),
                rv_jit_cv   = term.InstrumentJitter(series_index[2][RVCV], 1.0),
                gp = GP)
params_gp_spec_names = CS.param



samples_file = filepath_save+"SAMPLES.dat"
samples = np.loadtxt(samples_file)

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
    a_gp_rv,b_gp_rv = np.median(samples,axis=0)

jit_dtemp_h03 = m_exp(l_jit_dtemp_h03)
jit_dtemp_h15 = m_exp(l_jit_dtemp_h15)
jit_fwhm_h03 = m_exp(l_jit_fwhm_h03)
jit_fwhm_h15 = m_exp(l_jit_fwhm_h15)
jit_rv_h03 = m_exp(l_jit_rv_h03)
jit_rv_h15 = m_exp(l_jit_rv_h15)
jit_rv_pf0 = m_exp(l_jit_rv_pf0)
jit_rv_pf1 = m_exp(l_jit_rv_pf1)
jit_rv_uc = m_exp(l_jit_rv_uc)
jit_rv_cl = m_exp(l_jit_rv_cl)
jit_rv_cv = m_exp(l_jit_rv_cv)

ts_gp = m_exp(l_ts_gp)
q_gp = PI*ts_gp/prot_gp
scale_gp = m_exp(l_scale_gp)

p_cyc = m_exp(l_p_cyc)
ang_freq_cyc = TWO_PI/p_cyc
tcyc1        = maxx + p_cyc*(ph1_cyc-1)
tcyc2        = maxx + 0.5*p_cyc*(ph2_cyc-1)

v0_dtemp = dtemp*0
v0_dtemp[AC03] = v0_dtemp_h03 
v0_dtemp[AC15] = v0_dtemp_h15 
poly = lin_dtemp*(x_act - midx) + quad_dtemp*(x_act - midx)**2
cycle = -a1_cyc_dtemp*np.sin(ang_freq_cyc*(x_act - tcyc1)) -a2_cyc_dtemp*np.sin(2*ang_freq_cyc*(x_act - tcyc2))
dtemp -= v0_dtemp  + poly
r_dtemp = dtemp - cycle

sdtemp1 = sdtemp*1 
sdtemp1[AC03] = np.sqrt(sdtemp[AC03]**2 + jit_dtemp_h03**2)
sdtemp1[AC15] = np.sqrt(sdtemp[AC15]**2 + jit_dtemp_h15**2)

v0_fwhm = fwhm*0
v0_fwhm[AC03] = v0_fwhm_h03 
v0_fwhm[AC15] = v0_fwhm_h15 
poly = lin_fwhm*(x_act - midx) + quad_fwhm*(x_act - midx)**2  
cycle = -a1_cyc_fwhm*np.sin(ang_freq_cyc*(x_act - tcyc1)) - a2_cyc_fwhm*np.sin(2*ang_freq_cyc*(x_act - tcyc2))
fwhm -= v0_fwhm  + poly
r_fwhm = fwhm  -  cycle

sfwhm1 = sfwhm*1 
sfwhm1[AC03] = np.sqrt(sfwhm[AC03]**2 + jit_fwhm_h03**2)
sfwhm1[AC15] = np.sqrt(sfwhm[AC15]**2 + jit_fwhm_h15**2)

v0_rv = vrad*0
v0_rv[RV03] = v0_rv_h03 
v0_rv[RV15] = v0_rv_h15 
v0_rv[RVPF0] = v0_rv_pf0
v0_rv[RVPF1] = v0_rv_pf1
v0_rv[RVUC] = v0_rv_uc
v0_rv[RVCL] = v0_rv_cl
v0_rv[RVCV] = v0_rv_cv
poly = lin_rv*(x_rv - midx) + quad_rv*(x_rv - midx)**2
cycle = -a1_cyc_rv*np.sin(ang_freq_cyc*(x_rv - tcyc1)) - a2_cyc_rv*np.sin(2*ang_freq_cyc*(x_rv - tcyc2))
vrad -= v0_rv + poly
r_vrad = vrad - cycle

svrad1 = svrad*1 
svrad1[RV03] = np.sqrt(svrad[RV03]**2 + jit_rv_h03**2)
svrad1[RV15] = np.sqrt(svrad[RV15]**2 + jit_rv_h15**2)
svrad1[RVPF0] = np.sqrt(svrad[RVPF0]**2 + jit_rv_pf0**2)
svrad1[RVPF1] = np.sqrt(svrad[RVPF1]**2 + jit_rv_pf1**2)
svrad1[RVUC] = np.sqrt(svrad[RVUC]**2 + jit_rv_uc**2)
svrad1[RVCL] = np.sqrt(svrad[RVCL]**2 + jit_rv_cl**2)
svrad1[RVCV] = np.sqrt(svrad[RVCV]**2 + jit_rv_cv**2)

T    = [x_act,x_act,x_rv]
Y    = [r_dtemp,r_fwhm,r_vrad]
Yerr = [sdtemp,sfwhm,svrad]
t_full, y_full, yerr_full, series_index = cov.merge_series(T, Y, Yerr)

# In the order of CS.param: 11 jitters, gp.a (sig, P0, Q) at P_rot,
# gp.b (sig, P0, Q) at P_rot/2, gp.alpha_0..2, gp.beta_0..2
params_gp_spec = [jit_dtemp_h03,jit_dtemp_h15,
                      jit_fwhm_h03,jit_fwhm_h15,
                      jit_rv_h03,jit_rv_h15,jit_rv_pf0,jit_rv_pf1,jit_rv_uc,jit_rv_cl,jit_rv_cv,
                      1, prot_gp, q_gp, 
                      scale_gp, 0.5*prot_gp, 2*q_gp, 
                      a_gp_dtemp, a_gp_fwhm, a_gp_rv, 
                      0         ,b_gp_fwhm, b_gp_rv]

CS.set_param(params_gp_spec, params_gp_spec_names)

CS.kernel["gp"].set_conditionnal_coef(series_id=0)
rot_dtemp_plot = CS.conditional(y_full, x_plot_act, calc_cov=None)
rot_dtemp = CS.conditional(y_full, x_act, calc_cov=None)

CS.kernel["gp"].set_conditionnal_coef(series_id=1)
rot_fwhm_plot = CS.conditional(y_full, x_plot_act, calc_cov=None)
rot_fwhm = CS.conditional(y_full, x_act, calc_cov=None)

CS.kernel["gp"].set_conditionnal_coef(series_id=2)
rot_vrad_plot = CS.conditional(y_full, x_plot_rv, calc_cov=None)
rot_vrad = CS.conditional(y_full, x_rv, calc_cov=None)

cycle_plot_dtemp = - a1_cyc_dtemp*np.sin(ang_freq_cyc*(x_plot_act - tcyc1)) - a2_cyc_dtemp*np.sin(2*ang_freq_cyc*(x_plot_act - tcyc2))
cycle_plot_fwhm = - a1_cyc_fwhm*np.sin(ang_freq_cyc*(x_plot_act - tcyc1)) - a2_cyc_fwhm*np.sin(2*ang_freq_cyc*(x_plot_act - tcyc2))
cycle_plot_rv = - a1_cyc_rv*np.sin(ang_freq_cyc*(x_plot_rv - tcyc1)) - a2_cyc_rv*np.sin(2*ang_freq_cyc*(x_plot_rv - tcyc2))


model_plot_dtemp = cycle_plot_dtemp + rot_dtemp_plot
model_plot_fwhm = cycle_plot_fwhm + rot_fwhm_plot
model_plot_rv = cycle_plot_rv + rot_vrad_plot

res_dtemp = r_dtemp - rot_dtemp
res_fwhm = r_fwhm - rot_fwhm
res_rv = r_vrad - rot_vrad



axd = plt.figure(constrained_layout=True, figsize=(16, 18)).subplot_mosaic("""
    A
    B
    C
    """)


ax = axd["A"]
ax.set_ylabel(r'$\Delta$ RV (m/s)', fontsize=30, color='black')
ax.yaxis.set_tick_params(labelsize=25)
ax.xaxis.set_tick_params(labelsize=25)
ax.xaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
ax.yaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
ax.set_xlim(min(x_rv)-1100,max(x_rv)+1000)
ax.set_ylim(-20,20)

ax.errorbar(x_rv[RVCL], vrad[RVCL], yerr=svrad[RVCL], fmt='s', color="grey",mfc = "none",markersize=10, elinewidth=2,mew=2,alpha=0.2,label="CLES-LC")
ax.errorbar(x_rv[RVCV], vrad[RVCV], yerr=svrad[RVCV], fmt='s', color="grey",markersize=10, elinewidth=2,mew=2,alpha=0.3,label="CLES-VLC")
ax.errorbar(x_rv[RVUC], vrad[RVUC], yerr=svrad[RVUC], fmt='o', color="blue",markersize=10, elinewidth=2,mew=2,alpha=0.4,label="UCLES")
ax.errorbar(x_rv[RVPF0], vrad[RVPF0], yerr=svrad[RVPF0], fmt='o', color="purple",mfc = "none",markersize=10, elinewidth=2,mew=2,alpha=0.5,label="PFS-0")
ax.errorbar(x_rv[RVPF1], vrad[RVPF1], yerr=svrad[RVPF1], fmt='o', color="purple",markersize=10, elinewidth=2,mew=2,alpha=0.5,label="PFS-1")
ax.errorbar(x_rv[RV03], vrad[RV03], yerr=svrad[RV03], fmt='D', color="orange",mfc = "none",markersize=10,elinewidth=2,mew=2, alpha=1.0,label="HARPS-03")
ax.errorbar(x_rv[RV15], vrad[RV15], yerr=svrad[RV15], fmt='D', color="orange",markersize=10, elinewidth=2,mew=2,alpha=1.0,label="HARPS-15")





style_axis(ax, labelbottom=False)
ax.legend(loc="lower left", fontsize=20,ncol=4)

ax.axvline(-2107.5,ymin=0.85,ymax=1 ,linewidth=5,color="teal",alpha=0.3)
ax.text(-2107.5+100,16,"1990",fontsize=25)

ax.axvline(1544.5,ymin=0.85,ymax=1 ,linewidth=5,color="teal",alpha=0.3)
ax.text(1544.5+100,16,"2000",fontsize=25)

ax.axvline(5197.5,ymin=0.85,ymax=1 ,linewidth=5,color="teal",alpha=0.3)
ax.text(5197.5+100,16,"2010",fontsize=25)

ax.axvline(8849.5,ymin=0.85,ymax=1 ,linewidth=5,color="teal",alpha=0.3)
ax.text(8849.5+100,16,"2020",fontsize=25)


ax = axd["B"]
ax.set_ylabel(r'$\Delta$ FWHM (m/s)', fontsize=30, color='black')
ax.yaxis.set_tick_params(labelsize=25)
ax.xaxis.set_tick_params(labelsize=25)
ax.xaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
ax.yaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
ax.set_xlim(min(x_rv)-1100,max(x_rv)+1000)
ax.set_ylim(-12,12)

ax.errorbar(x_act[AC03], fwhm[AC03], yerr=sfwhm[AC03], fmt='D', color="orange",mfc = "none",markersize=10,elinewidth=2,mew=2, alpha=1.0,label="HARPS 03")
ax.errorbar(x_act[AC15], fwhm[AC15], yerr=sfwhm[AC15], fmt='D', color="orange",markersize=10, elinewidth=2,mew=2,alpha=1.0,label="HARPS 15")

style_axis(ax, labelbottom=False)


ax = axd["C"]
ax.set_xlabel(r'BJD - 2450000 (d)', fontsize=40, color='black')
ax.set_ylabel(r'$\Delta$ dTEMP x100 (K)', fontsize=30, color='black')
ax.yaxis.set_tick_params(labelsize=25)
ax.xaxis.set_tick_params(labelsize=30)
ax.xaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
ax.yaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
ax.set_xlim(min(x_rv)-1100,max(x_rv)+1000)
ax.set_ylim(-55,55)

ax.errorbar(x_act[AC03], dtemp[AC03], yerr=sdtemp[AC03], fmt='D', color="orange",mfc = "none",markersize=10,elinewidth=2,mew=2, alpha=1.0,label="HARPS 03")
ax.errorbar(x_act[AC15], dtemp[AC15], yerr=sdtemp[AC15], fmt='D', color="orange",markersize=10, elinewidth=2,mew=2,alpha=1.0,label="HARPS 15")

style_axis(ax)

plt.savefig(filepath_save + 'data.pdf', bbox_inches='tight',dpi=300)
plt.savefig(filepath_save + 'data.png', bbox_inches='tight',dpi=150)
plt.close("all")





axd = plt.figure(constrained_layout=True, figsize=(16, 9)).subplot_mosaic("""
    AAB
    CCD
    """)


ax = axd["A"]
ax.set_ylabel(r'$\Delta$ Dtemp x100 (K)', fontsize=30, color='black')
ax.yaxis.set_tick_params(labelsize=25)
ax.xaxis.set_tick_params(labelsize=25)
ax.xaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
ax.yaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
ax.set_xlim(min(x_act)-500,max(x_act)+500)
ax.set_ylim(-55,55)

ax.errorbar(x_act[AC03], dtemp[AC03], yerr=sdtemp[AC03], fmt='D', color="orange",mfc = "none",markersize=10,elinewidth=2,mew=2, alpha=1.0,label="HARPS 03")
ax.errorbar(x_act[AC15], dtemp[AC15], yerr=sdtemp[AC15], fmt='D', color="orange",markersize=10, elinewidth=2,mew=2,alpha=1.0,label="HARPS 15")
ax.errorbar(x_plot_act,model_plot_dtemp,fmt="-",color="green",linewidth=3,alpha=0.6,label="Model",rasterized=True)

style_axis(ax, labelbottom=False)
ax.legend(loc="lower left", fontsize=14,ncol=3)



plot_gls(axd["B"], x_act, dtemp, sdtemp1)




ax = axd["C"]
ax.set_xlabel(r'BJD - 2450000 (d)', fontsize=35, color='black')
ax.set_ylabel(r'O - C (K)', fontsize=30, color='black')
ax.yaxis.set_tick_params(labelsize=25)
ax.xaxis.set_tick_params(labelsize=25)
ax.xaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
ax.yaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
ax.set_xlim(min(x_act)-500,max(x_act)+500)
ax.set_ylim(-20,20)

ax.errorbar(x_act[AC03], res_dtemp[AC03], yerr=sdtemp[AC03], fmt='D', color="orange",mfc = "none",markersize=10,elinewidth=2,mew=2, alpha=1.0,label="HARPS 03")
ax.errorbar(x_act[AC15], res_dtemp[AC15], yerr=sdtemp[AC15], fmt='D', color="orange",markersize=10, elinewidth=2,mew=2,alpha=1.0,label="HARPS 15")
ax.errorbar(x_plot_act,model_plot_dtemp*0,fmt=":",color="green",linewidth=3,alpha=0.6,label="Model",rasterized=True)

style_axis(ax)



plot_gls(axd["D"], x_act, res_dtemp, sdtemp1, residuals=True)


plt.savefig(filepath_save + 'model_dtemp.pdf', bbox_inches='tight',dpi=300)
plt.savefig(filepath_save + 'model_dtemp.png', bbox_inches='tight',dpi=150)
plt.close("all")






axd = plt.figure(constrained_layout=True, figsize=(16, 9)).subplot_mosaic("""
    AAB
    CCD
    """)


ax = axd["A"]
ax.set_ylabel(r'$\Delta$ FWHM (m/s)', fontsize=30, color='black')
ax.yaxis.set_tick_params(labelsize=25)
ax.xaxis.set_tick_params(labelsize=25)
ax.xaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
ax.yaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
ax.set_xlim(min(x_act)-500,max(x_act)+500)
ax.set_ylim(-12,12)

ax.errorbar(x_act[AC03], fwhm[AC03], yerr=sfwhm[AC03], fmt='D', color="orange",mfc = "none",markersize=10,elinewidth=2,mew=2, alpha=1.0,label="HARPS 03")
ax.errorbar(x_act[AC15], fwhm[AC15], yerr=sfwhm[AC15], fmt='D', color="orange",markersize=10, elinewidth=2,mew=2,alpha=1.0,label="HARPS 15")
ax.errorbar(x_plot_act,model_plot_fwhm,fmt="-",color="green",linewidth=3,alpha=0.6,label="Model",rasterized=True)

style_axis(ax, labelbottom=False)
ax.legend(loc="lower left", fontsize=14,ncol=3)



plot_gls(axd["B"], x_act, fwhm, sfwhm1)




ax = axd["C"]
ax.set_xlabel(r'BJD - 2450000 (d)', fontsize=35, color='black')
ax.set_ylabel(r'O - C (m/s)', fontsize=30, color='black')
ax.yaxis.set_tick_params(labelsize=25)
ax.xaxis.set_tick_params(labelsize=25)
ax.xaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
ax.yaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
ax.set_xlim(min(x_act)-500,max(x_act)+500)
ax.set_ylim(-5,5)

ax.errorbar(x_act[AC03], res_fwhm[AC03], yerr=sfwhm[AC03], fmt='D', color="orange",mfc = "none",markersize=10,elinewidth=2,mew=2, alpha=1.0,label="HARPS 03")
ax.errorbar(x_act[AC15], res_fwhm[AC15], yerr=sfwhm[AC15], fmt='D', color="orange",markersize=10, elinewidth=2,mew=2,alpha=1.0,label="HARPS 15")
ax.errorbar(x_plot_act,model_plot_fwhm*0,fmt=":",color="green",linewidth=3,alpha=0.6,label="Model",rasterized=True)

style_axis(ax)




plot_gls(axd["D"], x_act, res_fwhm, sfwhm1, residuals=True)


plt.savefig(filepath_save + 'model_fwhm.pdf', bbox_inches='tight',dpi=300)
plt.savefig(filepath_save + 'model_fwhm.png', bbox_inches='tight',dpi=150)
plt.close("all")



axd = plt.figure(constrained_layout=True, figsize=(16, 9)).subplot_mosaic("""
    A
    B
    """)


ax = axd["A"]
ax.set_ylabel(r'$\Delta$ FWHM (m/s)', fontsize=30, color='black')
ax.yaxis.set_tick_params(labelsize=25)
ax.xaxis.set_tick_params(labelsize=25)
ax.xaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
ax.yaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
ax.set_xlim(min(x_rv)-1100,max(x_rv)+1000)
ax.set_ylim(-12,12)

ax.errorbar(x_act[AC03], fwhm[AC03], yerr=sfwhm[AC03], fmt='D', color="orange",mfc = "none",markersize=10,elinewidth=2,mew=2, alpha=1.0,label="HARPS-03")
ax.errorbar(x_act[AC15], fwhm[AC15], yerr=sfwhm[AC15], fmt='D', color="orange",markersize=10, elinewidth=2,mew=2,alpha=1.0,label="HARPS-15")
ax.errorbar(x_plot_act,model_plot_fwhm,fmt="-",color="green",linewidth=3,alpha=0.7,label="GP model",rasterized=True)
ax.errorbar(x_plot_act,cycle_plot_fwhm,fmt="-",color="red",linewidth=3,alpha=1.0,label="Cycle model",rasterized=True)


style_axis(ax, labelbottom=False)
ax.legend(loc="lower left", fontsize=14,ncol=3)

ax = axd["B"]
ax.set_xlabel(r'BJD - 2450000 (d)', fontsize=35, color='black')
ax.set_ylabel(r'$\Delta$ Dtemp x100 (K)', fontsize=30, color='black')
ax.yaxis.set_tick_params(labelsize=25)
ax.xaxis.set_tick_params(labelsize=25)
ax.xaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
ax.yaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
ax.set_xlim(min(x_rv)-1100,max(x_rv)+1000)
ax.set_ylim(-55,55)

ax.errorbar(x_act[AC03], dtemp[AC03], yerr=sdtemp[AC03], fmt='D', color="orange",mfc = "none",markersize=10,elinewidth=2,mew=2, alpha=1.0,label="HARPS 03")
ax.errorbar(x_act[AC15], dtemp[AC15], yerr=sdtemp[AC15], fmt='D', color="orange",markersize=10, elinewidth=2,mew=2,alpha=1.0,label="HARPS 15")
ax.errorbar(x_plot_act,model_plot_dtemp,fmt="-",color="green",linewidth=3,alpha=0.7,label="GP model",rasterized=True)
ax.errorbar(x_plot_act,cycle_plot_dtemp,fmt="-",color="red",linewidth=3,alpha=1.0,label="Cycle model",rasterized=True)
style_axis(ax)



plt.savefig(filepath_save + 'model_act.pdf', bbox_inches='tight',dpi=300)
plt.savefig(filepath_save + 'model_act.png', bbox_inches='tight',dpi=150)
plt.close("all")

cycle_plot_fwhm_n = cycle_plot_fwhm/np.std(cycle_plot_fwhm)
cycle_plot_dtemp_n = cycle_plot_dtemp/np.std(cycle_plot_dtemp)
cycle_plot_rv_n = cycle_plot_rv/np.std(cycle_plot_rv)

axd = plt.figure(constrained_layout=True, figsize=(16, 6)).subplot_mosaic("""
    A
    """)


ax = axd["A"]
ax.set_xlabel(r'BJD - 2450000 (d)', fontsize=35, color='black')
ax.set_ylabel(r'$\Delta$ RMS', fontsize=30, color='black')
ax.yaxis.set_tick_params(labelsize=25)
ax.xaxis.set_tick_params(labelsize=25)
ax.xaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
ax.yaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
ax.set_xlim(min(x_rv)-1100,max(x_rv)+1000)
ax.set_ylim(-2.5,2.5)

ax.errorbar(x_plot_act,cycle_plot_dtemp_n,fmt=":",color="blue",linewidth=3,alpha=1.0,label="dTEMP",rasterized=True)
ax.errorbar(x_plot_act,cycle_plot_fwhm_n,fmt="--",color="green",linewidth=3,alpha=1.0,label="FWHM",rasterized=True)
ax.errorbar(x_plot_rv,cycle_plot_rv_n,fmt="-",color="red",linewidth=3,alpha=1.0,label="RV",rasterized=True)

style_axis(ax)
ax.legend(loc="lower left", fontsize=14,ncol=3)


plt.savefig(filepath_save + 'cycle.pdf', bbox_inches='tight',dpi=300)
plt.savefig(filepath_save + 'cycle.png', bbox_inches='tight',dpi=150)
plt.close("all")



axd = plt.figure(constrained_layout=True, figsize=(18, 12)).subplot_mosaic("""
    AAB
    CCD
    """)


ax = axd["A"]
ax.set_ylabel(r'$\Delta$ RV (m/s)', fontsize=30, color='black')
ax.yaxis.set_tick_params(labelsize=25)
ax.xaxis.set_tick_params(labelsize=25)
ax.xaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
ax.yaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
ax.set_xlim(min(x_rv)-1100,max(x_rv)+1000)
ax.set_ylim(-20,20)

ax.errorbar(x_rv[RVCL], vrad[RVCL], yerr=svrad[RVCL], fmt='s', color="grey",mfc = "none",markersize=10, elinewidth=2,mew=2,alpha=0.2,label="CLES-LC")
ax.errorbar(x_rv[RVCV], vrad[RVCV], yerr=svrad[RVCV], fmt='s', color="grey",markersize=10, elinewidth=2,mew=2,alpha=0.3,label="CLES-VLC")
ax.errorbar(x_rv[RVUC], vrad[RVUC], yerr=svrad[RVUC], fmt='o', color="blue",markersize=10, elinewidth=2,mew=2,alpha=0.4,label="UCLES")
ax.errorbar(x_rv[RVPF0], vrad[RVPF0], yerr=svrad[RVPF0], fmt='o', color="purple",mfc = "none",markersize=10, elinewidth=2,mew=2,alpha=0.5,label="PFS-0")
ax.errorbar(x_rv[RVPF1], vrad[RVPF1], yerr=svrad[RVPF1], fmt='o', color="purple",markersize=10, elinewidth=2,mew=2,alpha=0.5,label="PFS-1")
ax.errorbar(x_rv[RV03], vrad[RV03], yerr=svrad[RV03], fmt='D', color="orange",mfc = "none",markersize=10,elinewidth=2,mew=2, alpha=1.0,label="HARPS-03")
ax.errorbar(x_rv[RV15], vrad[RV15], yerr=svrad[RV15], fmt='D', color="orange",markersize=10, elinewidth=2,mew=2,alpha=1.0,label="HARPS-15")


ax.errorbar(x_plot_rv,model_plot_rv,fmt="-",color="green",linewidth=3,alpha=0.7,label="GP model",rasterized=True)
ax.errorbar(x_plot_rv,cycle_plot_rv,fmt="-",color="red",linewidth=3,alpha=1.0,label="Cycle model",rasterized=True)


style_axis(ax, labelbottom=False)
ax.legend(loc="lower left", fontsize=14,ncol=4)



plot_gls(axd["B"], x_rv, vrad, svrad1)




ax = axd["C"]
ax.set_xlabel(r'BJD - 2450000 (d)', fontsize=35, color='black')
ax.set_ylabel(r'O - C (m/s)', fontsize=30, color='black')
ax.yaxis.set_tick_params(labelsize=25)
ax.xaxis.set_tick_params(labelsize=25)
ax.xaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
ax.yaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
ax.set_xlim(min(x_rv)-1100,max(x_rv)+1000)
ax.set_ylim(-10,10)

ax.errorbar(x_rv[RVCL], res_rv[RVCL], yerr=svrad[RVCL], fmt='s', color="grey",mfc = "none",markersize=10, elinewidth=2,mew=2,alpha=0.2,label="CL")
ax.errorbar(x_rv[RVCV], res_rv[RVCV], yerr=svrad[RVCV], fmt='s', color="grey",markersize=10, elinewidth=2,mew=2,alpha=0.3,label="CV")
ax.errorbar(x_rv[RVUC], res_rv[RVUC], yerr=svrad[RVUC], fmt='o', color="blue",markersize=10, elinewidth=2,mew=2,alpha=0.4,label="UC")
ax.errorbar(x_rv[RVPF0], res_rv[RVPF0], yerr=svrad[RVPF0], fmt='o', color="purple",mfc = "none",markersize=10, elinewidth=2,mew=2,alpha=0.5,label="PFS 0")
ax.errorbar(x_rv[RVPF1], res_rv[RVPF1], yerr=svrad[RVPF1], fmt='o', color="purple",markersize=10, elinewidth=2,mew=2,alpha=0.5,label="PFS 1")
ax.errorbar(x_rv[RV03], res_rv[RV03], yerr=svrad[RV03], fmt='D', color="orange",mfc = "none",markersize=10,elinewidth=2,mew=2, alpha=1.0,label="HARPS 03")
ax.errorbar(x_rv[RV15], res_rv[RV15], yerr=svrad[RV15], fmt='D', color="orange",markersize=10, elinewidth=2,mew=2,alpha=1.0,label="HARPS 15")

ax.errorbar(x_plot_rv,model_plot_rv*0,fmt=":",color="green",linewidth=3,alpha=0.6,label="Model",rasterized=True)


style_axis(ax)



plot_gls(axd["D"], x_rv, res_rv, svrad1, residuals=True)


plt.savefig(filepath_save + 'model_vrad.pdf', bbox_inches='tight',dpi=300)
plt.savefig(filepath_save + 'model_vrad.png', bbox_inches='tight',dpi=150)
plt.close("all")



e_b = 0 
m_b = 3180
p_b = 409
ph_b = 0.5
m_star = 0.98 
incl_1 = 1*np.pi/180
incl_2 = 10*np.pi/180
k_1 = mass_to_k(m_b, p_b, m_star, incl_1, e_b) #RV amplitude in m/s
k_2 = mass_to_k(m_b, p_b, m_star, incl_2, e_b) #RV amplitude in m/s


t0b = maxx + (ph_b-1)*p_b
planet_1 = -k_1*np.sin(2*np.pi*(x_plot_rv - t0b)/p_b)
planet_2 = -k_2*np.sin(2*np.pi*(x_plot_rv - t0b)/p_b)

axd = plt.figure(constrained_layout=True, figsize=(12, 12)).subplot_mosaic("""
    AA
    BC
    """)


ax = axd["A"]
ax.set_xlabel(r'BJD - 2450000 (d)', fontsize=35, color='black')
ax.set_ylabel(r'$\Delta$ RV (m/s)', fontsize=30, color='black')
ax.yaxis.set_tick_params(labelsize=25)
ax.xaxis.set_tick_params(labelsize=25)
ax.xaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
ax.yaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
ax.set_xlim(min(x_rv)-1100,max(x_rv)+1000)
ax.set_ylim(-20,20)
ax.errorbar(x_rv[RVCL], vrad[RVCL], yerr=svrad[RVCL], fmt='s', color="grey",mfc = "none",markersize=10, elinewidth=2,mew=2,alpha=0.2,label="CLES-L")
ax.errorbar(x_rv[RVCV], vrad[RVCV], yerr=svrad[RVCV], fmt='s', color="grey",markersize=10, elinewidth=2,mew=2,alpha=0.3,label="CLES-V")
ax.errorbar(x_rv[RVUC], vrad[RVUC], yerr=svrad[RVUC], fmt='o', color="blue",markersize=10, elinewidth=2,mew=2,alpha=0.4,label="UCLES")
ax.errorbar(x_rv[RVPF0], vrad[RVPF0], yerr=svrad[RVPF0], fmt='o', color="purple",mfc = "none",markersize=10, elinewidth=2,mew=2,alpha=0.5,label="PFS 0")
ax.errorbar(x_rv[RVPF1], vrad[RVPF1], yerr=svrad[RVPF1], fmt='o', color="purple",markersize=10, elinewidth=2,mew=2,alpha=0.5,label="PFS 1")
ax.errorbar(x_rv[RV03], vrad[RV03], yerr=svrad[RV03], fmt='D', color="orange",mfc = "none",markersize=10,elinewidth=2,mew=2, alpha=1.0,label="HARPS 03")
ax.errorbar(x_rv[RV15], vrad[RV15], yerr=svrad[RV15], fmt='D', color="orange",markersize=10, elinewidth=2,mew=2,alpha=1.0,label="HARPS 15")

ax.errorbar(x_plot_rv,model_plot_rv+planet_1,fmt="-",color="red",linewidth=2,alpha=0.6,label="Calpamos (1$^{\circ}$)",rasterized=True)



style_axis(ax)
ax.legend(loc="lower left", fontsize=14,ncol=4)




ax = axd["B"]
ax.set_xlabel(r'BJD - 2450000 (d)', fontsize=35, color='black')
ax.set_ylabel(r'$\Delta$ RV (m/s)', fontsize=30, color='black')
ax.yaxis.set_tick_params(labelsize=25)
ax.xaxis.set_tick_params(labelsize=25)
ax.xaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
ax.yaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
ax.set_xlim(4000,6000)
ax.set_ylim(-20,20)
ax.errorbar(x_rv[RVCL], vrad[RVCL], yerr=svrad[RVCL], fmt='s', color="grey",mfc = "none",markersize=10, elinewidth=2,mew=2,alpha=0.2,label="CLES-L")
ax.errorbar(x_rv[RVCV], vrad[RVCV], yerr=svrad[RVCV], fmt='s', color="grey",markersize=10, elinewidth=2,mew=2,alpha=0.3,label="CLES-V")
ax.errorbar(x_rv[RVUC], vrad[RVUC], yerr=svrad[RVUC], fmt='o', color="blue",markersize=10, elinewidth=2,mew=2,alpha=0.4,label="UCLES")
ax.errorbar(x_rv[RVPF0], vrad[RVPF0], yerr=svrad[RVPF0], fmt='o', color="purple",mfc = "none",markersize=10, elinewidth=2,mew=2,alpha=0.5,label="PFS 0")
ax.errorbar(x_rv[RVPF1], vrad[RVPF1], yerr=svrad[RVPF1], fmt='o', color="purple",markersize=10, elinewidth=2,mew=2,alpha=0.5,label="PFS 1")
ax.errorbar(x_rv[RV03], vrad[RV03], yerr=svrad[RV03], fmt='D', color="orange",mfc = "none",markersize=10,elinewidth=2,mew=2, alpha=1.0,label="HARPS 03")
ax.errorbar(x_rv[RV15], vrad[RV15], yerr=svrad[RV15], fmt='D', color="orange",markersize=10, elinewidth=2,mew=2,alpha=1.0,label="HARPS 15")

ax.errorbar(x_plot_rv,model_plot_rv+planet_1,fmt="-",color="red",linewidth=2,alpha=0.6,label="Calpamos (1$^{\circ}$)",rasterized=True)



style_axis(ax)


ax = axd["C"]
ax.set_xlabel(r'BJD - 2450000 (d)', fontsize=35, color='black')
ax.yaxis.set_tick_params(labelsize=25)
ax.xaxis.set_tick_params(labelsize=25)
ax.xaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
ax.yaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
ax.set_xlim(8000,10000)
ax.set_ylim(-20,20)
ax.errorbar(x_rv[RVCL], vrad[RVCL], yerr=svrad[RVCL], fmt='s', color="grey",mfc = "none",markersize=10, elinewidth=2,mew=2,alpha=0.2,label="CLES-L")
ax.errorbar(x_rv[RVCV], vrad[RVCV], yerr=svrad[RVCV], fmt='s', color="grey",markersize=10, elinewidth=2,mew=2,alpha=0.3,label="CLES-V")
ax.errorbar(x_rv[RVUC], vrad[RVUC], yerr=svrad[RVUC], fmt='o', color="blue",markersize=10, elinewidth=2,mew=2,alpha=0.4,label="UCLES")
ax.errorbar(x_rv[RVPF0], vrad[RVPF0], yerr=svrad[RVPF0], fmt='o', color="purple",mfc = "none",markersize=10, elinewidth=2,mew=2,alpha=0.5,label="PFS 0")
ax.errorbar(x_rv[RVPF1], vrad[RVPF1], yerr=svrad[RVPF1], fmt='o', color="purple",markersize=10, elinewidth=2,mew=2,alpha=0.5,label="PFS 1")
ax.errorbar(x_rv[RV03], vrad[RV03], yerr=svrad[RV03], fmt='D', color="orange",mfc = "none",markersize=10,elinewidth=2,mew=2, alpha=1.0,label="HARPS 03")
ax.errorbar(x_rv[RV15], vrad[RV15], yerr=svrad[RV15], fmt='D', color="orange",markersize=10, elinewidth=2,mew=2,alpha=1.0,label="HARPS 15")

ax.errorbar(x_plot_rv,model_plot_rv+planet_1,fmt="-",color="red",linewidth=2,alpha=0.6,label="Calpamos (1$^{\circ}$)",rasterized=True)



style_axis(ax, labelleft=False)


plt.savefig(filepath_save + 'model_vrad_add_calp.pdf', bbox_inches='tight',dpi=300)
plt.savefig(filepath_save + 'model_vrad_add_calp.png', bbox_inches='tight',dpi=150)
plt.close("all")


axd = plt.figure(constrained_layout=True, figsize=(16, 9)).subplot_mosaic("""
    A
    """)


ax = axd["A"]
ax.set_xlabel(r'BJD - 2450000 (d)', fontsize=35, color='black')
ax.set_ylabel(r'$\Delta$ RV (m/s)', fontsize=30, color='black')
ax.yaxis.set_tick_params(labelsize=25)
ax.xaxis.set_tick_params(labelsize=25)
ax.xaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
ax.yaxis.set_major_formatter(tk.FormatStrFormatter("%.0f"))
ax.set_xlim(9100,9550)
ax.set_ylim(-20,20)

ax.errorbar(x_rv[RVCL], vrad[RVCL], yerr=svrad[RVCL], fmt='s', color="grey",mfc = "none",markersize=10, elinewidth=2,mew=2,alpha=0.2,label="CLES-L")
ax.errorbar(x_rv[RVCV], vrad[RVCV], yerr=svrad[RVCV], fmt='s', color="grey",markersize=10, elinewidth=2,mew=2,alpha=0.3,label="CLES-V")
ax.errorbar(x_rv[RVUC], vrad[RVUC], yerr=svrad[RVUC], fmt='o', color="blue",markersize=10, elinewidth=2,mew=2,alpha=0.4,label="UCLES")
ax.errorbar(x_rv[RVPF0], vrad[RVPF0], yerr=svrad[RVPF0], fmt='o', color="purple",mfc = "none",markersize=10, elinewidth=2,mew=2,alpha=0.5,label="PFS 0")
ax.errorbar(x_rv[RVPF1], vrad[RVPF1], yerr=svrad[RVPF1], fmt='o', color="purple",markersize=10, elinewidth=2,mew=2,alpha=0.5,label="PFS 1")
ax.errorbar(x_rv[RV03], vrad[RV03], yerr=svrad[RV03], fmt='D', color="orange",mfc = "none",markersize=10,elinewidth=2,mew=2, alpha=1.0,label="HARPS 03")
ax.errorbar(x_rv[RV15], vrad[RV15], yerr=svrad[RV15], fmt='D', color="orange",markersize=10, elinewidth=2,mew=2,alpha=1.0,label="HARPS 15")




ax.errorbar(x_plot_rv,model_plot_rv,fmt="-",color="green",linewidth=3,alpha=0.6,label="Model",rasterized=True)

style_axis(ax)
ax.legend(loc="upper left", fontsize=20,ncol=3)


plt.savefig(filepath_save + 'model_vrad_zoom.pdf', bbox_inches='tight',dpi=300)
plt.savefig(filepath_save + 'model_vrad_zoom.png', bbox_inches='tight',dpi=150)
plt.close("all")