import os 

os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['RDMAV_FORK_SAFE'] = '1'

from datetime import datetime
import dynesty

from math import exp as m_exp
import multiprocessing
from multiprocessing import Pool
import numpy as np
from routines.sampler_run_resources import prepare_priors
from routines.fused_covariance import FusedCov
from spleaf import cov,term
from   tqdm import trange
import glob
from routines.planet_tools import k_to_msini

maxx = 9472
midx = 9392.645
PI = np.pi
TWO_PI = 2*np.pi
SEED = 42   # random seed (sampler and random draws), for reproducibility

def prior_transform(cube):
    params = np.array([priors_ns[i].ppf(cube[i]) for i in range(len(priors_ns))])
    return params

def loglike(cube):
    l_jit_rv_h03, l_jit_rv_h15, l_jit_rv_pf0,l_jit_rv_pf1,l_jit_rv_uc,l_jit_rv_cl,l_jit_rv_cv,\
    v0_rv_h03,v0_rv_h15,v0_rv_pf0,v0_rv_pf1,v0_rv_uc,v0_rv_cl,v0_rv_cv,\
    l_k1,l_p1,ph1= cube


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

    p_cyc = m_exp(l_p_cyc)
    ang_freq_cyc = TWO_PI/p_cyc
    tcyc1        = maxx + p_cyc*(ph1_cyc-1)
    tcyc2        = maxx + 0.5*p_cyc*(ph2_cyc-1)

    ts_gp = m_exp(l_ts_gp)
    q_gp = PI*ts_gp/prot_gp
    scale_gp = m_exp(l_scale_gp)

    k1 = m_exp(l_k1)
    p1 = 10**l_p1                  # the period prior is in log10
    ang_freq1 = TWO_PI/p1
    t01 = maxx + TWO_PI*(ph1-1)/ang_freq1

    #Spectroscopic data 
    y_full1 = y_full.copy()


    ####################################
    #                                  #
    #           DTEMP                  #    
    #                                  #
    ####################################
    index = 0
    times = t_full[series_index[index]]
    v0_dtemp = y_full1[series_index[index]] * 0
    v0_dtemp[AC03] = v0_dtemp_h03 
    v0_dtemp[AC15] = v0_dtemp_h15 
    poly = lin_dtemp*(times - midx) + quad_dtemp*(times - midx)**2
    cycle = -a1_cyc_dtemp*np.sin(ang_freq_cyc*(times - tcyc1)) - a2_cyc_dtemp*np.sin(2*ang_freq_cyc*(times - tcyc2))
    y_full1[series_index[index]] -= v0_dtemp + poly + cycle



    ####################################
    #                                  #
    #           FWHM                   #    
    #                                  #
    ####################################
    index = 1
    times = t_full[series_index[index]]
    v0_fwhm = y_full1[series_index[index]] * 0
    v0_fwhm[AC03] = v0_fwhm_h03 
    v0_fwhm[AC15] = v0_fwhm_h15 
    poly = lin_fwhm*(times - midx)  + quad_fwhm*(times - midx)**2
    cycle = -a1_cyc_fwhm*np.sin(ang_freq_cyc*(times - tcyc1)) - a2_cyc_fwhm*np.sin(2*ang_freq_cyc*(times - tcyc2))
    y_full1[series_index[index]] -= v0_fwhm + poly + cycle



    ####################################
    #                                  #
    #           RV                     #    
    #                                  #
    ####################################
    index = 2
    times = t_full[series_index[index]]
    v0_rv = y_full1[series_index[index]] * 0
    v0_rv[RV03] = v0_rv_h03 
    v0_rv[RV15] = v0_rv_h15 
    v0_rv[RVPF0] = v0_rv_pf0
    v0_rv[RVPF1] = v0_rv_pf1
    v0_rv[RVUC] = v0_rv_uc
    v0_rv[RVCL] = v0_rv_cl
    v0_rv[RVCV] = v0_rv_cv
    poly = lin_rv*(times - midx) + quad_rv*(times - midx)**2
    cycle = -a1_cyc_rv*np.sin(ang_freq_cyc*(times - tcyc1)) - a2_cyc_rv*np.sin(2*ang_freq_cyc*(times - tcyc2))
    planet1 = -k1*np.sin(ang_freq1*(times - t01))
    y_full1[series_index[index]] -= v0_rv + poly + cycle + planet1


    # In the order of CS.param: 11 jitters, gp.a (sig, P0, Q) at P_rot,
    # gp.b (sig, P0, Q) at P_rot/2, gp.alpha_0..2, gp.beta_0..2
    params_gp_spec = [jit_dtemp_h03,jit_dtemp_h15,
                      jit_fwhm_h03,jit_fwhm_h15,
                      jit_rv_h03,jit_rv_h15,jit_rv_pf0,jit_rv_pf1,jit_rv_uc,jit_rv_cl,jit_rv_cv,
                      1, prot_gp, q_gp, 
                      scale_gp, 0.5*prot_gp, 2*q_gp, 
                      a_gp_dtemp, a_gp_fwhm, a_gp_rv, 
                      0         ,b_gp_fwhm, b_gp_rv]

    # Fused, compiled equivalent of CS.set_param(params_gp_spec, params_gp_spec_names)
    CS_fused.set_param(params_gp_spec)

    return CS.loglike(y_full1)



def init_worker(priors_ns_test):
    """Give each pool worker the priors of the current test."""
    global priors_ns
    priors_ns = priors_ns_test


# Activity model: medians from the most recent completed run of 03 (first
# column of its PARAMS.dat; the last row holds logZ)
params_file = sorted(glob.glob("results/model/*/activity_model/PARAMS.dat"))[-1]
print("Using activity model from",os.path.dirname(params_file))
activity_medians = np.loadtxt(params_file)[:-1,0]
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
    a_gp_rv,b_gp_rv= activity_medians

date = datetime.today().strftime('%Y-%m-%d') 

filepath_save = "results/model/"+str(date)+"/detection_limits/"  #Set up the results folder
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
# Fused, compiled set_param for CS: reads its structure (series, jitters,
# GP terms, parameter order) once and fills the covariance in one pass
CS_fused = FusedCov(CS)
# Compile the fused fill once here, before the worker pool is created, so the
# workers do not all try to write numba's cache at the same time
CS_fused.set_param(np.ones(len(CS.param)))

####################################
#                                  #
#       Define Priors              #    
#                                  #
#################################### 


# Everything above runs at import time, so that the worker processes of the
# multiprocessing pool (which re-import this script where processes are
# spawned, e.g. Windows) have the data, covariance and functions they need.
# Everything below must only run in the main process.
if __name__ == "__main__":
    ntests = 1000

    pmin = 0.9
    pmax = 4020
    lpmin = np.log10(pmin)
    lpmax = np.log10(pmax)

    # ntests period windows, equal in log10, from pmin to pmax
    lpedges = np.linspace(lpmin,lpmax,ntests+1)
    wsize = lpedges[1]-lpedges[0]
    lptest = lpedges[:-1]+wsize/2     # window centres

    period =[]

    amplitude_1 = []
    amplitude_99 = []

    msini_1 = []
    msini_99 = []

    mass_u_1 = []
    mass_u_99 = []

    mass_n_1 = []
    mass_n_99 = []

    save = 100


    for i in trange(0,ntests):
        p3 = 10**lptest[i]
        rng = np.random.default_rng(SEED + i)   # seed of this test

        priors = [[r"Log Jit RV H03","U",-5,10],
              [r"Log Jit RV H15","U",-5,10],
              [r"Log Jit RV PFS0","U",-5,10],
              [r"Log Jit RV PFS1","U",-5,10],
              [r"Log Jit RV UC","U",-5,10],
              [r"Log Jit RV CLES-L","U",-5,10],
              [r"Log Jit RV CLES-V","U",-5,10],          
              [r"V0 RV H03","N",0,20],
              [r"V0 RV H15","N",0,20],
              [r"V0 RV PFS0","N",0,20],
              [r"V0 RV PFS1","N",0,20],
              [r"V0 RV UC","N",0,20],
              [r"V0 RV CLES-L","N",0,20],
              [r"V0 RV CLES-V","N",0,20],          
              [r"Log K1","U",-5,10],
              [r"Log Period 1 (d)","U",lptest[i]-wsize/2,wsize],
              [r"PH1","U",0,1]]     



        priors_ns,priors_print,labels = prepare_priors(priors)

        cpu = multiprocessing.cpu_count() - 2   # leave two cores free
        pool = Pool(cpu, initializer=init_worker, initargs=(priors_ns,))

        ndim = len(priors_ns)
        nlive = ndim*10
        dlogz_stop =0.01
        queue =  int(cpu*2)

        sampler = dynesty.NestedSampler(loglike, prior_transform, ndim,nlive=nlive, pool=pool,queue_size=queue,sample="rwalk",rstate=rng)

        # Run the sampler
        sampler.run_nested(dlogz=dlogz_stop,print_progress=False)
        pool.close()
        pool.terminate()

        # Format results
        results = sampler.results
        samples = results.samples_equal(rstate=rng)

        lk3 = samples[:,labels.index("Log K1")]
        k3 = np.exp(lk3)
        lp3 = samples[:,labels.index("Log Period 1 (d)")]
        p3i = 10**lp3

        ms = rng.normal(0.98,0.04,len(k3))
        cosi = rng.uniform(0,1,len(k3))
        inc_u = np.arccos(cosi)
        # Stellar inclination: v sin i = 1.74 km/s, R = 0.91 Rsun, P_rot from 03 -> v_eq = 2.21 km/s
        inc_n = rng.normal(51.9,5.5,len(k3))*np.pi/180
        msini = k_to_msini(k3, p3i, ms)
        mass_u = msini/np.sin(inc_u)
        mass_n = msini/np.sin(inc_n)

        k3_lim_1 = np.percentile(k3,1)   
        msini_lim_1 = np.percentile(msini,1)
        mass_u_lim_1 = np.percentile(mass_u,1)
        mass_n_lim_1 = np.percentile(mass_n,1)

        k3_lim_99 = np.percentile(k3,99)   
        msini_lim_99 = np.percentile(msini,99)
        mass_u_lim_99 = np.percentile(mass_u,99)
        mass_n_lim_99 = np.percentile(mass_n,99)


        print("")
        print("Period",round(p3,2),"d")

        print("K <",round(k3_lim_99,3),"m/s")
        print("Msini < ",round(msini_lim_99,2),"Me")
        print("Mass (52º) <",round(mass_n_lim_99,2),"Me")
        print("Mass (0-90º) <",round(mass_u_lim_99,2),"Me")
        print("")

        period.append(p3)
        amplitude_1.append(k3_lim_1)
        amplitude_99.append(k3_lim_99)
        msini_1.append(msini_lim_1)
        msini_99.append(msini_lim_99)
        mass_u_1.append(mass_u_lim_1)
        mass_u_99.append(mass_u_lim_99)
        mass_n_1.append(mass_n_lim_1)
        mass_n_99.append(mass_n_lim_99)

        if i % save:
            continue
        print("saving")
        period_s = np.array(period)
        amplitude_1_s = np.array(amplitude_1)
        amplitude_99_s = np.array(amplitude_99)
        msini_1_s = np.array(msini_1)
        msini_99_s = np.array(msini_99)
        mass_u_1_s = np.array(mass_u_1)
        mass_u_99_s = np.array(mass_u_99)
        mass_n_1_s = np.array(mass_n_1)
        mass_n_99_s = np.array(mass_n_99)


        matrix = np.column_stack((period_s,amplitude_1_s,amplitude_99_s,msini_1_s,msini_99_s,mass_u_1_s,mass_u_99_s,mass_n_1_s,mass_n_99_s))
        np.savetxt(filepath_save+"periods_local_plsub.dat",matrix)
        print("")

    period_s = np.array(period)
    amplitude_1_s = np.array(amplitude_1)
    amplitude_99_s = np.array(amplitude_99)
    msini_1_s = np.array(msini_1)
    msini_99_s = np.array(msini_99)
    mass_u_1_s = np.array(mass_u_1)
    mass_u_99_s = np.array(mass_u_99)
    mass_n_1_s = np.array(mass_n_1)
    mass_n_99_s = np.array(mass_n_99)

    matrix = np.column_stack((period_s,amplitude_1_s,amplitude_99_s,msini_1_s,msini_99_s,mass_u_1_s,mass_u_99_s,mass_n_1_s,mass_n_99_s))
    np.savetxt(filepath_save+"periods_local_plsub.dat",matrix)
