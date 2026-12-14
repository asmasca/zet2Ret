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
from routines.planet_tools import mass_to_k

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
    l_k1,p1,ph1= cube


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



def init_worker(y_full_test):
    """Give each pool worker the RVs (with the injected planet) of the current test."""
    global y_full
    y_full = y_full_test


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

filepath_save = "results/model/"+str(date)+"/injection_recovery/"  #Set up the results folder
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




# Data structure and covariance. Only the RV values change between tests
# (injected planet), not the times, errors or series, so they are built once.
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
      [r"Log K1","U",-5,11],
      [r"Period 1 (d)","N",409,41],
      [r"PH1","U",0,1]]     



priors_ns,priors_print,labels = prepare_priors(priors)

# Everything above runs at import time, so that the worker processes of the
# multiprocessing pool (which re-import this script where processes are
# spawned, e.g. Windows) have the data, covariance and functions they need.
# Everything below must only run in the main process.
if __name__ == "__main__":
    ntests = 100

    inclination = []
    gen_amp = []
    meas_amp = []
    meas_amp_p = []
    meas_amp_m = []

    min_i = 0.01*np.pi/180 
    max_i = 1*np.pi/180
    i_test = np.linspace(np.log10(min_i),np.log10(max_i),ntests)


    save = 10
    for i in trange(0,ntests):
        rng = np.random.default_rng(SEED + i)   # seed of this test

        e_b = 0 
        m_b = 3180
        p_b = 409
        ph_b = 0.5
        m_star = 0.98 
        incl_b = 10**i_test[i]

        k_b = mass_to_k(m_b, p_b, m_star, incl_b, e_b) #RV amplitude in m/s

        t0b = maxx + (ph_b-1)*p_b
        planet_b = -k_b*np.sin(2*np.pi*(x_rv - t0b)/p_b)
        vrad_p = vrad + planet_b



        
        # Only the RVs change: recompute y_full with the injected planet
        t_full_test, y_full, yerr_full_test, series_index_test = cov.merge_series(
            [x_act,x_act,x_rv], [dtemp,fwhm,vrad_p], [sdtemp,sfwhm,svrad])
        assert np.array_equal(t_full_test, t_full)


        cpu = multiprocessing.cpu_count() - 2   # leave two cores free
        pool = Pool(cpu, initializer=init_worker, initargs=(y_full,))

        ndim = len(priors_ns)
        nlive = ndim*10
        dlogz_stop =0.01
        queue =  int(cpu*2)

        sampler = dynesty.NestedSampler(loglike, prior_transform, ndim,nlive=nlive, pool=pool,queue_size=queue,sample="rslice",rstate=rng)

        # Run the sampler
        sampler.run_nested(dlogz=dlogz_stop,print_progress=False)
        pool.close()
        pool.terminate()

        # Format results
        results = sampler.results
        samples = results.samples_equal(rstate=rng)

        lk3 = samples[:,labels.index("Log K1")]
        k3 = np.exp(lk3)
        p3 = samples[:,labels.index("Period 1 (d)")]

   

        k3_med = np.percentile(k3,50)
        k3_p = np.percentile(k3,84) - k3_med
        k3_m = np.percentile(k3,16) - k3_med   



        print("")
        print("Inclination",round(incl_b*180/np.pi,4),"deg")
        print("Generated K",round(k_b,3),"m/s")
        print("Measured K",round(k3_med,3),"+",round(k3_p,3),round(k3_m,3),"m/s")
        print("Accuracy",round( np.abs((k3_med-k_b))/k_b*100,2),"%")
        print("Precision",round(np.abs(k3_med/k3_m),1),"sigma")
        print("")

        inclination.append(incl_b)
        gen_amp.append(k_b)
        meas_amp.append(k3_med)
        meas_amp_p.append(k3_p)
        meas_amp_m.append(k3_m)


        if i % save:
            continue
        print("saving")
        inclination_s = np.array(inclination)
        gen_amp_s = np.array(gen_amp)
        meas_amp_s = np.array(meas_amp)
        meas_amp_p_s = np.array(meas_amp_p)
        meas_amp_m_s = np.array(meas_amp_m)


        matrix = np.column_stack((inclination_s,gen_amp_s,meas_amp_s,meas_amp_p_s,meas_amp_m_s))
        np.savetxt(filepath_save+"meas_amp_incl.dat",matrix)
        print("")

    matrix = np.column_stack((inclination_s,gen_amp_s,meas_amp_s,meas_amp_p_s,meas_amp_m_s))
    np.savetxt(filepath_save+"meas_amp_incl.dat",matrix)
