import numpy as np 
import os 

from routines import prepare_data
from routines import prepare_data_plots

from PyAstronomy.pyasl import binningx0dt

plx = 83.0606
mua = 1331.027
mub = 647.725

dist=1./(plx/1000.)
mua=mua/1000.
mub=mub/1000.

sec=((0.23* (dist/10.)*(mua**2. + mub**2.))/365.25)


filepath_plots = "plots/first_look/"  #Set up the results folder
if not os.path.exists(filepath_plots ): os.makedirs(filepath_plots)

filepath_data = "data/"


#################################################################################
#    ASAS-SN data
#################################################################################

file_asas_sn = "data/PHOT/asas_sn.csv"

x_asas_sn_v,y_asas_sn_v,sy_asas_sn_v = prepare_data.asas_sn(file_asas_sn,filter="V")

prepare_data_plots.plot_spec_series(x_asas_sn_v,y_asas_sn_v,sy_asas_sn_v,"BJD - 2450000",r"$Delta$ Flux V (ppt)",filepath_plots,"ASAS-SN-V")

x_asas_sn_g,y_asas_sn_g,sy_asas_sn_g = prepare_data.asas_sn(file_asas_sn,filter="g")

prepare_data_plots.plot_spec_series(x_asas_sn_g,y_asas_sn_g,sy_asas_sn_g,"BJD - 2450000",r"$Delta$ Flux g (ppt)",filepath_plots,"ASAS-SN-g")


#################################################################################
#    TESS data 
#################################################################################
file_tess = "data/PHOT/TESS/zet2Ret_5m.dat"

x_tess,y_tess,sy_tess = np.loadtxt(file_tess,unpack=True)

r1, dt1 = binningx0dt(x_tess, y_tess, yerr = sy_tess,dt = 0.25, x0=min(x_tess)-0.125,
                        useBinCenter=True,useMeanX=True,removeEmpty=True,removeNoError=True)

x_tess = r1[::,0]
y_tess = r1[::,1]
sy_tess = r1[::,2]

data = x_tess[1:]-x_tess[:-1]
cut = np.where(data > 10)[0]

prepare_data_plots.plot_spec_series(x_tess[0:cut[0]],y_tess[0:cut[0]],sy_tess[0:cut[0]],"BJD - 2450000",r"Flux",filepath_plots,"TESS_1")
prepare_data_plots.plot_spec_series(x_tess[cut[0]+1:cut[1]],y_tess[cut[0]+1:cut[1]],sy_tess[cut[0]+1:cut[1]],"BJD - 2450000",r"Flux",filepath_plots,"TESS_2")
prepare_data_plots.plot_spec_series(x_tess[cut[1]+1:cut[2]],y_tess[cut[1]+1:cut[2]],sy_tess[cut[1]+1:cut[2]],"BJD - 2450000",r"Flux",filepath_plots,"TESS_3")
prepare_data_plots.plot_spec_series(x_tess[cut[2]+1:912],y_tess[cut[2]+1:912],sy_tess[cut[2]+1:912],"BJD - 2450000",r"Flux",filepath_plots,"TESS_4")


#################################################################################
#    HARPS data
#################################################################################

file_lbl = "data/SPEC/harps_lbl.rdb"

x_h,rv_h,srv_h,fwhm_h,sfwhm_h,crx_h,scrx_h,dtemp_h,sdtemp_h,berv_h,inst_h = prepare_data.lbl_eso(file_lbl)

rv_h = rv_h - sec*(x_h-min(x_h))
H03 = np.where(x_h < 7143)[0]
H15 = np.where(x_h > 7143)[0]

rv_h[H03] -= np.median(rv_h[H03])
rv_h[H15] -= np.median(rv_h[H15])


prepare_data_plots.plot_spec_series(x_h,rv_h,srv_h,"BJD - 2450000",r"RV (m/s)",filepath_plots,"HARPS_RV")
prepare_data_plots.plot_spec_series(x_h,fwhm_h,sfwhm_h,"BJD - 2450000",r"FWHM (m/s)",filepath_plots,"HARPS_FWHM")
prepare_data_plots.plot_spec_series(x_h,crx_h,scrx_h,"BJD - 2450000",r"CRX",filepath_plots,"HARPS_CRX")
prepare_data_plots.plot_spec_series(x_h,berv_h,berv_h*0+1e-6,"BJD - 2450000",r"BERV (m/s)",filepath_plots,"HARPS_BERV")
prepare_data_plots.plot_spec_series(x_h,dtemp_h,sdtemp_h,"BJD - 2450000",r"$\Delta$ Temperature (K)",filepath_plots,"HARPS_DTEMP")


#################################################################################
#    PFS
#################################################################################

file_pfs = "data/SPEC/pfs.dat"
x_pfs,rv_pfs,srv_pfs,inst_pfs = prepare_data.pfs(file_pfs)

prepare_data_plots.plot_spec_series(x_pfs,rv_pfs,srv_pfs,"BJD - 2450000",r"RV (m/s)",filepath_plots,"PFS_RV")

PF0 = np.where(inst_pfs == 0)[0]
PF1 = np.where(inst_pfs == 1)[0]


#################################################################################
#    UCLES
#################################################################################

file_ucles = "data/SPEC/ucles.dat"
x_uc,rv_uc,srv_uc = np.loadtxt(file_ucles,unpack=True)
x_uc = x_uc - 2450000

gd = np.where(np.abs(rv_uc) < 3*np.std(rv_uc))[0]
rv_uc = rv_uc[gd]
srv_uc = srv_uc[gd]
x_uc = x_uc[gd]

r1, dt1 = binningx0dt(x_uc, rv_uc, yerr = srv_uc,dt = 1, x0=min(x_uc)-0.5,
                        useBinCenter=True,useMeanX=True,removeEmpty=True,removeNoError=True)
x_uc = r1[::,0]
rv_uc= r1[::,1]
srv_uc = r1[::,2]

prepare_data_plots.plot_spec_series(x_uc,rv_uc,srv_uc,"BJD - 2450000",r"RV (m/s)",filepath_plots,"UCLES_RV")

#################################################################################
#    CES-L
#################################################################################

file_ces = "data/SPEC/zet2ret_l.dat"
x_l, rv_l,srv_l = np.loadtxt(file_ces,unpack=True)
x_l = x_l - 2450000
rv_l -= np.median(rv_l)

gd = np.where(np.abs(rv_l) < 3*np.std(rv_l))[0]
rv_l = rv_l[gd]
srv_l = srv_l[gd]
x_l = x_l[gd]

r1, dt1 = binningx0dt(x_l, rv_l, yerr = srv_l,dt = 1, x0=min(x_l)-0.5,
                        useBinCenter=True,useMeanX=True,removeEmpty=True,removeNoError=True)
x_l = r1[::,0]
rv_l = r1[::,1]
srv_l = r1[::,2]

prepare_data_plots.plot_spec_series(x_l,rv_l,srv_l,"BJD - 2450000",r"RV (m/s)",filepath_plots,"CES-L_RV")


#################################################################################
#    CES-V
#################################################################################

file_ces = "data/SPEC/zet2ret_v.dat"
x_v, rv_v,srv_v = np.loadtxt(file_ces,unpack=True)
x_v = x_v - 2450000
rv_v -= np.median(rv_v)

gd = np.where(np.abs(rv_v) < 3*np.std(rv_v))[0]
rv_v = rv_v[gd]
srv_v = srv_v[gd]
x_v = x_v[gd]

r1, dt1 = binningx0dt(x_v, rv_v, yerr = srv_v,dt = 1, x0=min(x_v)-0.5,
                        useBinCenter=True,useMeanX=True,removeEmpty=True,removeNoError=True)
x_v = r1[::,0]
rv_v = r1[::,1]
srv_v = r1[::,2]

prepare_data_plots.plot_spec_series(x_v,rv_v,srv_v,"BJD - 2450000",r"RV (m/s)",filepath_plots,"CES-V_RV")

#################################################################################
#    Merge data
#################################################################################

x_rv = np.concatenate((x_h[H03],x_h[H15],x_pfs[PF0],x_pfs[PF1],x_uc,x_l,x_v))
vrad = np.concatenate((rv_h[H03],rv_h[H15],rv_pfs[PF0],rv_pfs[PF1],rv_uc,rv_l,rv_v))
svrad = np.concatenate((srv_h[H03],srv_h[H15],srv_pfs[PF0],srv_pfs[PF1],srv_uc,srv_l,srv_v))
inst  = np.concatenate((x_h[H03]*0,x_h[H15]*0+1,x_pfs[PF0]*0+2,x_pfs[PF1]*0+3,x_uc*0+4,x_l*0+5,x_v*0+6))

order = np.argsort(x_rv)
x_rv = x_rv[order]
vrad = vrad[order]
svrad = svrad[order]
inst = inst[order]

prepare_data_plots.plot_spec_series(x_rv,vrad,svrad,"BJD - 2450000",r"RV (m/s)",filepath_plots,"ALL_RV")

matrix = np.column_stack((x_rv,vrad,svrad,inst))
np.savetxt("data/rvdata.dat",matrix,fmt="%10.8f")


x_act = np.concatenate((x_h[H03],x_h[H15]))
fwhm = np.concatenate((fwhm_h[H03],fwhm_h[H15]))
sfwhm = np.concatenate((sfwhm_h[H03],sfwhm_h[H15]))
dtemp = np.concatenate((dtemp_h[H03],dtemp_h[H15]))
sdtemp = np.concatenate((sdtemp_h[H03],sdtemp_h[H15]))
inst = np.concatenate((x_h[H03]*0,x_h[H15]*0+1)) 

matrix = np.column_stack((x_act,fwhm,sfwhm,dtemp,sdtemp,inst))
np.savetxt("data/activity.dat",matrix,fmt="%10.8f")