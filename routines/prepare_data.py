from PyAstronomy.pyasl import binningx0dt
import numpy as np 
import pandas as pd

def lbl_eso(file):

    df = pd.read_csv(file, delimiter = "\t", index_col=False)
    x = np.asarray(df["rjd"].values[1:],float)-50000
    rv = np.asarray(df["vrad"].values[1:],float)
    rv  = rv - np.median(rv)
    srv = np.asarray(df["svrad"].values[1:],float)
    crx = np.asarray(df["vrad_chromatic_slope"].values[1:],float)
    scrx = np.asarray(df["svrad_chromatic_slope"].values[1:],float)
    fwhm = np.asarray(df["fwhm"].values[1:],float)
    fwhm = fwhm - np.median(fwhm)
    sfwhm = np.asarray(df["sig_fwhm"].values[1:],float)
    dtemp = np.asarray(df["DTEMP6000"].values[1:],float)
    sdtemp = np.asarray(df["sDTEMP6000"].values[1:],float)
    try: 
        berv = np.asarray(df["HIERARCH ESO DRS BERV"].values[1:],float)
    except: 
        berv = np.asarray(df["HIERARCH ESO QC BERV"].values[1:],float)

    H03 = np.where(x < 7143)[0]
    H15 = np.where(x > 7143)[0]

    poly = np.polyfit(x[H03],fwhm[H03],1)
    fwhm[H03] -= np.polyval(poly,x[H03])

    poly = np.polyfit(x[H03],dtemp[H03],1)
    dtemp[H03] -= np.polyval(poly,x[H03])

    poly = np.polyfit(x[H03],crx[H03],1)
    crx[H03] -= np.polyval(poly,x[H03])

    rv[H03] -= np.median(rv[H03])
    rv[H15] -= np.median(rv[H15])
    fwhm[H03] -= np.median(fwhm[H03])
    fwhm[H15] -= np.median(fwhm[H15])
    crx[H03] -= np.median(crx[H03])
    crx[H15] -= np.median(crx[H15])
    dtemp[H03] -= np.median(dtemp[H03])
    dtemp[H15] -= np.median(dtemp[H15])

    gd = np.where((np.abs(rv) < 5*np.std(rv)) & (np.abs(fwhm) < 5*np.std(fwhm)) & (np.abs(crx) < 5*np.std(crx)) & (np.abs(dtemp) < 5*np.std(dtemp)))[0]
    x = x[gd]
    rv = rv[gd]
    srv = srv[gd]
    fwhm = fwhm[gd]
    sfwhm = sfwhm[gd]
    crx = crx[gd]
    scrx = scrx[gd]
    dtemp = dtemp[gd]
    sdtemp = sdtemp[gd]
    berv = berv[gd]

    H03 = np.where(x < 7143)[0]
    H15 = np.where(x > 7143)[0]

    rv[H03] -= np.median(rv[H03])
    rv[H15] -= np.median(rv[H15])
    fwhm[H03] -= np.median(fwhm[H03])
    fwhm[H15] -= np.median(fwhm[H15])
    crx[H03] -= np.median(crx[H03])
    crx[H15] -= np.median(crx[H15])
    dtemp[H03] -= np.median(dtemp[H03])
    dtemp[H15] -= np.median(dtemp[H15])
    inst = np.concatenate((np.zeros(len(H03)),np.ones(len(H15))))

    r1, dt1 = binningx0dt(x, rv, yerr = srv,dt = 1, x0=min(x)-0.5,
                        useBinCenter=True,useMeanX=True,removeEmpty=True,removeNoError=True)
    x_rv = r1[::,0]
    rv = r1[::,1]
    srv = r1[::,2]

    r1, dt1 = binningx0dt(x, fwhm, yerr = sfwhm,dt = 1, x0=min(x)-0.5,
                        useBinCenter=True,useMeanX=True,removeEmpty=True,removeNoError=True)
    x_fwhm = r1[::,0]
    fwhm = r1[::,1]
    sfwhm = r1[::,2]

    r1, dt1 = binningx0dt(x, crx, yerr = scrx,dt = 1, x0=min(x)-0.5,
                        useBinCenter=True,useMeanX=True,removeEmpty=True,removeNoError=True)
    x_crx = r1[::,0]
    crx = r1[::,1]
    scrx = r1[::,2]

    r1, dt1 = binningx0dt(x, dtemp, yerr = sdtemp,dt = 1, x0=min(x)-0.5,
                        useBinCenter=True,useMeanX=True,removeEmpty=True,removeNoError=True)
    x_dtemp = r1[::,0]
    dtemp = r1[::,1]
    sdtemp = r1[::,2]    

    r1, dt1 = binningx0dt(x, berv, yerr = berv*0+0.001,dt = 1, x0=min(x)-0.5,
                        useBinCenter=True,useMeanX=True,removeEmpty=True,removeNoError=True)
    x_berv = r1[::,0]
    berv = r1[::,1]   

    H03 = np.where(x_rv < 7143)[0]
    H15 = np.where(x_rv > 7143)[0]  
    inst = np.concatenate((np.zeros(len(H03)),np.ones(len(H15))))

    return x_rv,rv,srv,fwhm,sfwhm,crx,scrx,dtemp,sdtemp,berv,inst

def asas_sn(file,filter):

    df = pd.read_csv(file, delimiter = ",", index_col=False)
    x = np.asarray(df["HJD"].values[1:],float)-2450000
    y = np.asarray(df["flux(mJy)"].values[1:],float)
    sy = np.asarray(df["flux_err"].values[1:],float)
    f = df["Filter"].values[1:]

    gd = np.where(f == filter)[0]
    x = x[gd]
    y = y[gd]
    sy = sy[gd]

    med_y = np.median(y)
    y = y/med_y * 1e3 - 1e3
    sy = sy/med_y * 1e3

    gd = np.where((np.abs(y) < np.std(y)*3) & (np.abs(y) < 50) & (sy < np.percentile(sy,95)) & (x > 6500) )[0]
    x = x[gd]
    y = y[gd]
    sy = sy[gd]

    #Rebin data to speed up computations
    r1, dt1 = binningx0dt(x, y, yerr = sy,dt = 1, x0=min(x)-0.5,
                        useBinCenter=True,useMeanX=True,removeEmpty=True,removeNoError=True)

    x = r1[::,0]
    y = r1[::,1]
    sy = r1[::,2]

    poly = np.polyfit(x,y,2)
    y = y - np.polyval(poly,x)

    return x, y, sy

def pfs(file):
    x,y,sy = np.loadtxt(file,unpack=True)

    x = x - 2450000 

    r1, dt1 = binningx0dt(x, y, yerr = sy,dt = 1, x0=min(x)-0.5,
                        useBinCenter=True,useMeanX=True,removeEmpty=True,removeNoError=True)
    x = r1[::,0]
    y = r1[::,1]
    sy = r1[::,2]

    PF0 = np.where(x < 8350)[0]
    PF1 = np.where(x > 8350)[0]

    y[PF0] -= np.median(y[PF0])
    y[PF1] -= np.median(y[PF1])

    inst = np.zeros(len(x))
    inst[PF0] = 0
    inst[PF1] = 1

    return x, y, sy, inst