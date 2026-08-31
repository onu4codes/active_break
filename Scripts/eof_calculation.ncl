load "$NCARG_ROOT/lib/ncarg/nclscripts/csm/gsn_code.ncl"
load "$NCARG_ROOT/lib/ncarg/nclscripts/csm/gsn_csm.ncl"
load "$NCARG_ROOT/lib/ncarg/nclscripts/csm/contributed.ncl"

begin

    ;=====================================================
    ; USER SETTINGS
    ;=====================================================

    dir     = "/Users/admin/Documents/GitHub/active_break/data/gpcp_raw"
    infile  = "gpcp_anomalies.nc"   ; <-- input anomaly file

    neof    = 2                 ; number of EOFs retained

    lags    = ispan(0,15,1)     ; lag array, 0 to 15, step 1
    NL      = dimsizes(lags)    ; number of lags
    nlag    = lags(NL-1)        ; max lag

    latS = -12.5
    latN =  30.5
    lonE =  90.5
    lonW =  65.5

    yr1 = 1997
    yr2 = 2008
    nyr = yr2-yr1+1

    ndays_summer = nyr*122      ; summer-only day count (Jun1-Sep30 x nyr years)

    ;=====================================================
    ; READ INPUT DATA
    ;=====================================================

    fp   = addfile(infile,"r")
    anom = fp->anom(:,{latS:latN},{lonW:lonE})
    date = ut_calendar(fp->time, -2)

    ndays_full = dimsizes(fp->time)     ; total days in the input file (Step-2 data range)

    ;=====================================================
    ; STEP 1: Build summer-day index (Jun1-Sep30, each year)
    ;=====================================================

    index = new( ndays_summer, integer )

    i = 0
    do yr = yr1, yr2
        twStrt = yr+"0601"
        twLast = yr+"0930"
        iStrt1 = ind(date.eq.twStrt)
        iLast1 = ind(date.eq.twLast)
        print( iLast1 )

        index(i:i+121) = ispan(iStrt1,iLast1,1)

        i = i+122
    end do

    ;=====================================================
    ; STEP 1: Build EEOF structure (summer-only data)
    ;=====================================================

    prcp_summer = anom(index,:,:)

    temp_summer = dim_avg_Wrap( prcp_summer(lat|:,time|:,lon|:) )

    nlat  = dimsizes(prcp_summer&lat)
    nh    = nlat

    ntime_summer = dimsizes(prcp_summer&time)
    nd_summer    = ntime_summer - nlag + 1

    print("pre-processing (Step 1: summer data)...")

    x_summer = new( (/nlat*NL,nd_summer/), float )

    do lag=0, NL-1
        t = 0
        do time=lags(lag), ntime_summer-nlag+lags(lag)-1
            d = (lag)*nh
            x_summer(d:d+nh-1,t) = temp_summer(0:nh-1,time)
            t = t+1
        end do
    end do

    print("calculating EEOF structure (Step 1)....")

    eof_x = eofunc_Wrap(x_summer, neof, False)      ; (neof, nlat*NL)

    ;=====================================================
    ; STEP 2: Project full data record onto EEOF structure
    ;=====================================================

    prcp_full = anom      ; full (unsubset) time record

    temp_full = dim_avg_Wrap( prcp_full(lat|:,time|:,lon|:) )

    ntime_full = dimsizes(prcp_full&time)
    nd_full    = ntime_full - nlag + 1

    print("pre-processing (Step 2: full data)...")

    x_full = new( (/nlat*NL,nd_full/), float )

    do lag=0, NL-1
        t = 0
        do time=lags(lag), ntime_full-nlag+lags(lag)-1
            d = (lag)*nh
            x_full(d:d+nh-1,t) = temp_full(0:nh-1,time)
            t = t+1
        end do
    end do

    print("calculating PC time series (Step 2)....")

    eof_ts_x = eofunc_ts_Wrap(x_full, eof_x, False)   ; (neof, time)

    ;=====================================================
    ; LAG SEPARATION (reshape EEOF pattern by lag)
    ;=====================================================

    print(" lag separation...")

    nvar = NL

    ceof = new( (/nvar,neof,nh/), typeof(temp_summer), getFillValue(temp_summer))

    do n=0,neof-1
        l = 0
        do lag=0, NL-1
            d = (lag)*nh
            ceof(l,n,:) = eof_x(n,d:d+nh-1)
            l = l+1
        end do
    end do

    ;=====================================================
    ; SAVE OUTPUTS
    ;=====================================================

    diro = dir

    ; --- Save EEOF spatial structure ---
    fout1 = addfile( diro+"eeof_ind_gpcp_"+yr1+"_"+yr2+"_65E90E_lonAvg_"+nlag+".nc","c")
    fout1->eeof = eof_x

    ; --- Save PC time series (text file) ---
    opt  = True
    opt@fout = diro+"PCs_eeof_gpcp_lonAvg_"+nlag+"_"+yr1+"_"+yr2+".txt"
    fmtf = "2x,e11.4,2x,e11.4"
    write_matrix(eof_ts_x,fmtf,opt)

    ; --- Save PC time series (NetCDF file) ---
    fout2 = addfile( diro+"PCs_eeof_gpcp_65E90E_lonAvg_"+nlag+"_"+yr1+"_"+yr2+".nc","c" )
    fout2->PC = eof_ts_x

    print("Done. Outputs written to: "+diro)

end