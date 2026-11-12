load "$NCARG_ROOT/lib/ncarg/nclscripts/csm/gsn_code.ncl"
load "$NCARG_ROOT/lib/ncarg/nclscripts/csm/gsn_csm.ncl"
load "$NCARG_ROOT/lib/ncarg/nclscripts/csm/contributed.ncl"

begin

    dir="/Users/suhasettammal/Personel/Data/TRMM_v7/"

    neof    = 2  ; no. of eof retained

    lags=ispan(0,15,1)  ; lag array starting from 0 to 30 with an intervel 3
    NL=dimsizes(lags)   ; lag array size
    nlag=lags(NL-1)     ;  Nth lag


    latS=-12.5
    latN= 30.5

    lonE=90.5
    lonW=65.5
       
     yr1=1998
     yr2=2010

     nyr=yr2-yr1+1       

	 ;-----------------------
	 ; Step 1: Create EEOF lat-lag structure (Use only summer time data)
	          ;ndays=nyr*122 
     ; Step 2: Project precip anomaly (full data) on to the EEOF structure and create PC time series
	       
		   ;ndays=4745 (1jan1998 to 31dec2010)
		     			  
      ;Here Activating Step-2

     ndays=4745;nyr*122

     ;************************

     fp=addfile("Anom_pr_TRMM_Clim_AnnCyc_remov_1998_2010.nc","r" )
     anom=fp->anom(:,{latS:latN},{lonW:lonE})

     date=ut_calendar(fp->time, -2)
    
     index=new( ndays, integer )
 

        i=0
        do yr=yr1, yr2
             twStrt=yr+"0601"
             twLast=yr+"0930"
             iStrt1 = ind(date.eq.twStrt)        ; desired dates
             iLast1 = ind(date.eq.twLast)
             print( iLast1 )

             index(i:i+121)=ispan(iStrt1,iLast1,1)


             i=i+122
       end do

	   ;---------------
	     ;Step 1: prcp=anom(index,:,:)

         ;Step 2: prcp=anom;(index,:,:)

         ;Here Activating Step-2
         prcp=anom;(index,:,:)


        ;-------------------------

        temp=dim_avg_Wrap( prcp(lat|:,time|:,lon|:) )



        nlat=dimsizes(prcp&lat)
    
        ntime=dimsizes(prcp&time);ndays



         s=0


       nd=ntime-nlag+1

      print("pre-processing...")

       x=new( (/nlat*NL,nd/), float )

       nh=nlat


   ; print( sprinti("%i",nh)+" "+sprinti("%i",nlon) )

    printVarSummary(x)


       do lag=0, NL-1

          t=0
          do time=lags(lag), ntime-nlag+lags(lag)-1

               d=(lag)*nh
               x(d:d+nh-1,t)=temp(0:nh-1,time)
               
                   t=t+1
           end do
       end do




   print("calculation ....")

;************************************************
; Compute extended EOF
;*** *********************************************

  ;---------------------------
  ;  Keep it for Step-2
      ;Here Activating Step-2
   fin=addfile( "eeof_ind_TRMM_1998_2011_65E90E_lonAvg_15.nc","r")
   eof_x=fin->eeof
  ;---------------------------------
    ; Deactivated for step-2
  ;eof_x    = eofunc_Wrap(x  , neof, False)      ; (neof,3*nh)
  eof_ts_x = eofunc_ts_Wrap(x,eof_x,False)   ; (neof,time)


   print(" lag separation...")

    nvar = NL  ;

  ceof = new( (/nvar,neof,nh/), typeof(temp), getFillValue(temp))

  do n=0,neof-1
        l=0
    do lag=0, NL-1
          d=(lag)*nh
       ceof(l,n,:) = eof_x(n,d:d+nh-1)      

        l=l+1

    end do
  end do



       diro=dir 
 

      ;------------------
      ; Step 1:  Create EEOF structure
      
	    ; Not required for step-2

       ;fout1=addfile( "eeof_ind_TRMM_1998_2010_65E90E_lonAvg_"+nlag+".nc","c")
       ;fout1->eeof=eof_x

      ;-------------------------------


       ;printVarSummary(eof_x)

       opt=True
       opt@fout="PCs_eeof_TRMMv7_lonAvg_"+nlag+"_1998_2010.txt"
       fmtf="2x,e11.4,2x,e11.4"

       write_matrix(eof_ts_x,fmtf,opt) 



       ;----------------------
	   ; Step 2: Create PCs

         ; Creating PCs

        fout=addfile( "PCs_eeof_TRMM_65E90E_lonAvg_"+nlag+"_1998_2010.nc","c" )
        fout->PC=eof_ts_x

        ;--------------------

 



 

end 
     

