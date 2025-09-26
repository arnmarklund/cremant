PROGRAM OUTPUTMAG
  !set up modules
  USE sps_vars; USE sps_utils  
  IMPLICIT NONE

  !structure containing all necessary parameters
  TYPE(PARAMS) :: pset

  REAL(SP) m_star,logt,logl,logg,&
           phase,ffco,lmdot, wght, metallicity,&
           met_star, velocity

  !WRITE(*,*) '13'

  !input parameter defined based on COCOA output
  INTEGER :: ik1
  REAL(SP) sm1, slum1, rad1

  INTEGER                     :: zz, i, j, ppos, skiprow, id, nrun=0, nco=0
  REAL(SP), DIMENSION(nspec)  :: spec
  REAL(SP), DIMENSION(nspec)  :: tspec
  REAL(SP), DIMENSION(nspec)  :: comp_spec
  INTEGER, DIMENSION(nbands)  :: mags_comp
  REAL(SP), DIMENSION(nbands) :: mags,cum_mags
  REAL(SP)                    :: dz=0.0, zred=0.0

  CHARACTER(200)  :: col_string
  CHARACTER(100)  :: filter_name
  CHARACTER(100)  :: FMT 
  CHARACTER(1500) :: proj
  CHARACTER(1500) :: abs_mags
  CHARACTER(1500) :: comp_abs_mags
  CHARACTER(10)   :: metallicity_s
  CHARACTER(10)   :: velocity_s
  CHARACTER(10)   :: skiprow_s
  CHARACTER(10)   :: ncols_s

  REAL(SP)  :: distance,redenning,modulus
  REAL(SP)  :: sigma_SB = 5.67040E-5
  REAL(SP)  :: speedlight = 2.99792458E5 !km s-1
  integer   :: io=0
  integer   :: Ncols

  INTEGER, DIMENSION(5)   :: col_idx  ! assuming 5 columns you care about
  INTEGER                 :: z
  INTEGER                 :: filter_n
  REAL(SP), DIMENSION(nz) :: testz=-99.
  REAL(SP), allocatable   :: star_info(:)

  ! Read inputs from the python wrapper
  CALL GETARG(1,proj)                   !
  CALL GETARG(2,abs_mags)
  CALL GETARG(3,comp_abs_mags)
  CALL GETARG(4,metallicity_s)
  CALL GETARG(5,velocity_s)
  CALL GETARG(6,col_string)
  CALL GETARG(7,skiprow_s)
  CALL GETARG(8,ncols_s)

  ! parse comma-separated string into integers
  read (col_string,*) col_idx
  read (skiprow_s,*) skiprow
  read (ncols_s,*) Ncols
  read (metallicity_s,*) metallicity
  read (velocity_s,*) velocity
  read (ncols_s,*) Ncols
  
  allocate(star_info(Ncols))
  col_idx = col_idx + 1     ! python is 0-based, shift indices by 1 for F90

  phase     = 0
  ffco      = 0.0
  lmdot     = 0.0
  wght      = 1.0
  spec      = 0.0
  comp_spec = 0.0

! Setup the spectra libraries
  WRITE(*,*) 'Setup the spectra libraries, please wait, it will take a while..'
  CALL SPS_SETUP(-1)
  WRITE(*,*)

! Format for output file
!   FMT = '(I71x, I71x, 6E16.10, I8, I8, 3I2, 8E16.10, 2I16, 14E16.10, 3E16.10, I3, 11E16.10)'
!   FMT = '(2(I8,1x),13(1P1E16.8,1x),I8,1x,I2,1x,11(1P1E16.8,1x),3(1P1E16.8,1x))'
! Determine the list of Z for the choosen isochrones

  CALL getenv('SPS_HOME',SPS_HOME)
  IF (isoc_type.EQ.'pdva') THEN
     OPEN(1000,FILE=TRIM(SPS_HOME)//'/ISOCHRONES/Padova/Padova2007/zlegend'//&
          '.dat',STATUS='OLD',ACTION='READ')
  ELSE IF (isoc_type.EQ.'prsc') THEN
     OPEN(1000,FILE=TRIM(SPS_HOME)//'/ISOCHRONES/PARSEC/zlegend'//&
          '.dat',STATUS='OLD',ACTION='READ')
  ELSE IF (isoc_type.EQ.'bsti') THEN
     OPEN(1000,FILE=TRIM(SPS_HOME)//'/ISOCHRONES/BaSTI/zlegend'//&
          '.dat',STATUS='OLD',ACTION='READ')
  ELSE IF (isoc_type.EQ.'mist') THEN
     OPEN(1000,FILE=TRIM(SPS_HOME)//'/ISOCHRONES/MIST/zlegend'//&
          '.dat',STATUS='OLD',ACTION='READ')
  ELSE IF (isoc_type.EQ.'bpss') THEN
     OPEN(1000,FILE=TRIM(SPS_HOME)//'/ISOCHRONES/BPASS/zlegend'//&
          '.dat',STATUS='OLD',ACTION='READ')
  ELSE IF (isoc_type.EQ.'gnva') THEN
     OPEN(1000,FILE=TRIM(SPS_HOME)//'/ISOCHRONES/Geneva/zlegend'//&
          '.dat',STATUS='OLD',ACTION='READ')
  ENDIF

! list the Z
  DO z=1,nz
        READ(1000,'(F6.4)') testz(z)
        testz(z) = LOG10(testz(z)/zsol)
  ENDDO
  CLOSE(1000)

! find the metallicity present in the isochrone close to the input one
  DO i=1,nz
     IF(testz(i).GE.metallicity) THEN
        pset%zmet = i
        EXIT
     ENDIF
  END DO

! Determine the required filter bands
  DO i=1,nbands
      mags_comp(i) = 0
  ENDDO

! open filter list
OPEN(11, FILE="filters.txt", STATUS="OLD", ACTION="READ")

! open input file
OPEN(12, FILE=trim(adjustl(proj)))

! open output files
! Output files below, 40 is the output file with absolute magnitude for each star
OPEN(40, FILE=TRIM(ADJUSTL(abs_mags)), STATUS="REPLACE",POSITION='APPEND')

! Output files below, 41 is the output file with integrated absolute magnitude for all stars in the list
OPEN(41, FILE=TRIM(ADJUSTL(comp_abs_mags)), STATUS="REPLACE",POSITION='APPEND')

! write header: start with "id"
WRITE(40,'(A)',ADVANCE='NO') 'id'

! write filter headers
DO
   READ(11,*,IOSTAT=io) filter_n, filter_name
   IF (io.NE.0) EXIT

   mags_comp(filter_n) = 1

   ! add filter name to headers
   WRITE(40,'(1x,A)',ADVANCE='NO') TRIM(filter_name)
   WRITE(41,'(1x,A)',ADVANCE='NO') TRIM(filter_name)
END DO

! finish header lines
WRITE(40,*)
WRITE(41,*)

CLOSE(11)

io=0

  WRITE(*,*) 'Calculating magnitudes..'

!  READ(12,*)
! Loop for all the input star

! Read and discard the first row: to avoid the info contained in the first row of the single.40_xxxx files
! then read all the stars (lines) one by one
    do i = 1, skiprow
        read(12, *)
    end do
  DO
     READ(12,*,IOSTAT=io) star_info
     IF (io.NE.0) THEN
        EXIT
     ELSE
        nrun = nrun + 1
	IF(MOD(nrun,100000).EQ.0) WRITE(*,*) "Calculating for star number ",nrun

! Simulation data input, filename: 12
  id    = star_info(col_idx(1))
  sm1   = star_info(col_idx(2))
  rad1  = star_info(col_idx(3))
  slum1 = star_info(col_idx(4))
  ik1   = star_info(col_idx(5))

        IF(ik1.LT.13) THEN
          logt = - 0.25*LOG10(4*mypi*sigma_SB) &
                 + 0.25*LOG10(slum1*lsun) &
                 - 0.5*LOG10(rad1*rsun)
	      logl = LOG10(slum1)
          logg = LOG10(gsig4pi)+LOG10(sm1)-logl+4*logt

! get the spectrum for the input star
          CALL GETSPEC(pset,sm1,logt,10**logl,&
               logg,phase,ffco,lmdot,wght,spec)
               
! redshift the spectrum according to its line of sight velocity
          tspec=spec
          IF(velocity.GT.0.0) THEN
            zred = velocity/speedlight
            DO j=1,nspec
              tspec(j) = MAX(linterp(spec_lambda*(1+zred),spec,&
              spec_lambda(j)),0.0)
            ENDDO
	      ENDIF
! get the required magnitudes for the star
          CALL GETMAGS(dz,tspec,mags,mags_comp)

! write the stellar id first
        WRITE(40,'(I8)',advance='no') id   

! get the spectrum for the entire system
          comp_spec = comp_spec + tspec
          
          DO i=1,nbands
            IF(mags_comp(i).EQ.1) THEN
              WRITE(40,'(1x,F7.3)',advance='no') mags(i)
              cum_mags(i) = cum_mags(i) + 10**(-0.4*mags(i))
            ENDIF
          END DO
          WRITE(40,*)
          spec = 0.0
          mags = 0.0
          tspec = 0.0
        ELSE
	  nco = nco + 1

    ! write the stellar id first
    WRITE(40,'(I8)',advance='no') id   

	  DO i=1,nbands
            IF(mags_comp(i).EQ.1) THEN
		WRITE(40,'(1x,F7.1)',advance='no') -999.9
	    ENDIF
	  END DO
          WRITE(40,*)
       !   WRITE(*,*) "BH or NS found"
        END IF
     END IF
  END DO

! Obtain total magnitudes for the entire system

   DO i=1,nbands
     IF(mags_comp(i).EQ.1) THEN
       WRITE(41,'(1x,F7.3)',advance='no') -2.5*LOG10(cum_mags(i))
     ENDIF
   END DO
   WRITE(41,*)

  CLOSE(41)
  CLOSE(40)
  CLOSE(12)
  WRITE(*,*) "Magnitude calculation ended"
  WRITE(*,*) "Total number of star input: ",nrun
  WRITE(*,*) "Total number of star calculated: ",nrun-nco

END PROGRAM OUTPUTMAG
