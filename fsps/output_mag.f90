PROGRAM OUTPUTMAG
  !set up modules
  USE sps_vars; USE sps_utils; USE get_stars
  IMPLICIT NONE

  !structure containing all necessary parameters
  TYPE(PARAMS) :: pset

  REAL(SP) m_star,logt,logl,logg,&
           phase,ffco,lmdot, wght, metallicity,&
           met_star, velocity


  !input parameter defined based on COCOA output
  ! INTEGER :: ik1, ik2, ik3
  ! REAL(SP) sm1, slum1, rad1, sm2, slum2, rad2, sm3, slum3, rad3

  INTEGER                     :: zz, i, j, ppos, skiprow, id, nrun=0, nco=0
  REAL(SP), DIMENSION(nspec)  :: comp_spec
  INTEGER, DIMENSION(nbands)  :: mags_comp
  REAL(SP), DIMENSION(nbands) :: mags,cum_mags

  CHARACTER(200)  :: col_string, col_string2, col_string3
  CHARACTER(100)  :: filter_name
  CHARACTER(100)  :: FMT 
  CHARACTER(1500) :: proj, proj2, proj3                     ! For Nbody: single, binaries and triples
  CHARACTER(1500) :: abs_mags
  CHARACTER(1500) :: comp_abs_mags
  CHARACTER(10)   :: metallicity_s
  CHARACTER(10)   :: velocity_s
  CHARACTER(10)   :: skiprow_s
  CHARACTER(10)   :: ncols_s, ncols_s2, ncols_s3

  REAL(SP)  :: distance,redenning,modulus
  integer   :: io=0
  integer   :: Ncols, Ncols2, Ncols3


  ! (id, mass, radius, luminosity, stellar type)
  INTEGER, DIMENSION(5)   :: col_idx1, col_idx2, col_idx3

  INTEGER                 :: z
  INTEGER                 :: filter_n
  REAL(SP), DIMENSION(nz) :: testz=-99.
  REAL(SP), allocatable   :: star_info(:)

  ! Read inputs from the python wrapper
  CALL GETARG(1,proj)                   
  CALL GETARG(2,abs_mags)
  CALL GETARG(3,comp_abs_mags)
  CALL GETARG(4,metallicity_s)
  CALL GETARG(5,velocity_s)
  CALL GETARG(6,col_string)
  CALL GETARG(7,skiprow_s)
  CALL GETARG(8,ncols_s)
  CALL GETARG(9,proj2)
  CALL GETARG(10,col_string2)
  CALL GETARG(11,ncols_s2)      ! =0 if no binary file exists
  CALL GETARG(12,proj3)
  CALL GETARG(13,col_string3)
  CALL GETARG(14,ncols_s3)      ! =0 if no merger file exists


  ! parse comma-separated string into integers
  read (col_string,*) col_idx1
  read (skiprow_s,*) skiprow
  read (ncols_s,*) Ncols
  read (metallicity_s,*) metallicity
  read (velocity_s,*) velocity
  read (ncols_s2,*) Ncols2
  read (ncols_s3,*) Ncols3
  
  allocate(star_info(Ncols))
  col_idx1 = col_idx1 + 1       ! python is 0-based, shift indices by 1 for F90
  

IF (Ncols2 /= 0) THEN
  read (col_string2,*) col_idx2
  col_idx2 = col_idx2 + 1     
END IF

IF (Ncols3 /= 0) THEN
  read (col_string3,*) col_idx3
  col_idx3 = col_idx3 + 1     
END IF

  phase     = 0
  ffco      = 0.0
  lmdot     = 0.0
  wght      = 1.0
  comp_spec = 0.0

! Setup the spectra libraries
  WRITE(*,*) 'Setup the spectra libraries, please wait, it will take a while..'
  CALL SPS_SETUP(-1)
  WRITE(*,*)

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

IF (Ncols2 /= 0) OPEN(13,FILE=trim(adjustl(proj2)))
IF (Ncols3 /= 0) OPEN(14,FILE=trim(adjustl(proj3)))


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

CALL PROCESS_STARS(12, col_idx1, Ncols, velocity, pset, mags_comp, nrun, nco, &
                    cum_mags, comp_spec, skiprow, 1, 40, phase, ffco, lmdot, wght)

IF (Ncols2 /= 0) THEN   ! binary star if available
    CALL PROCESS_STARS(13, col_idx2, Ncols2, velocity, pset, mags_comp, nrun, &
                        nco, cum_mags, comp_spec, skiprow, 2, 40, phase, ffco, lmdot, wght)
END IF

IF (Ncols3 /= 0) THEN   ! tertiary star if available
    CALL PROCESS_STARS(14, col_idx3, Ncols3, velocity, pset, mags_comp, nrun, &
                        nco, cum_mags, comp_spec, skiprow, 3, 40, phase, ffco, lmdot, wght)
END IF

DO i=1,nbands
  IF(mags_comp(i).EQ.1) THEN
    WRITE(41,'(1x,F7.3)',advance='no') -2.5*LOG10(cum_mags(i))
  ENDIF
END DO

!WRITE(40,*)
!WRITE(41,*)

CLOSE(40)
CLOSE(41)
CLOSE(12)

IF (Ncols2 /= 0) CLOSE(13)
IF (Ncols3 /= 0) CLOSE(14)

WRITE(*,*) "Magnitude calculation ended"
WRITE(*,*) "Total number of star input: ",nrun
WRITE(*,*) "Total number of star calculated: ",nrun-nco

END PROGRAM OUTPUTMAG


!-----------------------------------!
!                                   !
!                                   !
!                                   !
!-----------------------------------!
