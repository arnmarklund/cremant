MODULE GET_STARS
    USE sps_vars
    USE sps_utils
    IMPLICIT NONE    

CONTAINS


  SUBROUTINE PROCESS_STARS(input_unit, col_idx, Ncols, velocity, pset, mags_comp, &
                            nrun, nco, cum_mags, comp_spec, skiprow, star_system, &
                            out_unit, phase, ffco, lmdot, wght)
    USE sps_vars; USE sps_utils
    IMPLICIT NONE

    ! Inputs
    REAL(SP), INTENT(IN)                    :: phase, ffco, lmdot, wght
    INTEGER, INTENT(IN)                     :: input_unit, out_unit
    INTEGER, INTENT(IN)                     :: skiprow
    INTEGER, INTENT(IN)                     :: Ncols
    INTEGER, INTENT(IN)                     :: star_system
    INTEGER, DIMENSION(5), INTENT(IN)       :: col_idx
    REAL(SP), DIMENSION(:), INTENT(INOUT)   :: cum_mags
    REAL(SP), DIMENSION(:), INTENT(INOUT)   :: comp_spec
    INTEGER, INTENT(INOUT)                  :: nrun, nco

    INTEGER, DIMENSION(nbands), INTENT(IN)  :: mags_comp
    REAL(SP), INTENT(IN)                    :: velocity
    TYPE(PARAMS), INTENT(IN)                :: pset

    ! Local variables
    INTEGER   :: i, j, io, id1, ik1, id2, ik2, id3, ik3
    REAL(SP)  :: sm1, rad1, slum1
    REAL(SP)  :: sm2, rad2, slum2
    REAL(SP)  :: sm3, rad3, slum3

    REAL(SP), ALLOCATABLE       :: star_info(:)

    ALLOCATE(star_info(Ncols))

    io = 0

    !--- Skip header rows if any ---
    DO i = 1, skiprow
        READ(input_unit, *)  ! read and discard
    END DO

    ! Main loop over stars in this file
    DO
      READ(input_unit,*,IOSTAT=io) star_info
      IF (io /= 0) EXIT
      nrun = nrun + 1

      ! Extract columns
      id1   = star_info(col_idx(1))
      sm1   = star_info(col_idx(2))
      rad1  = star_info(col_idx(3))
      slum1 = star_info(col_idx(4))
      ik1   = star_info(col_idx(5))
      
      IF (star_system > 1) THEN
        id2   = star_info(col_idx(1)+1)   ! secondary star offset by 1 index from primary
        sm2   = star_info(col_idx(2)+1)
        rad2  = star_info(col_idx(3)+1)
        slum2 = star_info(col_idx(4)+1)
        ik2   = star_info(col_idx(5)+1)

        WRITE(*,*) 'Binary system found'

      END IF

      IF (star_system > 2) THEN
        id3   = star_info(col_idx(1)+2)   ! tertiary star offset by 2 indices from primary
        sm3   = star_info(col_idx(2)+2)
        rad3  = star_info(col_idx(3)+2)
        slum3 = star_info(col_idx(4)+2)
        ik3   = star_info(col_idx(5)+2)

        WRITE(*,*) 'Tertiary system found'

      END IF

      CALL PROCESS_SINGLE_STAR(id1, sm1, rad1, slum1, ik1, velocity, pset, mags_comp,   &
                                cum_mags, comp_spec, nco, out_unit, phase, ffco, lmdot, &
                                wght)

      IF (star_system > 1) CALL PROCESS_SINGLE_STAR(id2, sm2, rad2, slum2, ik2, velocity,   &
                                                    pset, mags_comp, cum_mags, comp_spec,   &
                                                    nco, out_unit, phase, ffco, lmdot, wght)

      IF (star_system > 2) CALL PROCESS_SINGLE_STAR(id3, sm3, rad3, slum3, ik3, velocity,   &
                                                    pset, mags_comp, cum_mags, comp_spec,   &
                                                    nco, out_unit, phase, ffco, lmdot, wght)
    END DO
    
  END SUBROUTINE PROCESS_STARS


  SUBROUTINE PROCESS_SINGLE_STAR(id, sm, rad, slum, ik, velocity, pset, mags_comp, &
                                  cum_mags, comp_spec, nco, out_unit, phase, ffco, &
                                  lmdot, wght)  
    USE sps_vars; USE sps_utils
    IMPLICIT NONE

    ! --- Inputs ---
    REAL(SP), INTENT(IN)      :: phase, ffco, lmdot, wght
    INTEGER, INTENT(IN)       :: id, ik, out_unit
    REAL(SP), INTENT(IN)      :: sm, rad, slum, velocity
    TYPE(PARAMS), INTENT(IN)  :: pset

    ! --- InOut ---
    INTEGER, INTENT(INOUT)                      :: nco
    REAL(SP), DIMENSION(nbands), INTENT(INOUT)  :: cum_mags
    REAL(SP), DIMENSION(nspec), INTENT(INOUT)   :: comp_spec
    INTEGER, DIMENSION(nbands), INTENT(IN)      :: mags_comp

    ! --- Locals ---
    REAL(SP)                    :: logt, logl, logg, dz=0.0, zred=0.0
    REAL(SP), DIMENSION(nspec)  :: spec, tspec
    REAL(SP), DIMENSION(nbands) :: mags
    INTEGER                     :: i, j

    ! --- Constants ---
    REAL(SP)  :: sigma_SB = 5.67040E-5
    REAL(SP)  :: speedlight = 2.99792458E5 !km s-1


    spec  = 0.0
    tspec = 0.0
    mags  = 0.0

    ! --- Check if normal star ---
    IF (ik < 13) THEN
      ! Compute stellar parameters
      logt = -0.25*LOG10(4*mypi*sigma_SB) + 0.25*LOG10(slum*lsun) - 0.5*LOG10(rad*rsun)
      logl = LOG10(slum)
      logg = LOG10(gsig4pi) + LOG10(sm) - logl + 4.0*logt

      ! Spectrum
      CALL GETSPEC(pset, sm, logt, 10.0**logl, logg, phase, ffco, lmdot, wght, spec)
      tspec = spec

      ! Redshift if necessary
      IF (velocity > 0.0) THEN
        zred = velocity / speedlight
        DO j = 1, nspec
          tspec(j) = MAX(linterp(spec_lambda*(1+zred), spec, spec_lambda(j)), 0.0)
        END DO
      END IF

      ! Magnitudes
      CALL GETMAGS(dz, tspec, mags, mags_comp)

      ! Write output
      WRITE(out_unit,'(I8)',ADVANCE='NO') id
      DO i = 1, nbands
        IF (mags_comp(i) == 1) THEN
          WRITE(out_unit,'(1x,F7.3)',ADVANCE='NO') mags(i)
          cum_mags(i) = cum_mags(i) + 10.0**(-0.4*mags(i))
        END IF
      END DO
      WRITE(out_unit,*)

      ! Accumulate total system spectrum
      comp_spec = comp_spec + tspec

    ELSE
      ! BH or NS → write placeholder
      nco = nco + 1
      WRITE(out_unit,'(I8)',ADVANCE='NO') id
      DO i = 1, nbands
        IF (mags_comp(i) == 1) THEN
          WRITE(out_unit,'(1x,F7.1)',ADVANCE='NO') -999.9
        END IF
      END DO
      WRITE(out_unit,*)
    END IF

  END SUBROUTINE PROCESS_SINGLE_STAR

END MODULE GET_STARS