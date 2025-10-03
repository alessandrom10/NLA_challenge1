/**
 * task 8. solving equation with LIS
 * 
 * some code copied from test1.c from lis library, and also from NLA labs
 * 
 * Compilation and running:
 * 	   apptainer shell <apptainer container>
 *     source /u/sw/etc/bash.bashrc
 * 	   module load gcc-glibc
 *     module load lis
 *     cd <path to here>/Source
 * 
 *     mpicc -DUSE_MPI -I${mkLisInc} -L${mkLisLib} -llis task8.c -o task8
 *     mpirun -n 4 ./task8
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "lis.h"

LIS_INT main(int argc, char* argv[])
{
    char A2_filename[] = "../Matrices/A2.mtx";
    char w_filename[] = "../Matrices/w.mtx";
    char solution_filename[] = "../Matrices/task8_sol.txt";
    char residual_history_filename[] = "../Matrices/task8_res_history.txt";

	LIS_Comm comm;
	LIS_MATRIX A0,A;
	LIS_VECTOR x,b,u;
	LIS_SOLVER solver;
	int nprocs,my_rank;
	LIS_INT nsol,rhs,len;
	LIS_INT	err,iter,iter_double,iter_quad;
	double time,itime,ptime,p_c_time,p_i_time;
	LIS_REAL resid;
	char solvername[128];

	LIS_DEBUG_FUNC_IN;

	lis_initialize(&argc, &argv);

	comm = LIS_COMM_WORLD;

	#ifdef USE_MPI
		MPI_Comm_size(comm,&nprocs);
		MPI_Comm_rank(comm,&my_rank);
	#else
		nprocs  = 1;
		my_rank = 0;
	#endif

	lis_printf(comm,"\n");
	lis_printf(comm,"number of processes = %d\n",nprocs);

#ifdef _OPENMP
	lis_printf(comm,"max number of threads = %d\n",omp_get_num_procs());
	lis_printf(comm,"number of threads = %d\n",omp_get_max_threads());
#endif

	/* read matrix and vectors from file */
	err = lis_matrix_create(comm,&A); CHKERR(err);
	err = lis_vector_create(comm,&b); CHKERR(err);
	err = lis_vector_create(comm,&x); CHKERR(err);
	err = lis_input(A,b,x,A2_filename);
	/*
	lis_output_matrix(A,LIS_FMT_MM,"matrix.out");
	lis_output_vector(b,LIS_FMT_MM,"vector.out");
	*/
	CHKERR(err);

	err = lis_matrix_duplicate(A,&A0);
	CHKERR(err);
	lis_matrix_set_type(A0,LIS_MATRIX_CSR);
	err = lis_matrix_convert(A,A0);
	CHKERR(err);
	lis_matrix_destroy(A);
	A = A0;

	err = lis_vector_duplicate(A,&u);
	CHKERR(err);
    lis_vector_destroy(b);
    err = lis_vector_create(comm,&b); CHKERR(err);		
    lis_input_vector(b,w_filename);

	if( lis_vector_is_null(x) )
	{
		lis_vector_destroy(x);
		err = lis_vector_duplicate(A,&x);
		CHKERR(err);
	}

	err = lis_solver_create(&solver); CHKERR(err);
	// NOTE: using Gauss-Seidel, as the matrix A2 is strictly diagonally dominant by rows
	// (this is based on the construction of A2)
	// So we are guaranteed that Gauss-Seidel converges
	lis_solver_set_option("-print mem -maxiter 10000 -tol 1.0e-14 -i gs",solver);
	// NOTE: Also possible to use BiCGSTAB with ILU preconditioner (also gives good results)
	// lis_solver_set_option("-print mem -maxiter 10000 -tol 1.0e-14 -i bicgstab -p ilu",solver);
	err = lis_solver_set_optionC(solver);
	CHKERR(err);	

	err = lis_solve(A,b,x,solver); 

	CHKERR(err);
	lis_solver_get_iterex(solver,&iter,&iter_double,&iter_quad);
	lis_solver_get_timeex(solver,&time,&itime,&ptime,&p_c_time,&p_i_time);
	lis_solver_get_residualnorm(solver,&resid);
	lis_solver_get_solver(solver,&nsol);
	lis_solver_get_solvername(nsol,solvername);
	

	/* write results */
	lis_printf(comm,"%s: number of iterations = %D\n",solvername,iter);
#ifndef _LONG__DOUBLE
	lis_printf(comm,"%s:   double             = %D\n",solvername,iter_double);
	lis_printf(comm,"%s:   quad               = %D\n",solvername,iter_quad);		
#endif
	lis_printf(comm,"%s: elapsed time         = %e sec.\n",solvername,time);
	lis_printf(comm,"%s:   preconditioner     = %e sec.\n",solvername, ptime);
	lis_printf(comm,"%s:     matrix creation  = %e sec.\n",solvername, p_c_time);
	lis_printf(comm,"%s:   linear solver      = %e sec.\n",solvername, itime);
	lis_printf(comm,"%s: relative residual    = %e\n\n",solvername, (double)resid);

	/* write solution */
	lis_output_vector(x,LIS_FMT_MM,solution_filename);

	/* write residual history */
	lis_solver_output_rhistory(solver, residual_history_filename);

	lis_solver_destroy(solver);
	lis_vector_destroy(x);
	lis_vector_destroy(u);
	lis_vector_destroy(b);
	lis_matrix_destroy(A);

	lis_finalize();

	LIS_DEBUG_FUNC_OUT;

	return 0;
}
