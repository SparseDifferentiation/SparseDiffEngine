/*
 * Copyright 2026 Daniel Cederberg and William Zhang
 *
 * This file is part of the SparseDiffEngine project.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef PROBLEM_H
#define PROBLEM_H

#include "Timer.h"
#include "expr.h"
#include "sparsediff_linalg/COO_matrix.h"
#include "sparsediff_linalg/CSR_matrix.h"
#include <stdbool.h>

typedef struct
{
    double time_vectorize; /* re-vectorization pass in new_problem */
    double time_init_derivatives;
    double time_eval_jacobian;
    double time_eval_gradient;
    double time_eval_hessian;
    double time_forward_obj;
    double time_forward_constraints;

    int nnz_affine;
    int nnz_nonlinear; /* jacobian of nonlinear constraints */
    int nnz_hessian;
    int n_vars;
    int total_constraint_size;
    /* Size of the expression graph under the objective and the constraints,
       before and after the vectorization pass. Both are 0 if new_problem was
       called with vectorize off: the graph is then not counted. */
    int n_nodes;
    int n_nodes_vectorized;
    size_t memory_bytes;
} Diff_engine_stats;

typedef struct problem
{
    expr *objective;
    expr **constraints;
    int n_constraints;
    int n_vars;
    int total_constraint_size;

    /* parameter support */
    expr **param_nodes;
    int n_param_nodes;
    int total_parameter_size;

    /* allocated by new_problem */
    double *constraint_values;
    double *gradient_values;

    /* allocated by problem_init_derivatives */
    CSR_matrix *jacobian; /* CSR view of jac_stack; do not free */
    matrix *jac_stack;    /* vertical stack of the constraint jacobians */
    matrix **jac_ops;     /* the constraints' jacobians: jac_stack's operands */
    CSR_matrix *lagrange_hessian; /* CSR view of hess_sum; do not free */
    matrix *hess_sum;             /* sum of all wsum_hess */
    COO_matrix *jacobian_coo;
    COO_matrix *lagrange_hessian_coo; /* lower triangular part stored in COO */

    /* statistics for performance measurement */
    Diff_engine_stats stats;
    bool verbose;
} problem;

/* Retains objective and constraints (shared ownership with caller). With
   vectorize set, the roots are first re-vectorized (vectorize.h): the problem
   then holds the roots the pass returns, which need not be the ones passed
   in. */
problem *new_problem(expr *objective, expr **constraints, int n_constraints,
                     bool verbose, bool vectorize);
void problem_init_jacobian(problem *prob);
void problem_init_hessian(problem *prob);
void problem_init_derivatives(problem *prob);
void problem_init_jacobian_coo(problem *prob);
void problem_init_hessian_coo_lower_triangular(problem *prob);
void free_problem(problem *prob);

void problem_register_params(problem *prob, expr **param_nodes, int n_param_nodes);
void problem_update_params(problem *prob, const double *theta);

double problem_objective_forward(problem *prob, const double *u);
void problem_constraint_forward(problem *prob, const double *u);
void problem_gradient(problem *prob);
void problem_jacobian(problem *prob);
void problem_hessian(problem *prob, double obj_w, const double *w);

#endif
