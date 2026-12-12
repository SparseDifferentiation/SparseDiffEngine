#ifndef TEST_PROBLEM_H
#define TEST_PROBLEM_H

#include <math.h>
#include <stdio.h>

#include "atoms/affine.h"
#include "atoms/elementwise_full_dom.h"
#include "atoms/elementwise_restricted_dom.h"
#include "expr.h"
#include "minunit.h"
#include "problem.h"
#include "test_helpers.h"

/*
 * Test problem: minimize sum(log(x))
 *               subject to x >= 1 (as x - 1 >= 0)
 *
 * With x of size 3, n_vars = 3
 */
const char *test_problem_new_free(void)
{
    /* Create expressions */
    expr *x = new_variable(3, 1, 0, 3);
    expr *log_x = new_log(x);
    expr *objective = new_sum(log_x, -1);

    /* Create constraint: x - 1 (represented as just x for simplicity) */
    expr *x_constraint = new_variable(3, 1, 0, 3);

    expr *constraints[1] = {x_constraint};

    /* Create problem */
    problem *prob = new_problem(objective, constraints, 1, true, false);

    mu_assert("new_problem failed", prob != NULL);
    mu_assert("n_vars wrong", prob->n_vars == 3);
    mu_assert("n_constraints wrong", prob->n_constraints == 1);
    mu_assert("total_constraint_size wrong", prob->total_constraint_size == 3);

    /* Free problem (recursively frees expressions) */
    free_problem(prob);

    return 0;
}

/*
 * Test problem_objective_forward: minimize sum(log(x))
 *                       subject to x (as constraint)
 */
const char *test_problem_objective_forward(void)
{
    expr *x = new_variable(3, 1, 0, 3);
    expr *log_x = new_log(x);
    expr *objective = new_sum(log_x, -1);

    expr *x_constraint = new_variable(3, 1, 0, 3);
    expr *constraints[1] = {x_constraint};

    problem *prob = new_problem(objective, constraints, 1, true, false);

    double u[3] = {1.0, 2.0, 3.0};
    problem_init_derivatives(prob);

    double obj_val = problem_objective_forward(prob, u);

    /* Expected: sum(log([1, 2, 3])) = 0 + log(2) + log(3) */
    double expected_obj = log(1.0) + log(2.0) + log(3.0);
    mu_assert("objective value wrong", fabs(obj_val - expected_obj) < 1e-10);

    /* Now evaluate constraints separately */
    problem_constraint_forward(prob, u);

    /* Constraint values should be [1, 2, 3] */
    double expected_constraints[3] = {1.0, 2.0, 3.0};
    mu_assert("constraint values wrong",
              cmp_double_array(prob->constraint_values, expected_constraints, 3));

    free_problem(prob);

    return 0;
}

/*
 * Test problem_constraint_forward: evaluate constraints only
 *   Constraint 1: log(x) -> [log(2), log(4)]
 *   Constraint 2: exp(x) -> [exp(2), exp(4)]
 */
const char *test_problem_constraint_forward(void)
{
    int n_vars = 2;

    /* Shared variable */
    expr *x = new_variable(2, 1, 0, n_vars);

    /* Objective: sum(log(x)) */
    expr *log_obj = new_log(x);
    expr *objective = new_sum(log_obj, -1);

    /* Constraint 1: log(x) */
    expr *log_c1 = new_log(x);

    /* Constraint 2: exp(x) */
    expr *exp_c2 = new_exp(x);

    expr *constraints[2] = {log_c1, exp_c2};

    problem *prob = new_problem(objective, constraints, 2, true, false);

    double u[2] = {2.0, 4.0};
    problem_init_derivatives(prob);

    problem_constraint_forward(prob, u);

    /* Check constraint values: [log(2), log(4), exp(2), exp(4)] */
    double expected_constraints[4] = {log(2.0), log(4.0), exp(2.0), exp(4.0)};
    mu_assert("constraint values wrong",
              cmp_double_array(prob->constraint_values, expected_constraints, 4));

    free_problem(prob);

    return 0;
}

/*
 * Test problem_gradient: gradient of sum(log(x)) = [1/x1, 1/x2, 1/x3]
 */
const char *test_problem_gradient(void)
{
    expr *x = new_variable(3, 1, 0, 3);
    expr *log_x = new_log(x);
    expr *objective = new_sum(log_x, -1);

    problem *prob = new_problem(objective, NULL, 0, true, false);

    double u[3] = {1.0, 2.0, 4.0};
    problem_init_derivatives(prob);

    problem_objective_forward(prob, u);
    problem_gradient(prob);

    /* Expected gradient: [1/1, 1/2, 1/4] = [1.0, 0.5, 0.25] */
    double expected_grad[3] = {1.0, 0.5, 0.25};
    mu_assert("gradient wrong",
              cmp_double_array(prob->gradient_values, expected_grad, 3));

    free_problem(prob);

    return 0;
}

/*
 * Test problem_jacobian: one constraint log(x)
 * Jacobian of log(x): diag([1/x1, 1/x2])
 */
const char *test_problem_jacobian(void)
{
    int n_vars = 2;

    /* Create separate expression trees */
    expr *x_obj = new_variable(2, 1, 0, n_vars);
    expr *log_obj = new_log(x_obj);
    expr *objective = new_sum(log_obj, -1);

    expr *x_c1 = new_variable(2, 1, 0, n_vars);
    expr *log_c1 = new_log(x_c1);

    expr *constraints[1] = {log_c1};

    problem *prob = new_problem(objective, constraints, 1, true, false);

    double u[2] = {2.0, 4.0};
    problem_init_derivatives(prob);

    problem_constraint_forward(prob, u);
    problem_jacobian(prob);

    CSR_matrix *jac = prob->jacobian;

    /* Check dimensions */
    mu_assert("jac rows wrong", jac->m == 2);
    mu_assert("jac cols wrong", jac->n == 2);

    /* Check row pointers: each row has 1 element */
    int expected_p[3] = {0, 1, 2};
    mu_assert("jac->p wrong", cmp_int_array(jac->p, expected_p, 3));

    /* Check column indices */
    int expected_i[2] = {0, 1};
    mu_assert("jac->i wrong", cmp_int_array(jac->i, expected_i, 2));

    /* Check values: [1/2, 1/4] */
    double expected_x[2] = {0.5, 0.25};
    mu_assert("jac->x wrong", cmp_double_array(jac->x, expected_x, 2));

    free_problem(prob);

    return 0;
}

/*
 * Test problem_jacobian with multiple constraints and SHARED variable:
 *   Constraint 1: log(x) -> Jacobian diag([1/x1, 1/x2])
 *   Constraint 2: exp(x) -> Jacobian diag([exp(x1), exp(x2)])
 *
 * Stacked jacobian (4x2):
 *   [ 1/x1    0    ]
 *   [  0    1/x2   ]
 *   [exp(x1)  0    ]
 *   [  0    exp(x2)]
 *
 * Note: All expressions share the same variable node x, testing that
 * free_problem correctly handles shared nodes without double-free.
 */
const char *test_problem_jacobian_multi(void)
{
    int n_vars = 2;

    /* Single shared variable used across all expressions */
    expr *x = new_variable(2, 1, 0, n_vars);

    /* Objective: sum(log(x)) */
    expr *log_obj = new_log(x);
    expr *objective = new_sum(log_obj, -1);

    /* Constraint 1: log(x) - shares x */
    expr *log_c1 = new_log(x);

    /* Constraint 2: exp(x) - shares x */
    expr *exp_c2 = new_exp(x);

    expr *constraints[2] = {log_c1, exp_c2};

    problem *prob = new_problem(objective, constraints, 2, true, false);

    double u[2] = {2.0, 4.0};
    problem_init_derivatives(prob);

    problem_constraint_forward(prob, u);
    problem_jacobian(prob);

    CSR_matrix *jac = prob->jacobian;

    /* Check dimensions: 4 rows (2 + 2), 2 cols */
    mu_assert("jac rows wrong", jac->m == 4);
    mu_assert("jac cols wrong", jac->n == 2);
    mu_assert("jac nnz wrong", jac->nnz == 4);

    /* Check row pointers: each row has 1 element */
    int expected_p[5] = {0, 1, 2, 3, 4};
    mu_assert("jac->p wrong", cmp_int_array(jac->p, expected_p, 5));

    /* Check column indices: diagonal pattern */
    int expected_i[4] = {0, 1, 0, 1};
    mu_assert("jac->i wrong", cmp_int_array(jac->i, expected_i, 4));

    /* Check values:
     * Row 0: 1/2 = 0.5
     * Row 1: 1/4 = 0.25
     * Row 2: exp(2) ≈ 7.389
     * Row 3: exp(4) ≈ 54.598
     */
    double expected_x[4] = {0.5, 0.25, exp(2.0), exp(4.0)};
    mu_assert("jac->x wrong", cmp_double_array(jac->x, expected_x, 4));

    free_problem(prob);

    return 0;
}

/*
 * Test problem_hessian: Lagrange Hessian of:
 *   Objective: sum(log(x)) where x is 3x1
 *   Constraint 1: exp(x)
 *   Constraint 2: sin(x)
 *
 * Evaluate at x = [1, 2, 3] with w = [1, 2, 3, 4, 5, 6], w_obj = 2
 *
 * Lagrange function:
 *   L = 2*sum(log(x)) + w[0:3]^T exp(x) + w[3:6]^T sin(x)
 *
 * Hessian at x = [1, 2, 3]:
 *   H_obj = diag([-1/1^2, -1/2^2, -1/3^2]) = diag([-1, -0.25, -0.111111])
 *   H_c1 = diag([exp(1), exp(2), exp(3)]) (element i has weight w[i])
 *   H_c2 = diag([-sin(1), -sin(2), -sin(3)]) (element i has weight w[i+3])
 *
 * Lagrange Hessian diagonal elements:
 *   H[0,0] = 2*(-1) + 1*exp(1) + 4*(-sin(1))
 *   H[1,1] = 2*(-0.25) + 2*exp(2) + 5*(-sin(2))
 *   H[2,2] = 2*(-0.111111) + 3*exp(3) + 6*(-sin(3))
 */
const char *test_problem_hessian(void)
{
    int n_vars = 3;

    /* Shared variable */
    expr *x = new_variable(3, 1, 0, n_vars);

    /* Objective: sum(log(x)) */
    expr *log_obj = new_log(x);
    expr *objective = new_sum(log_obj, -1);

    /* Constraint 1: exp(x) */
    expr *exp_c1 = new_exp(x);

    /* Constraint 2: sin(x) */
    expr *sin_c2 = new_sin(x);

    expr *constraints[2] = {exp_c1, sin_c2};

    problem *prob = new_problem(objective, constraints, 2, true, false);

    double u[3] = {1.0, 2.0, 3.0};
    problem_init_derivatives(prob);

    /* Forward pass */
    problem_objective_forward(prob, u);
    problem_constraint_forward(prob, u);

    /* Evaluate Lagrange Hessian */
    double w[6] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    double w_obj = 2.0;
    problem_hessian(prob, w_obj, w);

    CSR_matrix *H = prob->lagrange_hessian;

    /* Check dimensions: 3x3 symmetric */
    mu_assert("H rows wrong", H->m == 3);
    mu_assert("H cols wrong", H->n == 3);

    /* Compute expected diagonal values */
    double expected_H00 = 2.0 * (-1.0) + 1.0 * exp(1.0) + 4.0 * (-sin(1.0));
    double expected_H11 = 2.0 * (-0.25) + 2.0 * exp(2.0) + 5.0 * (-sin(2.0));
    double expected_H22 = 2.0 * (-1.0 / 9.0) + 3.0 * exp(3.0) + 6.0 * (-sin(3.0));

    /* Since Hessian is diagonal, check the diagonal entries
     * Row pointers should be [0, 1, 2, 3] */
    int expected_p[4] = {0, 1, 2, 3};
    int expected_i[3] = {0, 1, 2};
    double expected_x[3] = {expected_H00, expected_H11, expected_H22};
    mu_assert("H->p wrong", cmp_int_array(H->p, expected_p, 4));
    mu_assert("H->i wrong", cmp_int_array(H->i, expected_i, 3));
    mu_assert("H->x wrong", cmp_double_array(H->x, expected_x, 3));

    free_problem(prob);

    return 0;
}

/* Constraints c1 = log(x) and c2 = exp(log(x)) share the node log(x), so
 * evaluating c2's hessian re-evaluates log(x) with c2's weights. The
 * Lagrange hessian must still use c1's values for c1:
 *   L = sum(x) + w[0:3]^T log(x) + w[3:6]^T exp(log(x)),
 *   H = diag(-w[i] / x[i]^2), since exp(log(x)) = x has a zero hessian.
 * Summing after all evaluations would give diag(-w[3+i] / x[i]) instead.
 */
const char *test_problem_hessian_shared_subexpr(void)
{
    int n_vars = 3;
    expr *x = new_variable(3, 1, 0, n_vars);
    expr *objective = new_sum(x, -1);
    expr *log_x = new_log(x);
    expr *exp_log_x = new_exp(log_x);
    expr *constraints[2] = {log_x, exp_log_x};

    problem *prob = new_problem(objective, constraints, 2, false, false);
    problem_init_derivatives(prob);

    double u[3] = {1.0, 2.0, 3.0};
    problem_objective_forward(prob, u);
    problem_constraint_forward(prob, u);
    problem_jacobian(prob);

    double w[6] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    problem_hessian(prob, 1.0, w);

    CSR_matrix *H = prob->lagrange_hessian;
    int expected_p[4] = {0, 1, 2, 3};
    int expected_i[3] = {0, 1, 2};
    double expected_x[3] = {-1.0, -2.0 / 4.0, -3.0 / 9.0};
    mu_assert("H->p wrong", cmp_int_array(H->p, expected_p, 4));
    mu_assert("H->i wrong", cmp_int_array(H->i, expected_i, 3));
    mu_assert("H->x wrong", cmp_double_array(H->x, expected_x, 3));

    free_problem(prob);
    return 0;
}

/* Mirror the Python pipeline: build the user-reported sum(exp(A @ X.T))
   as a problem objective (no constraints), call problem_hessian, then
   read prob->lagrange_hessian. Uses the exact A and X values the user
   shared so the printed values can be compared directly against their
   Python output. */
const char *test_problem_hessian_sum_exp_left_matmul_dense_transpose(void)
{
    /* X = [[0.42, 0.65], [0.44, 0.89]] row-major → col-major vec(X) =
       [X[0,0], X[1,0], X[0,1], X[1,1]] = [0.42, 0.44, 0.65, 0.89]. */
    double u_vals[4] = {0.42, 0.44, 0.65, 0.89};
    /* A row-major: A[0,0]=0.55, A[0,1]=0.72, A[1,0]=0.6, A[1,1]=0.54. */
    double A[4] = {0.55, 0.72, 0.60, 0.54};

    expr *X = new_variable(2, 2, 0, 4);
    expr *XT = new_transpose(X);
    expr *AX = new_left_matmul_dense(NULL, XT, 2, 2, A);
    expr *exp_AX = new_exp(AX);
    expr *objective = new_sum(exp_AX, -1);

    problem *prob = new_problem(objective, NULL, 0, false, false);

    problem_init_derivatives(prob);
    problem_objective_forward(prob, u_vals);
    /* problem_gradient populates the objective's Jacobian (which the
       Hessian path then reads). Mirrors the IPOPT call order. */
    problem_gradient(prob);
    problem_hessian(prob, 1.0, NULL);

    /* Densify prob->lagrange_hessian to a 4x4 row-major buffer and
       print it for direct comparison with the user-reported Python
       output. */
    CSR_matrix *H = prob->lagrange_hessian;
    double dense[16] = {0};
    for (int r = 0; r < H->m; r++)
    {
        for (int kk = H->p[r]; kk < H->p[r + 1]; kk++)
        {
            dense[r * 4 + H->i[kk]] = H->x[kk];
        }
    }

    printf("\nproblem->lagrange_hessian (densified 4x4):\n");
    for (int r = 0; r < 4; r++)
    {
        printf("  [%9.6f %9.6f %9.6f %9.6f]\n", dense[r * 4 + 0], dense[r * 4 + 1],
               dense[r * 4 + 2], dense[r * 4 + 3]);
    }

    /* Hand-derived analytical Hessian (also matches the expression-level
       check_wsum_hess test). If this asserts pass, the C problem layer
       is correct end-to-end and the Python discrepancy is elsewhere. */
    double expected[16] = {1.266485, 0.0,      1.388789, 0.0,     0.0,      1.489358,
                           0.0,      1.639607, 1.388789, 0.0,     1.575812, 0.0,
                           0.0,      1.639607, 0.0,      1.867307};
    for (int k = 0; k < 16; k++)
    {
        if (fabs(dense[k] - expected[k]) >= 1e-5)
        {
            printf("  MISMATCH at flat index %d: got %.6f, expected %.6f\n", k,
                   dense[k], expected[k]);
        }
        mu_assert("lagrange_hessian mismatch (see printed log)",
                  fabs(dense[k] - expected[k]) < 1e-5);
    }

    free_problem(prob);
    return 0;
}

/* Regression: problem_jacobian must copy constraint values in CSR row order,
   not in the constraint Jacobian's native buffer order. A stacked_pd stores
   values block-major, which only coincides with row order when its blocks
   cover contiguous row ranges. Constraint T = transpose(A @ X) with A 2x3 and
   X a 3x2 variable: A @ X has a 2-block spd Jacobian (one block per column of
   X, rows {0,1} and {2,3}); the transpose gathers rows {0,2} into block 0 and
   {1,3} into block 1, so block-major order swaps rows 1 and 2. */
const char *test_problem_jacobian_spd_constraint_interleaved(void)
{
    double A[6] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};

    expr *X_obj = new_variable(3, 2, 0, 6);
    expr *objective = new_sum(X_obj, -1);

    expr *X = new_variable(3, 2, 0, 6);
    expr *L = new_left_matmul_dense(NULL, X, 2, 3, A);
    expr *T = new_transpose(L);
    expr *constraints[1] = {T};

    problem *prob = new_problem(objective, constraints, 1, false, false);
    problem_init_jacobian(prob);

    double u[6] = {0.1, 0.2, 0.3, -0.1, -0.2, -0.3};
    problem_constraint_forward(prob, u);
    problem_jacobian(prob);

    mu_assert("constraint Jacobian should be spd",
              T->jacobian->kind == MATRIX_STACKED_PD);

    /* T[r] = L[k(r)] with k = {0, 2, 1, 3}; L's Jacobian row (i, j) carries
       A[i, :] in the columns of X's j-th column (vars 3j .. 3j+2). */
    double expected[4][6] = {{1.0, 2.0, 3.0, 0.0, 0.0, 0.0},
                             {0.0, 0.0, 0.0, 1.0, 2.0, 3.0},
                             {4.0, 5.0, 6.0, 0.0, 0.0, 0.0},
                             {0.0, 0.0, 0.0, 4.0, 5.0, 6.0}};
    CSR_matrix *J = prob->jacobian;
    mu_assert("shape", J->m == 4 && J->n == 6 && J->nnz == 12);
    double dense[4][6] = {{0}};
    for (int r = 0; r < 4; r++)
    {
        for (int jj = J->p[r]; jj < J->p[r + 1]; jj++)
        {
            dense[r][J->i[jj]] += J->x[jj];
        }
    }
    for (int r = 0; r < 4; r++)
    {
        mu_assert("problem Jacobian row must match CSR row order",
                  cmp_double_array(dense[r], expected[r], 6));
    }

    free_problem(prob);
    return 0;
}

/* A sum over axis 1 of a 2-block spd child is itself a stacked_pd; used as a
   constraint it must reach the aggregated Jacobian in CSR row order. Output
   row r of sum(A @ X, axis=1) is [A[r, :], A[r, :]]. */
const char *test_problem_jacobian_spd_sum_constraint(void)
{
    double A[6] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};

    expr *X_obj = new_variable(3, 2, 0, 6);
    expr *objective = new_sum(X_obj, -1);

    expr *X = new_variable(3, 2, 0, 6);
    expr *L = new_left_matmul_dense(NULL, X, 2, 3, A);
    expr *S = new_sum(L, 1);
    expr *constraints[1] = {S};

    problem *prob = new_problem(objective, constraints, 1, false, false);
    problem_init_jacobian(prob);

    double u[6] = {0.1, 0.2, 0.3, -0.1, -0.2, -0.3};
    problem_constraint_forward(prob, u);
    problem_jacobian(prob);

    mu_assert("constraint Jacobian should be spd",
              S->jacobian->kind == MATRIX_STACKED_PD);

    double expected[2][6] = {{1.0, 2.0, 3.0, 1.0, 2.0, 3.0},
                             {4.0, 5.0, 6.0, 4.0, 5.0, 6.0}};
    CSR_matrix *J = prob->jacobian;
    mu_assert("shape", J->m == 2 && J->n == 6 && J->nnz == 12);
    double dense[2][6] = {{0}};
    for (int r = 0; r < 2; r++)
    {
        for (int jj = J->p[r]; jj < J->p[r + 1]; jj++)
        {
            dense[r][J->i[jj]] += J->x[jj];
        }
    }
    for (int r = 0; r < 2; r++)
    {
        mu_assert("problem Jacobian row of sum constraint",
                  cmp_double_array(dense[r], expected[r], 6));
    }

    free_problem(prob);
    return 0;
}

#endif /* TEST_PROBLEM_H */
