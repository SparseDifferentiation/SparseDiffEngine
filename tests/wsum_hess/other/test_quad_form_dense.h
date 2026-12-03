#include "atoms/affine.h"
#include "atoms/elementwise_full_dom.h"
#include "atoms/non_elementwise_full_dom.h"
#include "expr.h"
#include "minunit.h"
#include "numerical_diff.h"
#include "test_helpers.h"
#include <math.h>
#include <string.h>

/* Dense path of quad_form: y = x' P x with a dense (permuted_dense) P.
 * x is 3x1 with global index 2, total variables = 5.
 * P = [1 2 0; 2 3 0; 0 0 4] (symmetric), x = [1, 2, 3].
 *   value    = x' P x = 57
 *   gradient = 2 P x = [10, 16, 24] on columns {2, 3, 4}
 *   Hessian  = 2 w P  (full dense block over rows/cols {2, 3, 4})
 */
const char *test_wsum_hess_quad_form_dense(void)
{
    double u_vals[5] = {0.0, 0.0, 1.0, 2.0, 3.0};
    double w = 2.0;

    /* row-major 3x3 dense P */
    double P[9] = {1.0, 2.0, 0.0, 2.0, 3.0, 0.0, 0.0, 0.0, 4.0};

    expr *x = new_variable(3, 1, 2, 5);
    expr *node = new_quad_form_dense(x, 3, P, NULL);

    jacobian_init(node);
    node->forward(node, u_vals);
    eval_jacobian(node);
    wsum_hess_init(node);
    eval_wsum_hess(node, &w);

    /* forward value */
    mu_assert("dense quad_form value fail", fabs(node->value[0] - 57.0) < 1e-9);

    /* gradient = 2 P x on columns {2,3,4} */
    double expected_grad[3] = {10.0, 16.0, 24.0};
    int expected_jp[2] = {0, 3};
    int expected_ji[3] = {2, 3, 4};
    mu_assert("dense quad_form jacobian vals fail",
              cmp_values(node->jacobian, expected_grad, 3));
    mu_assert("dense quad_form jacobian sparsity fail",
              cmp_sparsity(node->jacobian, expected_jp, expected_ji, 1, 3));

    /* Hessian = 2 w P = 4 P as a dense block over rows/cols {2,3,4} */
    mu_assert("dense quad_form hessian is not permuted_dense",
              node->wsum_hess->kind == MATRIX_PERMUTED_DENSE);
    int expected_hp[6] = {0, 0, 0, 3, 6, 9};
    int expected_hi[9] = {2, 3, 4, 2, 3, 4, 2, 3, 4};
    double expected_hx[9] = {4.0, 8.0, 0.0, 8.0, 12.0, 0.0, 0.0, 0.0, 16.0};
    mu_assert("dense quad_form hessian sparsity fail",
              cmp_sparsity(node->wsum_hess, expected_hp, expected_hi, 5, 9));
    mu_assert("dense quad_form hessian vals fail",
              cmp_values(node->wsum_hess, expected_hx, 9));

    free_expr(node);
    return 0;
}

/* Dense quad_form over an affine composition x = A u (term2 vanishes). */
const char *test_wsum_hess_quad_form_dense_affine(void)
{
    double u_vals[3] = {0.5, 1.0, 1.5};
    double w = 2.0;

    /* row-major 3x3 dense P */
    double P[9] = {1.0, 2.0, 0.0, 2.0, 3.0, 0.0, 0.0, 0.0, 4.0};
    /* row-major 3x3 A (square, so A u has size n) */
    double A[9] = {0.5, -1.0, 0.2, 0.3, 0.7, -0.4, -0.6, 0.1, 0.9};

    expr *x = new_variable(3, 1, 0, 3);
    expr *Ax = new_left_matmul_dense(NULL, x, 3, 3, A);
    expr *node = new_quad_form_dense(Ax, 3, P, NULL);

    mu_assert("dense quad_form affine composition wsum_hess failed",
              check_wsum_hess(node, u_vals, &w, NUMERICAL_DIFF_DEFAULT_H));

    free_expr(node);
    return 0;
}

/* Dense quad_form over a nonlinear composition x = exp(u) (nonzero term2). */
const char *test_wsum_hess_quad_form_dense_exp(void)
{
    double u_vals[3] = {0.5, 1.0, 1.5};
    double w = 3.0;

    /* row-major 3x3 dense P */
    double P[9] = {1.0, 2.0, 0.0, 2.0, 3.0, 0.0, 0.0, 0.0, 4.0};

    expr *x = new_variable(3, 1, 0, 3);
    expr *exp_x = new_exp(x);
    expr *node = new_quad_form_dense(exp_x, 3, P, NULL);

    mu_assert("dense quad_form nonlinear composition wsum_hess failed",
              check_wsum_hess(node, u_vals, &w, NUMERICAL_DIFF_DEFAULT_H));
    mu_assert("quad_form binary Hessian sum remains dense",
              node->wsum_hess->kind == MATRIX_PERMUTED_DENSE);

    free_expr(node);
    return 0;
}

/* Parametric dense quad_form over a nonlinear composition x = exp(u): exercises
 * the full term1 dispatcher chain (BA fill of Q J_f, plain-BTA fill, 2w scaling)
 * with Q values that change between evaluations. The refreshed Hessian must
 * match a freshly built engine holding the updated parameter, and both
 * parameter states are anchored against numerical differentiation. */
const char *test_wsum_hess_quad_form_dense_param_exp(void)
{
    double u_vals[3] = {0.5, 1.0, 1.5};
    double w = 2.0;

    double P1[9] = {1.0, 2.0, 0.0, 2.0, 3.0, 0.0, 0.0, 0.0, 4.0};
    double P2[9] = {2.0, 1.0, 0.0, 1.0, 4.0, 0.0, 0.0, 0.0, 5.0};

    /* engine 1: parameter starts at P1 */
    expr *param_P = new_parameter(3, 3, 0, 3, P1);
    expr *x = new_variable(3, 1, 0, 3);
    expr *exp_x = new_exp(x);
    expr *node = new_quad_form_dense(exp_x, 3, NULL, param_P);

    mu_assert("param+exp quad_form P1 wsum_hess failed",
              check_wsum_hess(node, u_vals, &w, NUMERICAL_DIFF_DEFAULT_H));

    /* update the parameter to P2 and re-evaluate through the refresh path */
    memcpy(param_P->value, P2, 9 * sizeof(double));
    expr_set_needs_refresh(node);
    node->forward(node, u_vals);
    eval_jacobian(node);
    eval_wsum_hess(node, &w);

    /* engine 2: fresh build with the parameter already at P2, numerically
       verified, as the oracle for the refreshed Hessian */
    expr *param_P2 = new_parameter(3, 3, 0, 3, P2);
    expr *x2 = new_variable(3, 1, 0, 3);
    expr *exp_x2 = new_exp(x2);
    expr *node2 = new_quad_form_dense(exp_x2, 3, NULL, param_P2);
    mu_assert("param+exp quad_form P2 wsum_hess failed",
              check_wsum_hess(node2, u_vals, &w, NUMERICAL_DIFF_DEFAULT_H));

    CSR_matrix *H_refreshed = node->wsum_hess->to_csr(node->wsum_hess);
    CSR_matrix *H_fresh = node2->wsum_hess->to_csr(node2->wsum_hess);
    mu_assert("refreshed hessian nnz fail", H_refreshed->nnz == H_fresh->nnz);
    mu_assert("refreshed hessian p fail",
              cmp_int_array(H_refreshed->p, H_fresh->p, node->n_vars + 1));
    mu_assert("refreshed hessian i fail",
              cmp_int_array(H_refreshed->i, H_fresh->i, H_fresh->nnz));
    mu_assert("refreshed hessian vals fail",
              cmp_double_array(H_refreshed->x, H_fresh->x, H_fresh->nnz));

    free_expr(node2);
    free_expr(node);
    return 0;
}

/* Parametric dense quad_form: P is supplied by a parameter and refreshed each
 * solve. Same setup as above; updating the parameter changes the values but not
 * the sparsity.
 *   P1 = [1 2 0; 2 3 0; 0 0 4]: value 57, grad [10,16,24], Hessian 4 P1.
 *   P2 = [2 1 0; 1 4 0; 0 0 5]: value 67, grad [8,18,30],  Hessian 4 P2.
 */
const char *test_wsum_hess_quad_form_dense_param(void)
{
    double u_vals[5] = {0.0, 0.0, 1.0, 2.0, 3.0};
    double w = 2.0;

    double P1[9] = {1.0, 2.0, 0.0, 2.0, 3.0, 0.0, 0.0, 0.0, 4.0};
    expr *param_P = new_parameter(3, 3, 0, 5, P1); /* param_id 0 = updatable */
    expr *x = new_variable(3, 1, 2, 5);
    expr *node = new_quad_form_dense(x, 3, NULL, param_P); /* P fed by parameter */

    jacobian_init(node);
    wsum_hess_init(node);
    node->forward(node, u_vals);
    eval_jacobian(node);
    eval_wsum_hess(node, &w);

    /* parameter P1: check values and sparsity */
    int expected_jp[2] = {0, 3};
    int expected_ji[3] = {2, 3, 4};
    int expected_hp[6] = {0, 0, 0, 3, 6, 9};
    int expected_hi[9] = {2, 3, 4, 2, 3, 4, 2, 3, 4};
    double grad1[3] = {10.0, 16.0, 24.0};
    double hess1[9] = {4.0, 8.0, 0.0, 8.0, 12.0, 0.0, 0.0, 0.0, 16.0};
    mu_assert("P1 value fail", fabs(node->value[0] - 57.0) < 1e-9);
    mu_assert("P1 grad vals fail", cmp_values(node->jacobian, grad1, 3));
    mu_assert("P1 grad sparsity fail",
              cmp_sparsity(node->jacobian, expected_jp, expected_ji, 1, 3));
    mu_assert("hessian not permuted_dense",
              node->wsum_hess->kind == MATRIX_PERMUTED_DENSE);
    mu_assert("P1 hessian vals fail", cmp_values(node->wsum_hess, hess1, 9));
    mu_assert("P1 hessian sparsity fail",
              cmp_sparsity(node->wsum_hess, expected_hp, expected_hi, 5, 9));

    /* update the parameter; the refresh recomputes only the values */
    double P2[9] = {2.0, 1.0, 0.0, 1.0, 4.0, 0.0, 0.0, 0.0, 5.0};
    memcpy(param_P->value, P2, 9 * sizeof(double));
    expr_set_needs_refresh(node);
    node->forward(node, u_vals);
    eval_jacobian(node);
    eval_wsum_hess(node, &w);

    /* parameter P2: only the values change, sparsity is unchanged */
    double grad2[3] = {8.0, 18.0, 30.0};
    double hess2[9] = {8.0, 4.0, 0.0, 4.0, 16.0, 0.0, 0.0, 0.0, 20.0};
    mu_assert("P2 value fail", fabs(node->value[0] - 67.0) < 1e-9);
    mu_assert("P2 grad vals fail", cmp_values(node->jacobian, grad2, 3));
    mu_assert("P2 hessian vals fail", cmp_values(node->wsum_hess, hess2, 9));

    free_expr(node);
    return 0;
}
