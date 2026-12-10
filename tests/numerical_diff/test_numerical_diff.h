#include <math.h>
#include <string.h>

#include "atoms/affine.h"
#include "atoms/elementwise_full_dom.h"
#include "atoms/elementwise_restricted_dom.h"
#include "minunit.h"
#include "numerical_diff.h"
#include "test_helpers.h"

const char *test_restricted_affine_composition(void)
{
    const double u[] = {0.1, 0.2};
    const double w[] = {2.0, -0.5};
    const struct
    {
        expr *(*construct)(expr *);
        double expected[2];
        const char *name;
    } cases[] = {
        {new_log, {log(0.3), log(0.6)}, "log(Ax)"},
        {new_entr, {-0.3 * log(0.3), -0.6 * log(0.6)}, "entr(Ax)"},
        {new_atanh, {atanh(0.3), atanh(0.6)}, "atanh(Ax)"},
        {new_tan, {tan(0.3), tan(0.6)}, "tan(Ax)"},
    };
    CSR_matrix *A = new_CSR_matrix(2, 2, 3);
    const int p[] = {0, 2, 3}, i[] = {0, 1, 1};
    const double a[] = {1, 1, 3};
    memcpy(A->p, p, sizeof(p));
    memcpy(A->i, i, sizeof(i));
    memcpy(A->x, a, sizeof(a));

    for (size_t k = 0; k < sizeof(cases) / sizeof(cases[0]); k++)
    {
        expr *x = new_variable(2, 1, 0, 2);
        expr *node = cases[k].construct(new_left_matmul(NULL, x, A));
        mu_assert(cases[k].name, node != NULL);
        node->forward(node, u);
        mu_assert(cases[k].name,
                  cmp_double_array(node->value, cases[k].expected, 2));
        mu_assert(cases[k].name,
                  check_jacobian_num(node, u, NUMERICAL_DIFF_DEFAULT_H));
        mu_assert(cases[k].name,
                  check_wsum_hess(node, u, w, NUMERICAL_DIFF_DEFAULT_H));
        free_expr(node);
    }
    free_CSR_matrix(A);
    return 0;
}

const char *test_log_exp_composition(void)
{
    const double u[] = {-0.4, 0.7}, w[] = {2.0, -0.5};
    const double ones[] = {1, 1}, zeros[] = {0, 0};
    const int p[] = {0, 1, 2}, i[] = {0, 1};
    expr *node = new_log(new_exp(new_variable(2, 1, 0, 2)));
    mu_assert("log(exp(x)) should construct", node != NULL);
    node->forward(node, u);
    jacobian_init(node);
    wsum_hess_init(node);
    eval_jacobian(node);
    eval_wsum_hess(node, w);
    mu_assert("log(exp(x)) Jacobian should be identity",
              cmp_sparsity(node->jacobian, p, i, 2, 2) &&
                  cmp_values(node->jacobian, ones, 2));
    mu_assert("log(exp(x)) Hessian terms should cancel",
              cmp_values(node->wsum_hess, zeros, 2));
    free_expr(node);
    return 0;
}

const char *test_check_jacobian_composite_exp(void)
{
    double u_vals[6] = {0, 0, 1, 2, 3, 0};

    CSR_matrix *A = new_CSR_matrix(2, 3, 6); /* local columns of u */
    double Ax[6] = {3, 2, 1, 2, 1, 1};
    int Ai[6] = {0, 1, 2, 0, 1, 2};
    int Ap[3] = {0, 3, 6};
    memcpy(A->x, Ax, 6 * sizeof(double));
    memcpy(A->i, Ai, 6 * sizeof(int));
    memcpy(A->p, Ap, 3 * sizeof(int));

    expr *u = new_variable(3, 1, 2, 6);
    expr *Au = new_left_matmul(NULL, u, A);
    expr *exp_node = new_exp(Au);

    mu_assert("check_jacobian failed",
              check_jacobian_num(exp_node, u_vals, NUMERICAL_DIFF_DEFAULT_H));

    free_expr(exp_node);
    free_CSR_matrix(A);
    return 0;
}

const char *test_check_wsum_hess_exp_composite(void)
{
    double u_vals[5] = {1, 2, 3, 4, 5};
    double w[3] = {-1, -2, -3};
    double Ax[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    int Ai[] = {0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4};
    int Ap[] = {0, 5, 10, 15};
    CSR_matrix *A_csr = new_CSR_matrix(3, 5, 15);
    memcpy(A_csr->x, Ax, 15 * sizeof(double));
    memcpy(A_csr->i, Ai, 15 * sizeof(int));
    memcpy(A_csr->p, Ap, 4 * sizeof(int));

    expr *x = new_variable(5, 1, 0, 5);
    expr *Ax_node = new_left_matmul(NULL, x, A_csr);
    expr *exp_node = new_exp(Ax_node);

    mu_assert("check_wsum_hess failed",
              check_wsum_hess(exp_node, u_vals, w, NUMERICAL_DIFF_DEFAULT_H));

    free_expr(exp_node);
    free_CSR_matrix(A_csr);
    return 0;
}
