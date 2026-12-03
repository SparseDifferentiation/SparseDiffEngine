#ifndef TEST_BINARY_SUMS_H
#define TEST_BINARY_SUMS_H

#include "issue47_models.h"
#include "minunit.h"
#include "numerical_diff.h"

const char *test_binary_sum_models(void)
{
    for (int model = SUM47_SQUARE; model <= SUM47_SPARSE; model++)
    {
        double *u, w = 1.0;
        expr *focus;
        expr *root = sum47_model(model, 5, 3, 3, &focus, &u);
        jacobian_init(root);
        wsum_hess_init(root);
        matrix_kind expected =
            model == SUM47_SPARSE ? MATRIX_SPARSE : MATRIX_PERMUTED_DENSE;
        mu_assert("binary model Jacobian kind", focus->jacobian->kind == expected);
        int nnz = model == SUM47_SPARSE ? 5 : focus->size * root->n_vars;
        mu_assert("binary model Jacobian nnz", focus->jacobian->nnz == nnz);
        if (model != SUM47_LOGIT && model != SUM47_SPARSE)
            mu_assert("binary model Hessian kind",
                      root->wsum_hess->kind == MATRIX_PERMUTED_DENSE);
        for (int round = 0; round < 2; round++)
        {
            mu_assert("binary model gradient",
                      check_jacobian_num(root, u, NUMERICAL_DIFF_DEFAULT_H));
            mu_assert("binary model Hessian",
                      check_wsum_hess(root, u, &w, NUMERICAL_DIFF_DEFAULT_H));
            for (int i = 0; i < root->n_vars; i++) u[i] += 0.03;
        }
        free_expr(root);
        free(u);
    }
    return NULL;
}

const char *test_binary_sum_matmul_composition(void)
{
    double a[4] = {1, 2, -1, 3}, b[4] = {2, -1, 3, 1};
    double u[2] = {0.2, 0.3}, w = 1;
    expr *x = new_variable(2, 1, 0, 2);
    expr *left = new_left_matmul_dense(NULL, x, 2, 2, a);
    expr *right = new_left_matmul_dense(NULL, x, 2, 2, b);
    expr *root = new_matmul(new_transpose(left), right);
    mu_assert("composed matmul gradient",
              check_jacobian_num(root, u, NUMERICAL_DIFF_DEFAULT_H));
    mu_assert("composed matmul binary Jacobian kind",
              root->jacobian->kind == MATRIX_PERMUTED_DENSE &&
                  root->jacobian->nnz == 2);
    mu_assert("composed matmul Hessian",
              check_wsum_hess(root, u, &w, NUMERICAL_DIFF_DEFAULT_H));
    free_expr(root);
    return NULL;
}

#endif
