#ifndef TEST_BINARY_SUMS_H
#define TEST_BINARY_SUMS_H

#include "atoms/affine.h"
#include "atoms/bivariate_full_dom.h"
#include "atoms/elementwise_full_dom.h"
#include "minunit.h"
#include "numerical_diff.h"

/* A binary sum of two matrices that together fill a dense block must stay
   dense instead of falling back to a sparse matrix. */

/* sum(sqrt(1 + (A x + A y)^2)): the Jacobian of the add and the Hessian of
   the outer power are both binary sums with a dense result. */
const char *test_binary_sum_add_dense(void)
{
    double A[12] = {1, 2, -1, 3, 2, -1, 3, 1, -2, 1, 1, 2};
    double u[6] = {0.2, 0.3, -0.1, 0.4, 0.1, -0.2};
    double w = 1.0;
    double one = 1.0;

    expr *x = new_variable(3, 1, 0, 6);
    expr *y = new_variable(3, 1, 3, 6);
    expr *Ax = new_left_matmul_dense(NULL, x, 4, 3, A);
    expr *Ay = new_left_matmul_dense(NULL, y, 4, 3, A);
    expr *z = new_add(Ax, Ay);
    expr *shifted = new_add(new_power(z, 2.0),
                            new_promote(new_parameter(1, 1, -1, 6, &one), 4, 1));
    expr *root = new_sum(new_power(shifted, 0.5), -1);

    mu_assert("add dense jacobian check failed",
              check_jacobian_num(root, u, NUMERICAL_DIFF_DEFAULT_H));
    mu_assert("add dense wsum_hess check failed",
              check_wsum_hess(root, u, &w, NUMERICAL_DIFF_DEFAULT_H));
    mu_assert("add jacobian should be dense",
              z->jacobian->kind == MATRIX_PERMUTED_DENSE && z->jacobian->nnz == 24);
    mu_assert("elementwise wsum_hess should be dense",
              root->wsum_hess->kind == MATRIX_PERMUTED_DENSE &&
                  root->wsum_hess->nnz == 36);

    free_expr(root);
    return 0;
}

/* (A x) * (B x) elementwise: the Jacobian is a binary sum of two dense
   matrices. */
const char *test_binary_sum_multiply_dense(void)
{
    double A[12] = {1, 2, -1, 3, 2, -1, 3, 1, -2, 1, 1, 2};
    double B[12] = {2, -1, 3, 1, 1, 2, -1, 2, 1, 3, -2, 1};
    double u[3] = {0.2, 0.3, -0.1};
    double w[4] = {1.0, -0.5, 2.0, 0.3};

    expr *x = new_variable(3, 1, 0, 3);
    expr *Ax = new_left_matmul_dense(NULL, x, 4, 3, A);
    expr *Bx = new_left_matmul_dense(NULL, x, 4, 3, B);
    expr *root = new_elementwise_mult(Ax, Bx);

    mu_assert("multiply dense jacobian check failed",
              check_jacobian_num(root, u, NUMERICAL_DIFF_DEFAULT_H));
    mu_assert("multiply dense wsum_hess check failed",
              check_wsum_hess(root, u, w, NUMERICAL_DIFF_DEFAULT_H));
    mu_assert("multiply jacobian should be dense",
              root->jacobian->kind == MATRIX_PERMUTED_DENSE &&
                  root->jacobian->nnz == 12);

    free_expr(root);
    return 0;
}

/* (S x) * (T x) elementwise with one entry per row in S and T: the Jacobian
   is a binary sum that does not fill a dense block and must stay sparse. */
const char *test_binary_sum_multiply_sparse(void)
{
    double u[3] = {0.2, 0.3, -0.1};
    double w[4] = {1.0, -0.5, 2.0, 0.3};

    CSR_matrix *S = new_CSR_matrix(4, 3, 4);
    CSR_matrix *T = new_CSR_matrix(4, 3, 4);
    for (int i = 0; i < 4; i++)
    {
        S->p[i] = i;
        S->i[i] = i % 3;
        S->x[i] = 0.5 + i;
        T->p[i] = i;
        T->i[i] = (i + 1) % 3;
        T->x[i] = 2.0 - i;
    }
    S->p[4] = 4;
    T->p[4] = 4;

    expr *x = new_variable(3, 1, 0, 3);
    expr *Sx = new_left_matmul(NULL, x, S);
    expr *Tx = new_left_matmul(NULL, x, T);
    expr *root = new_elementwise_mult(Sx, Tx);
    free_CSR_matrix(S);
    free_CSR_matrix(T);

    mu_assert("multiply sparse jacobian check failed",
              check_jacobian_num(root, u, NUMERICAL_DIFF_DEFAULT_H));
    mu_assert("multiply sparse wsum_hess check failed",
              check_wsum_hess(root, u, w, NUMERICAL_DIFF_DEFAULT_H));
    mu_assert("multiply jacobian should stay sparse",
              root->jacobian->kind == MATRIX_SPARSE && root->jacobian->nnz == 8);

    free_expr(root);
    return 0;
}

/* (A x)^T (B x): the chain-rule Jacobian of matmul is a binary sum with a
   dense result. */
const char *test_binary_sum_matmul_dense(void)
{
    double A[4] = {1, 2, -1, 3};
    double B[4] = {2, -1, 3, 1};
    double u[2] = {0.2, 0.3};
    double w = 1.0;

    expr *x = new_variable(2, 1, 0, 2);
    expr *Ax = new_left_matmul_dense(NULL, x, 2, 2, A);
    expr *Bx = new_left_matmul_dense(NULL, x, 2, 2, B);
    expr *root = new_matmul(new_transpose(Ax), Bx);

    mu_assert("matmul dense jacobian check failed",
              check_jacobian_num(root, u, NUMERICAL_DIFF_DEFAULT_H));
    mu_assert("matmul dense wsum_hess check failed",
              check_wsum_hess(root, u, &w, NUMERICAL_DIFF_DEFAULT_H));
    mu_assert("matmul jacobian should be dense",
              root->jacobian->kind == MATRIX_PERMUTED_DENSE &&
                  root->jacobian->nnz == 2);

    free_expr(root);
    return 0;
}

#endif
