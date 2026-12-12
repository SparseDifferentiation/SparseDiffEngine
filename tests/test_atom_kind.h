#ifndef TEST_ATOM_KIND_H
#define TEST_ATOM_KIND_H

#include "atoms/affine.h"
#include "atoms/bivariate_full_dom.h"
#include "atoms/bivariate_restricted_dom.h"
#include "atoms/elementwise_full_dom.h"
#include "atoms/elementwise_restricted_dom.h"
#include "atoms/non_elementwise_full_dom.h"
#include "expr.h"
#include "minunit.h"
#include "sparsediff_linalg/CSR_matrix.h"

/* n_vars of every node below: x (3,1) at 0, y (3,1) at 3, s (1,1) at 6,
   X (2,2) at 7 */
#define AK_N 11
#define AK_X new_variable(3, 1, 0, AK_N)
#define AK_Y new_variable(3, 1, 3, AK_N)
#define AK_S new_variable(1, 1, 6, AK_N)
#define AK_MAT new_variable(2, 2, 7, AK_N)

/* builds the node, checks its kind and frees it */
#define AK_CHECK(build, expected)                                                   \
    do                                                                              \
    {                                                                               \
        expr *ak_node = (build);                                                    \
        mu_assert(#build " should be " #expected,                                   \
                  ak_node != NULL && ak_node->kind == expected);                    \
        free_expr(ak_node);                                                         \
    } while (0)

/* every constructor sets the kind of the node it returns */
const char *test_atom_kind(void)
{
    double vals[4] = {1.0, 2.0, 3.0, 4.0};
    int idx[2] = {0, 2};
    int active[4] = {0, 1, 2, 3};
    expr *args[2];

    /* affine */
    AK_CHECK(new_variable(3, 1, 0, AK_N), ATOM_VARIABLE);
    AK_CHECK(new_parameter(3, 1, PARAM_FIXED, AK_N, vals), ATOM_PARAMETER);
    AK_CHECK(new_add(AK_X, AK_Y), ATOM_ADD);
    AK_CHECK(new_neg(AK_X), ATOM_NEG);
    AK_CHECK(new_sum(AK_X, -1), ATOM_SUM);
    AK_CHECK(new_sum(AK_MAT, 0), ATOM_SUM);
    AK_CHECK(new_sum(AK_MAT, 1), ATOM_SUM);
    AK_CHECK(new_promote(AK_S, 2, 3), ATOM_PROMOTE);
    AK_CHECK(new_trace(AK_MAT), ATOM_TRACE);
    AK_CHECK(new_index(AK_X, 2, 1, idx, 2), ATOM_INDEX);
    AK_CHECK(new_reshape(AK_MAT, 4, 1), ATOM_RESHAPE);
    AK_CHECK(new_broadcast(AK_S, 3, 1), ATOM_BROADCAST);
    AK_CHECK(new_diag_vec(AK_X), ATOM_DIAG_VEC);
    AK_CHECK(new_transpose(AK_MAT), ATOM_TRANSPOSE);
    AK_CHECK(new_scalar_mult(new_parameter(1, 1, PARAM_FIXED, AK_N, vals), AK_X),
             ATOM_SCALAR_MULT);
    AK_CHECK(new_vector_mult(new_parameter(3, 1, PARAM_FIXED, AK_N, vals), AK_X),
             ATOM_VECTOR_MULT);
    AK_CHECK(new_convolve(new_parameter(2, 1, PARAM_FIXED, AK_N, vals), AK_X),
             ATOM_CONVOLVE);
    AK_CHECK(new_left_kron(new_parameter(2, 2, PARAM_FIXED, AK_N, vals), AK_MAT, 2,
                           2, 2, 2, active, 4),
             ATOM_KRON);
    AK_CHECK(new_right_kron(new_parameter(2, 2, PARAM_FIXED, AK_N, vals), AK_MAT, 2,
                            2, 2, 2, active, 4),
             ATOM_KRON);
    AK_CHECK(new_left_matmul_dense(NULL, AK_MAT, 2, 2, vals), ATOM_LEFT_MATMUL);
    args[0] = AK_X;
    args[1] = AK_Y;
    AK_CHECK(new_hstack(args, 2, AK_N), ATOM_HSTACK);

    CSR_matrix *A = new_CSR_matrix(2, 2, 2);
    A->p[0] = 0, A->p[1] = 1, A->p[2] = 2;
    A->i[0] = 0, A->i[1] = 1;
    A->x[0] = 1.0, A->x[1] = 2.0;
    AK_CHECK(new_left_matmul(NULL, AK_MAT, A), ATOM_LEFT_MATMUL);
    AK_CHECK(new_quad_form_sparse(new_variable(2, 1, 0, AK_N), A), ATOM_QUAD_FORM);
    free_CSR_matrix(A);

    /* constructors that build other atoms return those atoms */
    AK_CHECK(new_diag_mat(AK_MAT), ATOM_INDEX);
    AK_CHECK(new_upper_tri(AK_MAT), ATOM_INDEX);
    args[0] = AK_X;
    args[1] = AK_Y;
    AK_CHECK(new_vstack(args, 2, AK_N), ATOM_TRANSPOSE);
    AK_CHECK(new_right_matmul_dense(NULL, AK_MAT, 2, 2, vals), ATOM_TRANSPOSE);

    /* elementwise */
    AK_CHECK(new_exp(AK_X), ATOM_EXP);
    AK_CHECK(new_sin(AK_X), ATOM_SIN);
    AK_CHECK(new_cos(AK_X), ATOM_COS);
    AK_CHECK(new_atan(AK_X), ATOM_ATAN);
    AK_CHECK(new_sinh(AK_X), ATOM_SINH);
    AK_CHECK(new_tanh(AK_X), ATOM_TANH);
    AK_CHECK(new_asinh(AK_X), ATOM_ASINH);
    AK_CHECK(new_logistic(AK_X), ATOM_LOGISTIC);
    AK_CHECK(new_power(AK_X, 3.0), ATOM_POWER);
    AK_CHECK(new_xexp(AK_X), ATOM_XEXP);
    AK_CHECK(new_normal_cdf(AK_X), ATOM_NORMAL_CDF);
    AK_CHECK(new_log(AK_X), ATOM_LOG);
    AK_CHECK(new_entr(AK_X), ATOM_ENTR);
    AK_CHECK(new_atanh(AK_X), ATOM_ATANH);
    AK_CHECK(new_tan(AK_X), ATOM_TAN);

    /* bivariate */
    AK_CHECK(new_elementwise_mult(AK_X, AK_Y), ATOM_MULTIPLY);
    AK_CHECK(new_matmul(AK_MAT, new_variable(2, 1, 0, AK_N)), ATOM_MATMUL);
    AK_CHECK(new_matmul(AK_MAT, AK_MAT), ATOM_MATMUL);
    AK_CHECK(new_atan2(AK_X, AK_Y), ATOM_ATAN2);
    AK_CHECK(new_quad_over_lin(AK_X, AK_S), ATOM_QUAD_OVER_LIN);
    AK_CHECK(new_rel_entr_vector_args(AK_X, AK_Y), ATOM_REL_ENTR);
    AK_CHECK(new_rel_entr_first_arg_scalar(AK_S, AK_X), ATOM_REL_ENTR);
    AK_CHECK(new_rel_entr_second_arg_scalar(AK_X, AK_S), ATOM_REL_ENTR);

    /* other */
    AK_CHECK(new_prod(AK_X), ATOM_PROD);
    AK_CHECK(new_prod_axis_zero(AK_MAT), ATOM_PROD_AXIS_ZERO);
    AK_CHECK(new_prod_axis_one(AK_MAT), ATOM_PROD_AXIS_ONE);
    AK_CHECK(new_quad_form_dense(new_variable(2, 1, 0, AK_N), 2, vals, NULL),
             ATOM_QUAD_FORM);
    return 0;
}

#endif /* TEST_ATOM_KIND_H */
