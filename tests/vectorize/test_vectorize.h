#ifndef TEST_VECTORIZE_H
#define TEST_VECTORIZE_H

#include "atoms/affine.h"
#include "atoms/bivariate_full_dom.h"
#include "atoms/elementwise_full_dom.h"
#include "atoms/elementwise_restricted_dom.h"
#include "atoms/non_elementwise_full_dom.h"
#include "expr.h"
#include "minunit.h"
#include "numerical_diff.h"
#include "problem.h"
#include "subexpr.h"
#include "test_helpers.h"
#include "vectorize.h"
#include <math.h>
#include <stdlib.h>

/* Tests of the re-vectorization pass (vectorize.h). The unrolled trees are
   built the way the Python frontend emits them: x[i] is a scalar index node,
   a Python float is a (1,1) fixed parameter, a - b is add(a, neg(b)) and a
   Python sum is a left-deep chain of binary adds. */

static expr *vt_idx(expr *x, int i)
{
    return new_index(x, 1, 1, &i, 1);
}

static expr *vt_cst(double v, int n_vars)
{
    return new_parameter(1, 1, PARAM_FIXED, n_vars, &v);
}

static expr *vt_chain(expr **terms, int n)
{
    expr *acc = terms[0];
    for (int i = 1; i < n; i++) acc = new_add(acc, terms[i]);
    return acc;
}

static void vt_fill_u(double *u, int n)
{
    for (int i = 0; i < n; i++) u[i] = 0.3 + 0.17 * i - 0.05 * i * i / (double) n;
}

/* Vectorize root, check that the result computes the same values as root at u
   and that its analytic Jacobian and Hessian match finite differences. Frees
   root; returns the vectorized tree (caller frees) or NULL on failure. */
static expr *vt_check(expr *root, const double *u, int *ok)
{
    *ok = 1;
    root->forward(root, u);
    int size = root->size;
    double *expected = (double *) malloc(size * sizeof(double));
    memcpy(expected, root->value, size * sizeof(double));

    expr *v = vectorize_expr(root);
    if (v != root) free_expr(root);

    v->forward(v, u);
    if (v->size != size || !cmp_double_array(v->value, expected, size)) *ok = 0;
    free(expected);
    if (!*ok) return v;

    double *w = (double *) malloc(size * sizeof(double));
    for (int i = 0; i < size; i++) w[i] = 1.0 + 0.1 * i;
    if (!check_jacobian_num(v, u, NUMERICAL_DIFF_DEFAULT_H)) *ok = 0;
    if (!check_wsum_hess(v, u, w, NUMERICAL_DIFF_DEFAULT_H)) *ok = 0;
    free(w);
    return v;
}

/* sum_i cos(x_i) -> sum(cos(x)) with the bare variable restored */
const char *test_vectorize_sum_cos_structure(void)
{
    int n = 6;
    expr *x = new_variable(n, 1, 0, n);
    expr *terms[6];
    for (int i = 0; i < n; i++) terms[i] = new_cos(vt_idx(x, i));
    expr *root = vt_chain(terms, n);

    expr *v = vectorize_expr(root);
    mu_assert("root should be replaced", v != root);
    free_expr(root);
    mu_assert("result is scalar", v->size == 1);
    mu_assert("result is a sum over an n-vector",
              v->left != NULL && v->left->size == n);
    mu_assert("cos over the bare variable", v->left->left == x);
    mu_assert("x kept alive by the new tree only", x->refcount == 1);
    free_expr(v);
    return 0;
}

const char *test_vectorize_sum_cos_numeric(void)
{
    int n = 7, ok;
    double u[7];
    vt_fill_u(u, n);
    expr *x = new_variable(n, 1, 0, n);
    expr *terms[7];
    for (int i = 0; i < n; i++) terms[i] = new_cos(vt_idx(x, i));
    expr *v = vt_check(vt_chain(terms, n), u, &ok);
    mu_assert("sum cos numeric", ok);
    free_expr(v);
    return 0;
}

/* sum_i (x_i - b_i)^2: constants merge, shapes (n,1) vs (1,n) are aligned */
const char *test_vectorize_least_squares(void)
{
    int n = 5, ok;
    double u[5];
    vt_fill_u(u, n);
    expr *x = new_variable(n, 1, 0, n);
    expr *terms[5];
    for (int i = 0; i < n; i++)
    {
        expr *diff = new_add(vt_idx(x, i), new_neg(vt_cst(0.5 * i, n)));
        terms[i] = new_power(diff, 2.0);
    }
    expr *v = vt_check(vt_chain(terms, n), u, &ok);
    mu_assert("least squares numeric", ok);
    mu_assert("power over a length-n vector", v->left->size == n);
    mu_assert("add over the bare variable", v->left->left->left == x);
    free_expr(v);
    return 0;
}

/* sum_i a_i exp(x_i): scalar mults by constants become one vector mult */
const char *test_vectorize_weighted_exp(void)
{
    int n = 5, ok;
    double u[5];
    vt_fill_u(u, n);
    expr *x = new_variable(n, 1, 0, n);
    expr *terms[5];
    for (int i = 0; i < n; i++)
    {
        terms[i] = new_scalar_mult(vt_cst(1.0 + i, n), new_exp(vt_idx(x, i)));
    }
    expr *v = vt_check(vt_chain(terms, n), u, &ok);
    mu_assert("weighted exp numeric", ok);
    mu_assert("one vector mult over exp(x)",
              v->left->size == n && v->left->left->left == x);
    free_expr(v);
    return 0;
}

/* sum_i x_i y_i -> multiply(x, y) on the bare-variable path */
const char *test_vectorize_dot_two_variables(void)
{
    int n = 4, ok;
    double u[8];
    vt_fill_u(u, 2 * n);
    expr *x = new_variable(n, 1, 0, 2 * n);
    expr *y = new_variable(n, 1, n, 2 * n);
    expr *terms[4];
    for (int i = 0; i < n; i++)
    {
        terms[i] = new_elementwise_mult(vt_idx(x, i), vt_idx(y, i));
    }
    expr *v = vt_check(vt_chain(terms, n), u, &ok);
    mu_assert("dot numeric", ok);
    mu_assert("multiply(x, y)", v->left->left == x && v->left->right == y);
    free_expr(v);
    return 0;
}

/* interleaved sum cos(x_i) + sum cos(y_j) with x and y of different lengths:
   the variables' shapes keep the two loops in separate buckets, one sum each */
const char *test_vectorize_separate_variables(void)
{
    int n = 3, m = 4, ok;
    double u[7];
    vt_fill_u(u, n + m);
    expr *x = new_variable(n, 1, 0, n + m);
    expr *y = new_variable(m, 1, n, n + m);
    expr *terms[7];
    int t = 0;
    for (int i = 0; i < m; i++)
    {
        if (i < n) terms[t++] = new_cos(vt_idx(x, i));
        terms[t++] = new_cos(vt_idx(y, i));
    }
    expr *v = vt_check(vt_chain(terms, t), u, &ok);
    mu_assert("separate variables numeric", ok);
    mu_assert("add of two sums",
              expr_is_add(v) && v->left->size == 1 && v->right->size == 1);
    int sizes = v->left->left->size + v->right->left->size;
    mu_assert("sums over n and m entries", sizes == n + m);
    free_expr(v);
    return 0;
}

/* variance sum_i (x_i - s)^2 with s = sum_i x_i shared by every term */
const char *test_vectorize_shared_scalar(void)
{
    int n = 5, ok;
    double u[5];
    vt_fill_u(u, n);
    expr *x = new_variable(n, 1, 0, n);
    expr *xs[5];
    for (int i = 0; i < n; i++) xs[i] = vt_idx(x, i);
    expr *s = vt_chain(xs, n);
    expr *terms[5];
    for (int i = 0; i < n; i++)
    {
        terms[i] = new_power(new_add(vt_idx(x, i), new_neg(s)), 2.0);
    }
    expr *v = vt_check(vt_chain(terms, n), u, &ok);
    mu_assert("shared scalar numeric", ok);
    free_expr(v);
    return 0;
}

/* a chain under a unary op: exp(sum_i exp(x_i)); the root is kept, rewired */
const char *test_vectorize_chain_under_exp(void)
{
    int n = 5, ok;
    double u[5];
    vt_fill_u(u, n);
    expr *x = new_variable(n, 1, 0, n);
    expr *terms[5];
    for (int i = 0; i < n; i++) terms[i] = new_exp(vt_idx(x, i));
    expr *root = new_exp(vt_chain(terms, n));
    expr *v = vt_check(root, u, &ok);
    mu_assert("chain under exp numeric", ok);
    mu_assert("root kept", v == root);
    mu_assert("chain replaced by sum(exp(x))", v->left->size == 1 &&
                                                   v->left->left->size == n &&
                                                   v->left->left->left == x);
    free_expr(v);
    return 0;
}

/* mixed exponents share a skeleton; the power hook refuses and the bucket
   falls back to an hstack */
const char *test_vectorize_power_mismatch_fallback(void)
{
    int n = 6, ok;
    double u[6];
    vt_fill_u(u, n);
    expr *x = new_variable(n, 1, 0, n);
    expr *terms[6];
    for (int i = 0; i < n; i++)
        terms[i] = new_power(vt_idx(x, i), i % 2 ? 3.0 : 2.0);
    expr *v = vt_check(vt_chain(terms, n), u, &ok);
    mu_assert("power mismatch numeric", ok);
    mu_assert("sum over an hstack of the n powers",
              v->size == 1 && expr_is_hstack(v->left) &&
                  ((hstack_expr *) v->left)->n_args == n);
    free_expr(v);
    return 0;
}

/* a non-stackable op inside the loop: cos(quad_form(x[i:i+2])) */
const char *test_vectorize_nonstackable_fallback(void)
{
    int n = 5, ok;
    double u[5];
    vt_fill_u(u, n);
    double Q[4] = {2.0, 0.5, 0.5, 1.0};
    expr *x = new_variable(n, 1, 0, n);
    expr *terms[4];
    for (int i = 0; i < n - 1; i++)
    {
        int idx[2] = {i, i + 1};
        expr *pair = new_index(x, 2, 1, idx, 2);
        terms[i] = new_cos(new_quad_form_dense(pair, 2, Q, NULL));
    }
    expr *v = vt_check(vt_chain(terms, n - 1), u, &ok);
    mu_assert("nonstackable numeric", ok);
    mu_assert("cos over an hstack of quad forms",
              v->left->size == n - 1 && expr_is_hstack(v->left->left));
    free_expr(v);
    return 0;
}

/* sum_i theta_i x_i with updatable parameters: the parameter nodes survive and
   problem_update_params keeps driving the gradient */
const char *test_vectorize_updatable_params_preserved(void)
{
    int n = 4;
    double theta[4] = {1.0, 2.0, 3.0, 4.0};
    expr *x = new_variable(n, 1, 0, n);
    expr *params[4], *terms[4];
    for (int i = 0; i < n; i++)
    {
        params[i] = new_parameter(1, 1, i, n, &theta[i]);
        terms[i] = new_scalar_mult(params[i], vt_idx(x, i));
    }
    expr *root = vt_chain(terms, n);
    problem *prob = new_problem(root, NULL, 0, false);
    mu_assert("objective rewritten", prob->objective != root);
    problem_register_params(prob, params, n);
    problem_init_derivatives(prob);

    double u[4] = {0.1, 0.2, 0.3, 0.4};
    problem_objective_forward(prob, u);
    problem_gradient(prob);
    mu_assert("gradient = theta", cmp_double_array(prob->gradient_values, theta, n));

    double theta2[4] = {-1.0, 0.5, 2.5, 7.0};
    problem_update_params(prob, theta2);
    problem_objective_forward(prob, u);
    problem_gradient(prob);
    mu_assert("gradient = updated theta",
              cmp_double_array(prob->gradient_values, theta2, n));
    free_problem(prob);
    return 0;
}

/* an already vectorized tree is returned unchanged */
const char *test_vectorize_no_change(void)
{
    int n = 3;
    expr *x = new_variable(n, 1, 0, n);
    expr *root = new_add(new_exp(x), new_log(x));
    expr *v = vectorize_expr(root);
    mu_assert("unchanged root", v == root);
    expr *inner = new_add(new_sum(new_exp(x), -1), new_sum(new_sin(x), -1));
    expr *root2 = new_power(inner, 2.0);
    expr *v2 = vectorize_expr(root2);
    mu_assert("unchanged root2", v2 == root2 && root2->left == inner);
    free_expr(root);
    free_expr(root2);
    return 0;
}

/* hstack of scalar index nodes collapses; partial runs are zipped in place */
const char *test_vectorize_hstack_args(void)
{
    int n = 4, ok;
    double u[4];
    vt_fill_u(u, n);
    expr *x = new_variable(n, 1, 0, n);
    expr *args[4];
    for (int i = 0; i < n; i++) args[i] = vt_idx(x, i);
    expr *v = vt_check(new_hstack(args, n, n), u, &ok);
    mu_assert("full hstack numeric", ok);
    mu_assert("collapsed to a reshape of x", v->size == n && v->left == x);
    free_expr(v); /* frees x too */

    x = new_variable(n, 1, 0, n);
    expr *mixed[5] = {new_sin(vt_idx(x, 0)), new_sin(vt_idx(x, 1)), vt_cst(3.0, n),
                      new_sin(vt_idx(x, 2)), new_sin(vt_idx(x, 3))};
    v = vt_check(new_hstack(mixed, 5, n), u, &ok);
    mu_assert("partial hstack numeric", ok);
    mu_assert("three pieces in order", expr_is_hstack(v) &&
                                           ((hstack_expr *) v)->n_args == 3 &&
                                           ((hstack_expr *) v)->args[1]->size == 1 &&
                                           ((hstack_expr *) v)->args[0]->size == 2);
    free_expr(v);
    return 0;
}

/* nested loops sum_i sum_j exp(x_i + y_j) flatten into one gather per variable */
const char *test_vectorize_nested_double_loop(void)
{
    int m = 3, ok;
    double u[6];
    vt_fill_u(u, 2 * m);
    expr *x = new_variable(m, 1, 0, 2 * m);
    expr *y = new_variable(m, 1, m, 2 * m);
    expr *outer[3];
    for (int i = 0; i < m; i++)
    {
        expr *inner[3];
        for (int j = 0; j < m; j++)
        {
            inner[j] = new_exp(new_add(vt_idx(x, i), vt_idx(y, j)));
        }
        outer[i] = vt_chain(inner, m);
    }
    expr *v = vt_check(vt_chain(outer, m), u, &ok);
    mu_assert("double loop numeric", ok);
    mu_assert("one exp over m*m entries", v->size == 1 && v->left->size == m * m);
    free_expr(v);
    return 0;
}

/* sum over inner products: sum_i (sum_j A_ij x_j - b_i)^2 uses the sum hook */
const char *test_vectorize_inner_products(void)
{
    int n = 4, m = 3, ok;
    double u[4];
    vt_fill_u(u, n);
    expr *x = new_variable(n, 1, 0, n);
    expr *outer[3];
    for (int i = 0; i < m; i++)
    {
        expr *inner[4];
        for (int j = 0; j < n; j++)
        {
            inner[j] =
                new_scalar_mult(vt_cst(0.1 * (i + 1) * (j + 2), n), vt_idx(x, j));
        }
        expr *dot = new_add(vt_chain(inner, n), new_neg(vt_cst(0.3 * i, n)));
        outer[i] = new_power(dot, 2.0);
    }
    expr *v = vt_check(vt_chain(outer, m), u, &ok);
    mu_assert("inner products numeric", ok);
    mu_assert("power over an m-vector", v->left->size == m);
    free_expr(v);
    return 0;
}

/* a loop over n separate scalar variables (CVXPY style): the skeleton ignores
   var_id, so the terms bucket and the variables are stacked */
const char *test_vectorize_scalar_variables(void)
{
    int n = 6, ok;
    double u[6];
    vt_fill_u(u, n);
    expr *terms[6];
    for (int i = 0; i < n; i++) terms[i] = new_cos(new_variable(1, 1, i, n));
    expr *v = vt_check(vt_chain(terms, n), u, &ok);
    mu_assert("scalar variables numeric", ok);
    mu_assert("sum(cos(hstack(v_i)))",
              v->size == 1 && v->left->size == n && expr_is_hstack(v->left->left) &&
                  ((hstack_expr *) v->left->left)->n_args == n);
    free_expr(v);
    return 0;
}

/* s = cos(x0); s = s + s repeated: a 21-node DAG whose naive flattening has 2^20
   operands. Shared adds are operands, so the result stays O(depth). */
const char *test_vectorize_doubling_dag(void)
{
    int depth = 20, ok;
    double u[2] = {0.4, 0.7};
    expr *x = new_variable(2, 1, 0, 2);
    expr *s = new_cos(vt_idx(x, 0));
    for (int j = 0; j < depth; j++) s = new_add(s, s);
    expr *v = vt_check(s, u, &ok);
    mu_assert("doubling numeric", ok);
    mu_assert("value is 2^20 cos(x0)",
              fabs(v->value[0] - 1048576.0 * cos(u[0])) < 1e-6 * 1048576.0);
    mu_assert("no blow-up", v->size == 1 && v->left != NULL && v->left->size <= 2);
    free_expr(v);
    return 0;
}

/* a chain shared by two roots (objective and constraint) is vectorized once and
   both roots point at the same sum node */
const char *test_vectorize_shared_chain_two_roots(void)
{
    int n = 5;
    double u[6];
    vt_fill_u(u, n + 1);
    expr *x = new_variable(n, 1, 0, n + 1);
    expr *y = new_variable(1, 1, n, n + 1);
    expr *xs[5];
    for (int i = 0; i < n; i++) xs[i] = vt_idx(x, i);
    expr *s = vt_chain(xs, n);
    expr *roots[2] = {new_add(s, new_cos(y)), new_neg(s)};
    expr *out[2];
    vectorize_exprs(roots, 2, out);
    mu_assert("objective kept, rewired", out[0] == roots[0]);
    mu_assert("constraint kept, rewired", out[1] == roots[1]);
    expr *sum_node = roots[1]->left;
    mu_assert("constraint sees sum(x)",
              sum_node->size == 1 && sum_node != s && sum_node->left == x);
    mu_assert("objective sees the same sum node", roots[0]->left == sum_node);
    /* s was owned by the two roots only; releasing both references freed it */
    roots[0]->forward(roots[0], u);
    roots[1]->forward(roots[1], u);
    double sx = 0.0;
    for (int i = 0; i < n; i++) sx += u[i];
    mu_assert("values", fabs(roots[0]->value[0] - (sx + cos(u[n]))) < 1e-12 &&
                            fabs(roots[1]->value[0] + sx) < 1e-12);
    mu_assert("jacobians",
              check_jacobian_num(roots[0], u, NUMERICAL_DIFF_DEFAULT_H) &&
                  check_jacobian_num(roots[1], u, NUMERICAL_DIFF_DEFAULT_H));
    free_expr(roots[0]);
    free_expr(roots[1]);
    return 0;
}

/* problem level: a loop of scalar constraints becomes one vector constraint
   with the same Jacobian as the hand-written version */
const char *test_vectorize_problem_constraints(void)
{
    int n = 5;
    double u[5];
    vt_fill_u(u, n);

    /* unrolled: cos(x_i) - x_{i+1} == 0 */
    expr *x = new_variable(n, 1, 0, n);
    expr *obj = new_sum(new_exp(x), -1);
    expr_retain(obj); /* shared by three problems below */
    expr *cons[4];
    for (int i = 0; i < n - 1; i++)
    {
        cons[i] = new_add(new_cos(vt_idx(x, i)), new_neg(vt_idx(x, i + 1)));
    }
    problem *prob = new_problem(obj, cons, n - 1, false);
    mu_assert("one vector constraint",
              prob->n_constraints == 1 && prob->constraints[0]->size == n - 1);
    mu_assert("total size unchanged", prob->total_constraint_size == n - 1);
    problem_init_derivatives(prob);
    problem_constraint_forward(prob, u);
    problem_jacobian(prob);

    /* hand-written */
    int lo[4] = {0, 1, 2, 3}, hi[4] = {1, 2, 3, 4};
    expr *hand = new_add(new_cos(new_index(x, n - 1, 1, lo, n - 1)),
                         new_neg(new_index(x, n - 1, 1, hi, n - 1)));
    expr *hand_cons[1] = {hand};
    problem *ref = new_problem(obj, hand_cons, 1, false);
    problem_init_derivatives(ref);
    problem_constraint_forward(ref, u);
    problem_jacobian(ref);

    mu_assert("constraint values", cmp_double_array(prob->constraint_values,
                                                    ref->constraint_values, n - 1));
    mu_assert("jacobian nnz", prob->jacobian->nnz == ref->jacobian->nnz);
    mu_assert("jacobian rows",
              cmp_int_array(prob->jacobian->p, ref->jacobian->p, n));
    mu_assert("jacobian cols", cmp_int_array(prob->jacobian->i, ref->jacobian->i,
                                             ref->jacobian->nnz));
    mu_assert("jacobian vals", cmp_double_array(prob->jacobian->x, ref->jacobian->x,
                                                ref->jacobian->nnz));
    free_problem(prob);
    free_problem(ref);

    /* mixed list: two isomorphic rows, then a different one; order preserved */
    expr *mixed[3] = {new_add(new_cos(vt_idx(x, 0)), new_neg(vt_idx(x, 1))),
                      new_add(new_cos(vt_idx(x, 1)), new_neg(vt_idx(x, 2))),
                      new_exp(vt_idx(x, 0))};
    problem *pm = new_problem(obj, mixed, 3, false);
    mu_assert("two constraints", pm->n_constraints == 2 &&
                                     pm->constraints[0]->size == 2 &&
                                     pm->constraints[1]->size == 1);
    problem_init_derivatives(pm);
    problem_constraint_forward(pm, u);
    double expected[3] = {cos(u[0]) - u[1], cos(u[1]) - u[2], exp(u[0])};
    mu_assert("mixed values in order",
              cmp_double_array(pm->constraint_values, expected, 3));
    free_problem(pm);
    free_expr(obj); /* last owner of obj, and through it of x */
    return 0;
}

/* groups below vectorize_min_group are left alone; at the threshold they stack */
const char *test_vectorize_min_group(void)
{
    int k = VECTORIZE_MIN_GROUP_DEFAULT, ok;
    int n = k; /* one variable entry per term of the long chain */
    mu_assert("default threshold in effect",
              vectorize_min_group == VECTORIZE_MIN_GROUP_DEFAULT);

    /* k - 1 like terms: untouched */
    expr *x = new_variable(n, 1, 0, n);
    expr **terms = (expr **) malloc(k * sizeof(expr *));
    for (int i = 0; i < k - 1; i++) terms[i] = new_cos(vt_idx(x, i));
    expr *root = vt_chain(terms, k - 1);
    expr *v = vectorize_expr(root);
    mu_assert("k - 1 terms are not stacked", v == root);
    free_expr(root);

    /* k like terms: stacked, same values and derivatives */
    double *u = (double *) malloc(n * sizeof(double));
    vt_fill_u(u, n);
    x = new_variable(n, 1, 0, n);
    for (int i = 0; i < k; i++) terms[i] = new_cos(vt_idx(x, i));
    root = vt_chain(terms, k);
    v = vt_check(root, u, &ok); /* frees root when it is replaced */
    mu_assert("k terms are stacked", v != root);
    mu_assert("k terms numeric", ok);
    free_expr(v);
    free(u);
    free(terms);

    /* hand-vectorized y**2 + z**2: the tree is left exactly as written */
    expr *y = new_variable(5, 1, 0, 10), *z = new_variable(5, 1, 5, 10);
    expr *py = new_power(y, 2.0), *pz = new_power(z, 2.0);
    root = new_add(py, pz);
    v = vectorize_expr(root);
    mu_assert("pair of vector terms: root kept", v == root);
    mu_assert("pair of vector terms: operands kept",
              root->left == py && root->right == pz && py->left == y &&
                  pz->left == z);
    free_expr(root);
    return 0;
}

#endif /* TEST_VECTORIZE_H */
