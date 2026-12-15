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
    for (int i = 1; i < n; i++)
    {
        acc = new_add(acc, terms[i]);
    }
    return acc;
}

static void vt_fill_u(double *u, int n)
{
    for (int i = 0; i < n; i++)
    {
        u[i] = 0.3 + 0.17 * i - 0.05 * i * i / (double) n;
    }
}

/* Vectorize root, check that the result computes the same values as root at u
   and that its analytic Jacobian and Hessian match finite differences. Frees
   root; returns the vectorized tree (caller frees) or NULL on failure. */
/* the pass on a root that nobody holds yet; the result is ours to free */
static expr *vt_vectorize(expr *root)
{
    expr_retain(root);
    return vectorize_expr(root);
}

static expr *vt_check(expr *root, const double *u, int *ok)
{
    *ok = 1;
    root->forward(root, u);
    int size = root->size;
    double *expected = (double *) malloc(size * sizeof(double));
    memcpy(expected, root->value, size * sizeof(double));

    expr *v = vt_vectorize(root);

    v->forward(v, u);
    if (v->size != size || !cmp_double_array(v->value, expected, size))
    {
        *ok = 0;
    }
    free(expected);
    if (!*ok)
    {
        return v;
    }

    double *w = (double *) malloc(size * sizeof(double));
    for (int i = 0; i < size; i++)
    {
        w[i] = 1.0 + 0.1 * i;
    }
    if (!check_jacobian_num(v, u, NUMERICAL_DIFF_DEFAULT_H))
    {
        *ok = 0;
    }
    if (!check_wsum_hess(v, u, w, NUMERICAL_DIFF_DEFAULT_H))
    {
        *ok = 0;
    }
    free(w);
    return v;
}

/* sum_i cos(x_i) -> sum(cos(x)) with the bare variable restored */
const char *test_vectorize_sum_cos(void)
{
    int n = 9, ok;
    double u[9];
    vt_fill_u(u, n);
    expr *x = new_variable(n, 1, 0, n);
    expr *terms[9];
    for (int i = 0; i < n; i++)
    {
        terms[i] = new_cos(vt_idx(x, i));
    }
    expr *v = vt_check(vt_chain(terms, n), u, &ok);
    mu_assert("sum cos numeric", ok);
    mu_assert("root should be replaced", v->type == ATOM_SUM);
    mu_assert("result is scalar", v->size == 1);
    mu_assert("result is a sum over an n-vector",
              v->left != NULL && v->left->size == n);
    mu_assert("cos over the bare variable", v->left->left == x);
    mu_assert("x kept alive by the new tree only", x->refcount == 1);
    free_expr(v);
    return 0;
}

/* total = 0; total += exp(x_i): the zero is dropped, sum(exp(x)) remains */
const char *test_vectorize_zero_start(void)
{
    int n = 9, ok;
    double u[9];
    vt_fill_u(u, n);
    expr *x = new_variable(n, 1, 0, n);
    expr_retain(x); /* used by two trees below */
    expr *acc = vt_cst(0.0, n);
    for (int i = 0; i < n; i++)
    {
        acc = new_add(acc, new_exp(vt_idx(x, i)));
    }
    expr *v = vt_check(acc, u, &ok);
    mu_assert("zero start numeric", ok);
    mu_assert("the zero is gone: the root is the sum", v->type == ATOM_SUM);
    mu_assert("exp over the bare variable", v->left->left == x);
    free_expr(v);

    /* a zero in a chain that is not rewritten stays where it is */
    expr *small_expr = new_add(vt_cst(0.0, n), new_exp(vt_idx(x, 0)));
    v = vt_vectorize(small_expr);
    mu_assert("short chain is unchanged", v == small_expr);
    free_expr(v);
    free_expr(x);
    return 0;
}

/* sum_i (x_i - b_i)^2: constants merge, shapes (n,1) vs (1,n) are aligned */
const char *test_vectorize_least_squares(void)
{
    int n = 9, ok;
    double u[9];
    vt_fill_u(u, n);
    expr *x = new_variable(n, 1, 0, n);
    expr *terms[9];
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
    int n = 9, ok;
    double u[9];
    vt_fill_u(u, n);
    expr *x = new_variable(n, 1, 0, n);
    expr *terms[9];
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
    int n = 8, ok;
    double u[16];
    vt_fill_u(u, 2 * n);
    expr *x = new_variable(n, 1, 0, 2 * n);
    expr *y = new_variable(n, 1, n, 2 * n);
    expr *terms[8];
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

/* interleaved sum cos(x_i) + sum cos(y_i), x and y of one length: terms that
   read different arrays are separate groups when each has enough terms */
const char *test_vectorize_separate_variables(void)
{
    int n = 9, m = 9, ok;
    double u[18];
    vt_fill_u(u, n + m);
    expr *x = new_variable(n, 1, 0, n + m);
    expr *y = new_variable(m, 1, n, n + m);
    expr *terms[18];
    int t = 0;
    for (int i = 0; i < m; i++)
    {
        if (i < n)
        {
            terms[t++] = new_cos(vt_idx(x, i));
        }
        terms[t++] = new_cos(vt_idx(y, i));
    }
    expr *v = vt_check(vt_chain(terms, t), u, &ok);
    mu_assert("separate variables numeric", ok);
    mu_assert("add of two sums",
              v->type == ATOM_ADD && v->left->size == 1 && v->right->size == 1);
    mu_assert("cos(x) first, then cos(y)",
              v->left->left->left == x && v->right->left->left == y);
    free_expr(v);
    return 0;
}

/* variance sum_i (x_i - s)^2 with s = sum_i x_i shared by every term */
const char *test_vectorize_shared_scalar(void)
{
    int n = 9, ok;
    double u[9];
    vt_fill_u(u, n);
    expr *x = new_variable(n, 1, 0, n);
    expr *xs[9];
    for (int i = 0; i < n; i++)
    {
        xs[i] = vt_idx(x, i);
    }
    expr *s = vt_chain(xs, n);
    expr *terms[9];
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
    int n = 9, ok;
    double u[9];
    vt_fill_u(u, n);
    expr *x = new_variable(n, 1, 0, n);
    expr *terms[9];
    for (int i = 0; i < n; i++)
    {
        terms[i] = new_exp(vt_idx(x, i));
    }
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

/* mixed exponents are one group, but powers with different exponents are not
   the same op: the group falls back to an hstack */
const char *test_vectorize_power_mismatch_fallback(void)
{
    int n = 10, ok;
    double u[10];
    vt_fill_u(u, n);
    expr *x = new_variable(n, 1, 0, n);
    expr *terms[10];
    for (int i = 0; i < n; i++)
        terms[i] = new_power(vt_idx(x, i), i % 2 ? 3.0 : 2.0);
    expr *v = vt_check(vt_chain(terms, n), u, &ok);
    mu_assert("power mismatch numeric", ok);
    mu_assert("sum over an hstack of the n powers",
              v->size == 1 && v->left->type == ATOM_HSTACK &&
                  ((hstack_expr *) v->left)->n_args == n);
    free_expr(v);
    return 0;
}

/* a non-stackable op inside the loop: cos(quad_form(x[i:i+2])) */
const char *test_vectorize_nonstackable_fallback(void)
{
    int n = 10, ok;
    double u[10];
    vt_fill_u(u, n);
    double Q[4] = {2.0, 0.5, 0.5, 1.0};
    expr *x = new_variable(n, 1, 0, n);
    expr *terms[9];
    for (int i = 0; i < n - 1; i++)
    {
        int idx[2] = {i, i + 1};
        expr *pair = new_index(x, 2, 1, idx, 2);
        terms[i] = new_cos(new_quad_form_dense(pair, 2, Q, NULL));
    }
    expr *v = vt_check(vt_chain(terms, n - 1), u, &ok);
    mu_assert("nonstackable numeric", ok);
    mu_assert("cos over an hstack of quad forms",
              v->left->size == n - 1 && v->left->left->type == ATOM_HSTACK);
    free_expr(v);
    return 0;
}

/* sum_i theta_i x_i with updatable parameters: the parameter nodes survive and
   problem_update_params keeps driving the gradient */
const char *test_vectorize_updatable_params_preserved(void)
{
    int n = 8;
    double theta[8] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};
    expr *x = new_variable(n, 1, 0, n);
    expr *params[8], *terms[8];
    for (int i = 0; i < n; i++)
    {
        params[i] = new_parameter(1, 1, i, n, &theta[i]);
        terms[i] = new_scalar_mult(params[i], vt_idx(x, i));
    }
    expr *root = vt_chain(terms, n);
    problem *prob = new_problem(root, NULL, 0, false, true);
    mu_assert("objective rewritten", prob->objective != root);
    problem_register_params(prob, params, n);
    problem_init_derivatives(prob);

    double u[8] = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8};
    problem_objective_forward(prob, u);
    problem_gradient(prob);
    mu_assert("gradient = theta", cmp_double_array(prob->gradient_values, theta, n));

    double theta2[8] = {-1.0, 0.5, 2.5, 7.0, 0.0, 3.0, -2.0, 1.5};
    problem_update_params(prob, theta2);
    problem_objective_forward(prob, u);
    problem_gradient(prob);
    mu_assert("gradient = updated theta",
              cmp_double_array(prob->gradient_values, theta2, n));
    free_problem(prob);
    return 0;
}

/* hstack of scalar index nodes collapses; partial runs are concatenated in place */
const char *test_vectorize_hstack_args(void)
{
    int n = 8, ok;
    double u[16];
    vt_fill_u(u, n);
    expr *x = new_variable(n, 1, 0, n);
    expr *args[8];
    for (int i = 0; i < n; i++)
    {
        args[i] = vt_idx(x, i);
    }
    expr *v = vt_check(new_hstack(args, n, n), u, &ok);
    mu_assert("full hstack numeric", ok);
    mu_assert("collapsed to a reshape of x", v->size == n && v->left == x);
    free_expr(v); /* frees x too */

    vt_fill_u(u, 2 * n);
    x = new_variable(2 * n, 1, 0, 2 * n);
    expr *mixed[17];
    for (int i = 0; i < n; i++)
    {
        mixed[i] = new_sin(vt_idx(x, i));
        mixed[n + 1 + i] = new_sin(vt_idx(x, n + i));
    }
    mixed[n] = vt_cst(3.0, 2 * n);
    v = vt_check(new_hstack(mixed, 2 * n + 1, 2 * n), u, &ok);
    mu_assert("partial hstack numeric", ok);
    mu_assert("three pieces in order", v->type == ATOM_HSTACK &&
                                           ((hstack_expr *) v)->n_args == 3 &&
                                           ((hstack_expr *) v)->args[1]->size == 1 &&
                                           ((hstack_expr *) v)->args[0]->size == n);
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

/* sum over inner products: sum_i (sum_j A_ij x_j - b_i)^2 concatenates the inner
 * sums */
const char *test_vectorize_inner_products(void)
{
    int n = 8, m = 8, ok;
    double u[8];
    vt_fill_u(u, n);
    expr *x = new_variable(n, 1, 0, n);
    expr *outer[8];
    for (int i = 0; i < m; i++)
    {
        expr *inner[8];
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
    int n = 9, ok;
    double u[9];
    vt_fill_u(u, n);
    expr *terms[9];
    for (int i = 0; i < n; i++)
    {
        terms[i] = new_cos(new_variable(1, 1, i, n));
    }
    expr *v = vt_check(vt_chain(terms, n), u, &ok);
    mu_assert("scalar variables numeric", ok);
    mu_assert("sum(cos(hstack(v_i)))",
              v->size == 1 && v->left->size == n &&
                  v->left->left->type == ATOM_HSTACK &&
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
    for (int j = 0; j < depth; j++)
    {
        s = new_add(s, s);
    }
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
    int n = 9;
    double u[10];
    vt_fill_u(u, n + 1);
    expr *x = new_variable(n, 1, 0, n + 1);
    expr *y = new_variable(1, 1, n, n + 1);
    expr *xs[9];
    for (int i = 0; i < n; i++)
    {
        xs[i] = vt_idx(x, i);
    }
    expr *s = vt_chain(xs, n);
    expr *roots[2] = {new_add(s, new_cos(y)), new_neg(s)};
    expr *out[2] = {roots[0], roots[1]};
    expr_retain(roots[0]);
    expr_retain(roots[1]);
    mu_assert("two roots", vectorize_exprs(out, 2, NULL, 0) == 0);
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
    for (int i = 0; i < n; i++)
    {
        sx += u[i];
    }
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
    int n = 9;
    double u[9];
    vt_fill_u(u, n);

    /* unrolled: cos(x_i) - x_{i+1} == 0 */
    expr *x = new_variable(n, 1, 0, n);
    expr *obj = new_sum(new_exp(x), -1);
    expr_retain(obj); /* shared by three problems below */
    expr *cons[8];
    for (int i = 0; i < n - 1; i++)
    {
        cons[i] = new_add(new_cos(vt_idx(x, i)), new_neg(vt_idx(x, i + 1)));
    }
    problem *prob = new_problem(obj, cons, n - 1, false, true);
    mu_assert("one vector constraint",
              prob->n_constraints == 1 && prob->constraints[0]->size == n - 1);
    mu_assert("total size unchanged", prob->total_constraint_size == n - 1);
    problem_init_derivatives(prob);
    problem_constraint_forward(prob, u);
    problem_jacobian(prob);

    /* hand-written */
    int lo[8], hi[8];
    for (int i = 0; i < n - 1; i++)
    {
        lo[i] = i;
        hi[i] = i + 1;
    }
    expr *hand = new_add(new_cos(new_index(x, n - 1, 1, lo, n - 1)),
                         new_neg(new_index(x, n - 1, 1, hi, n - 1)));
    expr *hand_cons[1] = {hand};
    problem *ref = new_problem(obj, hand_cons, 1, false, true);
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

    /* mixed list: a vector constraint, the isomorphic rows, then a different
       row; the order and the other constraints' shapes are kept */
    expr *mixed[10];
    double expected[18];
    mixed[0] = new_sin(x);
    for (int i = 0; i < n; i++)
    {
        expected[i] = sin(u[i]);
    }
    for (int i = 0; i < n - 1; i++)
    {
        mixed[1 + i] = new_add(new_cos(vt_idx(x, i)), new_neg(vt_idx(x, i + 1)));
        expected[n + i] = cos(u[i]) - u[i + 1];
    }
    mixed[n] = new_exp(vt_idx(x, 0));
    expected[2 * n - 1] = exp(u[0]);
    problem *pm = new_problem(obj, mixed, n + 1, false, true);
    mu_assert("three constraints", pm->n_constraints == 3 &&
                                       pm->constraints[0] == mixed[0] &&
                                       pm->constraints[1]->size == n - 1 &&
                                       pm->constraints[2]->size == 1);
    problem_init_derivatives(pm);
    problem_constraint_forward(pm, u);
    mu_assert("mixed values in order",
              cmp_double_array(pm->constraint_values, expected, 2 * n));
    free_problem(pm);
    free_expr(obj); /* last owner of obj, and through it of x */
    return 0;
}

/* the constraints a loop appends two at a time, cos(x_i) then sin(x_i): both
   kinds merge, and one index puts the rows back in the caller's order */
const char *test_vectorize_interleaved_constraints(void)
{
    int n = 9;
    double u[9], w[18];
    vt_fill_u(u, n);
    expr *x = new_variable(n, 1, 0, n);
    expr *cons[18];
    for (int i = 0; i < n; i++)
    {
        cons[2 * i] = new_cos(vt_idx(x, i));
        cons[2 * i + 1] = new_sin(vt_idx(x, i));
        expr_retain(cons[2 * i]);
        expr_retain(cons[2 * i + 1]);
        w[2 * i] = 1.0 + 0.1 * i;
        w[2 * i + 1] = 2.0 - 0.1 * i;
    }
    mu_assert("one root", vectorize_exprs(NULL, 0, cons, 2 * n) == 1);
    expr *root = cons[0];
    mu_assert("an index over an hstack of two pieces",
              root->type == ATOM_INDEX && root->size == 2 * n &&
                  root->left->type == ATOM_HSTACK &&
                  ((hstack_expr *) root->left)->n_args == 2);
    root->forward(root, u);
    for (int i = 0; i < n; i++)
    {
        mu_assert("rows in the caller's order",
                  fabs(root->value[2 * i] - cos(u[i])) < 1e-12 &&
                      fabs(root->value[2 * i + 1] - sin(u[i])) < 1e-12);
    }
    mu_assert("jacobian", check_jacobian_num(root, u, NUMERICAL_DIFF_DEFAULT_H));
    mu_assert("hessian", check_wsum_hess(root, u, w, NUMERICAL_DIFF_DEFAULT_H));
    free_expr(root);
    return 0;
}

/* all cos(x_i), then all sin(x_i): the rows do not move, so no index is added */
const char *test_vectorize_constraints_in_order(void)
{
    int n = 9;
    expr *x = new_variable(n, 1, 0, n);
    expr *cons[18];
    for (int i = 0; i < n; i++)
    {
        cons[i] = new_cos(vt_idx(x, i));
        cons[n + i] = new_sin(vt_idx(x, i));
        expr_retain(cons[i]);
        expr_retain(cons[n + i]);
    }
    mu_assert("two roots", vectorize_exprs(NULL, 0, cons, 2 * n) == 2);
    mu_assert("cos(x) and sin(x), no index",
              cons[0]->size == n && cons[1]->size == n &&
                  cons[0]->type != ATOM_INDEX && cons[1]->type != ATOM_INDEX);
    free_expr(cons[0]);
    free_expr(cons[1]);
    return 0;
}

/* cos(x_i) interleaved with quad forms, which no rule merges: the cos rows
   become one piece, the quad forms stay, and the rows keep their order */
const char *test_vectorize_interleaved_one_group_fails(void)
{
    int n = 9;
    double u[10];
    vt_fill_u(u, n + 1);
    double Q[4] = {2.0, 0.5, 0.5, 1.0};
    expr *x = new_variable(n + 1, 1, 0, n + 1);
    expr *cons[18];
    for (int i = 0; i < n; i++)
    {
        int idx[2] = {i, i + 1};
        cons[2 * i] = new_cos(vt_idx(x, i));
        cons[2 * i + 1] =
            new_quad_form_dense(new_index(x, 2, 1, idx, 2), 2, Q, NULL);
        expr_retain(cons[2 * i]);
        expr_retain(cons[2 * i + 1]);
    }
    mu_assert("one root", vectorize_exprs(NULL, 0, cons, 2 * n) == 1);
    expr *root = cons[0];
    mu_assert("an index over the cos piece and the n quad forms",
              root->type == ATOM_INDEX && root->left->type == ATOM_HSTACK &&
                  ((hstack_expr *) root->left)->n_args == n + 1);
    root->forward(root, u);
    for (int i = 0; i < n; i++)
    {
        double a = u[i], b = u[i + 1];
        double quad = 2.0 * a * a + a * b + b * b;
        mu_assert("rows in the caller's order",
                  fabs(root->value[2 * i] - cos(a)) < 1e-12 &&
                      fabs(root->value[2 * i + 1] - quad) < 1e-12);
    }
    mu_assert("jacobian", check_jacobian_num(root, u, NUMERICAL_DIFF_DEFAULT_H));
    free_expr(root);
    return 0;
}

/* cos(x_i) and sin(x_i) interleaved, with the vector constraint exp(x) in the
   middle of the list */
static void vt_interleaved_rows(expr *x, int n, expr **cons)
{
    int half = n / 2, at = 0;
    for (int i = 0; i < n; i++)
    {
        if (i == half)
        {
            cons[at++] = new_exp(x);
        }
        cons[at++] = new_cos(vt_idx(x, i));
        cons[at++] = new_sin(vt_idx(x, i));
    }
}

/* problem level: the rows of the constraints and of the Jacobian are where
   they are without the pass */
const char *test_vectorize_problem_interleaved_rows(void)
{
    int n = 9, m = 3 * 9;
    double u[9];
    vt_fill_u(u, n);
    expr *x = new_variable(n, 1, 0, n);
    expr *obj = new_sum(new_exp(x), -1);
    expr_retain(obj); /* shared by the two problems */
    expr *cons[19];

    vt_interleaved_rows(x, n, cons);
    problem *prob = new_problem(obj, cons, 2 * n + 1, false, true);
    mu_assert("one constraint", prob->n_constraints == 1);
    mu_assert("total size unchanged", prob->total_constraint_size == m);
    problem_init_derivatives(prob);
    problem_constraint_forward(prob, u);
    problem_jacobian(prob);

    vt_interleaved_rows(x, n, cons);
    problem *ref = new_problem(obj, cons, 2 * n + 1, false, false);
    problem_init_derivatives(ref);
    problem_constraint_forward(ref, u);
    problem_jacobian(ref);

    mu_assert("constraint values",
              cmp_double_array(prob->constraint_values, ref->constraint_values, m));
    mu_assert("jacobian nnz", prob->jacobian->nnz == ref->jacobian->nnz);
    mu_assert("jacobian rows",
              cmp_int_array(prob->jacobian->p, ref->jacobian->p, m + 1));
    mu_assert("jacobian cols", cmp_int_array(prob->jacobian->i, ref->jacobian->i,
                                             ref->jacobian->nnz));
    mu_assert("jacobian vals", cmp_double_array(prob->jacobian->x, ref->jacobian->x,
                                                ref->jacobian->nnz));
    free_problem(prob);
    free_problem(ref);
    free_expr(obj);
    return 0;
}

/* sum of squares of the entries of ten 3-vectors: too few entries per array
   for a group each, so they are one group over the concatenated arrays */
const char *test_vectorize_many_small_arrays(void)
{
    int n_arrays = 10, len = 3, n = 30, ok;
    double u[30];
    vt_fill_u(u, n);
    expr *terms[30];
    for (int k = 0; k < n_arrays; k++)
    {
        expr *x = new_variable(len, 1, k * len, n);
        for (int i = 0; i < len; i++)
        {
            terms[k * len + i] = new_power(vt_idx(x, i), 2.0);
        }
    }
    expr *v = vt_check(vt_chain(terms, n), u, &ok);
    mu_assert("many small arrays numeric", ok);
    mu_assert("one sum of one power", v->type == ATOM_SUM && v->left->size == n);
    mu_assert("over the ten arrays",
              v->left->left->type == ATOM_HSTACK &&
                  ((hstack_expr *) v->left->left)->n_args == n_arrays);
    free_expr(v);
    return 0;
}

/* x_i * exp(0.5 * a * b + 1), with the factor that does not depend on i built
   again in every iteration: it is computed once and repeated */
const char *test_vectorize_loop_invariant(void)
{
    int n = 9, ok;
    double u[11];
    vt_fill_u(u, n + 2);
    expr *x = new_variable(n, 1, 0, n + 2);
    expr *a = new_variable(1, 1, n, n + 2);
    expr *b = new_variable(1, 1, n + 1, n + 2);
    expr *terms[9];
    for (int i = 0; i < n; i++)
    {
        expr *ab = new_scalar_mult(vt_cst(0.5, n + 2), new_elementwise_mult(a, b));
        expr *factor = new_exp(new_add(ab, vt_cst(1.0, n + 2)));
        terms[i] = new_elementwise_mult(vt_idx(x, i), factor);
    }
    expr *v = vt_check(vt_chain(terms, n), u, &ok);
    mu_assert("loop invariant numeric", ok);
    expr *factor = v->left->right;
    if (factor->type != ATOM_BROADCAST)
    {
        factor = factor->left; /* a reshape */
    }
    mu_assert("x times a repeated scalar", v->left->size == n &&
                                               factor->type == ATOM_BROADCAST &&
                                               factor->left->size == 1);
    free_expr(v);
    return 0;
}

/* e_i * sin(e_i) with e_i = exp(x_i): the two uses of e_i stay one node, so
   exp is evaluated once */
const char *test_vectorize_shared_subexpression(void)
{
    int n = 9, ok;
    double u[9];
    vt_fill_u(u, n);
    expr *x = new_variable(n, 1, 0, n);
    expr *terms[9];
    for (int i = 0; i < n; i++)
    {
        expr *e = new_exp(vt_idx(x, i));
        terms[i] = new_elementwise_mult(e, new_sin(e));
    }
    expr *v = vt_check(vt_chain(terms, n), u, &ok);
    mu_assert("shared subexpression numeric", ok);
    mu_assert("exp(x) * sin(exp(x)) over one exp(x)",
              v->left->left == v->left->right->left && v->left->left->left == x);
    free_expr(v);
    return 0;
}

/* n rollouts of m = p * q, p <- cos(m), q <- sin(m): each step uses both
   states, so the expansion of a term has 2^steps nodes. The pass has to follow
   the DAG, not the expansion. */
const char *test_vectorize_coupled_recurrence(void)
{
    int n = 8, steps = 200, ok;
    double u[16];
    vt_fill_u(u, 2 * n);
    expr *x = new_variable(n, 1, 0, 2 * n);
    expr *y = new_variable(n, 1, n, 2 * n);
    expr *terms[8];
    for (int i = 0; i < n; i++)
    {
        expr *p = vt_idx(x, i), *q = vt_idx(y, i);
        for (int t = 0; t < steps; t++)
        {
            expr *m = new_elementwise_mult(p, q);
            p = new_cos(m);
            q = new_sin(m);
        }
        terms[i] = new_elementwise_mult(p, q);
    }
    expr *v = vt_check(vt_chain(terms, n), u, &ok);
    mu_assert("coupled recurrence numeric", ok);
    mu_assert("coupled recurrence is one sum", v->left->size == n);
    free_expr(v);
    return 0;
}

/* terms nested deeper than concat_nodes recurses (MAX_CONCAT_DEPTH in concat.c,
   1000): the top of each term is vectorized and the rest is concatenated. Not much
   deeper, since the engine's own recursion needs about 4 kB of stack per level
   under AddressSanitizer. */
const char *test_vectorize_deep_terms(void)
{
    int n = 8, depth = 1200, ok;
    double u[8];
    vt_fill_u(u, n);
    expr *x = new_variable(n, 1, 0, n);
    expr *terms[8];
    for (int i = 0; i < n; i++)
    {
        terms[i] = vt_idx(x, i);
        for (int t = 0; t < depth; t++)
        {
            terms[i] = new_sin(terms[i]);
        }
    }
    expr *v = vt_check(vt_chain(terms, n), u, &ok);
    mu_assert("deep terms numeric", ok);
    mu_assert("deep terms are one sum", v->left->size == n);
    free_expr(v);
    return 0;
}

/* partial sums s_i = s_{i-1} + x_i that are all used (as constraints): every
   s_i is shared, so none is expanded into its own sum of i terms */
const char *test_vectorize_partial_sums(void)
{
    int n = 12;
    double u[12];
    vt_fill_u(u, n);
    expr *x = new_variable(n, 1, 0, n);
    expr *cons[12];
    expr *s = vt_idx(x, 0);
    for (int i = 1; i < n; i++)
    {
        s = new_add(s, vt_idx(x, i));
        cons[i - 1] = new_exp(s);
    }
    expr *obj = new_sum(x, -1);
    problem *prob = new_problem(obj, cons, n - 1, false, true);
    mu_assert("rows kept", prob->total_constraint_size == n - 1);
    problem_init_derivatives(prob);
    problem_constraint_forward(prob, u);
    problem_jacobian(prob);
    double acc = u[0];
    for (int i = 1; i < n; i++)
    {
        acc += u[i];
        mu_assert("partial sum values",
                  fabs(prob->constraint_values[i - 1] - exp(acc)) < 1e-12);
    }
    mu_assert("lower triangular jacobian",
              prob->jacobian->nnz == n * (n + 1) / 2 - 1);
    free_problem(prob);
    return 0;
}

/* constraints S_j = sum_i cos(x[8j+i]), j < 7, that are also terms of the
   objective 0.5 * (S_0 + ... + S_7): every S_j is replaced, and so is the
   objective's chain that was rewired to the replacements. The new constraints
   must survive the release of the old chain. */
const char *test_vectorize_roots_under_a_replaced_node(void)
{
    int m = 8, n = 64;
    double u[64];
    vt_fill_u(u, n);
    expr *x = new_variable(n, 1, 0, n);
    expr *S[8], *cons[9], *terms[8];
    for (int j = 0; j < m; j++)
    {
        for (int i = 0; i < m; i++)
        {
            terms[i] = new_cos(vt_idx(x, m * j + i));
        }
        S[j] = vt_chain(terms, m);
    }
    for (int j = 0; j < 4; j++)
    {
        cons[j] = S[j];
    }
    cons[4] = new_exp(vt_idx(x, 0));
    for (int j = 4; j < m - 1; j++) /* not S_7: eight of them would merge */
    {
        cons[j + 1] = S[j];
    }
    expr *obj = new_scalar_mult(vt_cst(0.5, n), vt_chain(S, m));
    problem *prob = new_problem(obj, cons, m, false, true);
    mu_assert("eight constraints", prob->n_constraints == m);
    problem_init_derivatives(prob);
    problem_constraint_forward(prob, u);
    double total = 0.0;
    for (int j = 0; j < m; j++)
    {
        double sj = 0.0;
        for (int i = 0; i < m; i++)
        {
            sj += cos(u[m * j + i]);
        }
        total += sj;
        if (j == m - 1)
        {
            break; /* S_7 is not a constraint */
        }
        mu_assert("constraint value",
                  fabs(prob->constraint_values[j < 4 ? j : j + 1] - sj) < 1e-12);
    }
    mu_assert("objective value",
              fabs(problem_objective_forward(prob, u) - 0.5 * total) < 1e-12);
    free_problem(prob);
    return 0;
}

/* two chains that both start with d_0 and continue with different d_i, where
   d_i = f(f(...f(x_i))) and f(c) = exp(c + c): concatenations of two different lists
   start with the same node at every level, and both have to be remembered */
const char *test_vectorize_two_concats_one_leader(void)
{
    int n = 15, depth = 60;
    expr *x = new_variable(n, 1, 0, n);
    expr *d[15], *first[8], *second[8];
    for (int i = 0; i < n; i++)
    {
        d[i] = vt_idx(x, i);
        for (int t = 0; t < depth; t++)
        {
            d[i] = new_exp(new_scalar_mult(vt_cst(0.01, n), new_add(d[i], d[i])));
        }
    }
    first[0] = second[0] = d[0];
    for (int i = 1; i < 8; i++)
    {
        first[i] = d[i];
        second[i] = d[7 + i];
    }
    expr *roots[2] = {new_exp(vt_chain(first, 8)), new_exp(vt_chain(second, 8))};
    expr *out[2] = {roots[0], roots[1]};
    expr_retain(roots[0]);
    expr_retain(roots[1]);
    mu_assert("two roots", vectorize_exprs(out, 2, NULL, 0) == 0);
    mu_assert("both vectorized",
              out[0]->left->type == ATOM_SUM && out[1]->left->type == ATOM_SUM);
    free_expr(out[0]); /* the old roots were released by the pass */
    free_expr(out[1]);
    return 0;
}

/* the same floating constraint passed twice, and replaced by the pass */
const char *test_vectorize_duplicate_roots(void)
{
    int n = 9;
    double u[9];
    vt_fill_u(u, n);
    expr *x = new_variable(n, 1, 0, n);
    expr *terms[9];
    for (int i = 0; i < n; i++)
    {
        terms[i] = new_cos(vt_idx(x, i));
    }
    expr *c = vt_chain(terms, n);
    expr *cons[2] = {c, c};
    expr *obj = new_sum(x, -1);
    problem *prob = new_problem(obj, cons, 2, false, true);
    mu_assert("two rows", prob->total_constraint_size == 2);
    problem_init_derivatives(prob);
    problem_constraint_forward(prob, u);
    double expected = 0.0;
    for (int i = 0; i < n; i++)
    {
        expected += cos(u[i]);
    }
    mu_assert("both rows", fabs(prob->constraint_values[0] - expected) < 1e-12 &&
                               fabs(prob->constraint_values[1] - expected) < 1e-12);
    free_problem(prob);
    return 0;
}

/* groups below VECTORIZE_MIN_GROUP are left alone; at the threshold they stack */
const char *test_vectorize_min_group(void)
{
    int k = VECTORIZE_MIN_GROUP, ok;
    int n = k; /* one variable entry per term of the long chain */

    /* k - 1 like terms: untouched */
    expr *x = new_variable(n, 1, 0, n);
    expr **terms = (expr **) malloc(k * sizeof(expr *));
    for (int i = 0; i < k - 1; i++)
    {
        terms[i] = new_cos(vt_idx(x, i));
    }
    expr *root = vt_chain(terms, k - 1);
    expr *v = vt_vectorize(root);
    mu_assert("k - 1 terms are not stacked", v == root);
    free_expr(root);

    /* k like terms: stacked, same values and derivatives */
    double *u = (double *) malloc(n * sizeof(double));
    vt_fill_u(u, n);
    x = new_variable(n, 1, 0, n);
    for (int i = 0; i < k; i++)
    {
        terms[i] = new_cos(vt_idx(x, i));
    }
    v = vt_check(vt_chain(terms, k), u, &ok);
    mu_assert("k terms are stacked", v->type == ATOM_SUM);
    mu_assert("k terms numeric", ok);
    free_expr(v);
    free(u);
    free(terms);

    /* hand-vectorized y**2 + z**2: the tree is left exactly as written */
    expr *y = new_variable(5, 1, 0, 10), *z = new_variable(5, 1, 5, 10);
    expr *py = new_power(y, 2.0), *pz = new_power(z, 2.0);
    root = new_add(py, pz);
    v = vt_vectorize(root);
    mu_assert("pair of vector terms: root kept", v == root);
    mu_assert("pair of vector terms: operands kept",
              root->left == py && root->right == pz && py->left == y &&
                  pz->left == z);
    free_expr(root);
    return 0;
}

/* a chain of vectors: sum_i cos(x[3i:3i+3]) is the row sums of one cos */
const char *test_vectorize_vector_terms(void)
{
    int k = 9, m = 3, n = 27, ok;
    double u[27];
    vt_fill_u(u, n);
    expr *x = new_variable(n, 1, 0, n);
    expr *terms[9];
    for (int i = 0; i < k; i++)
    {
        int idx[3] = {3 * i, 3 * i + 1, 3 * i + 2};
        terms[i] = new_cos(new_index(x, m, 1, idx, m));
    }
    expr *v = vt_check(vt_chain(terms, k), u, &ok);
    mu_assert("vector terms numeric", ok);
    mu_assert("vector terms keep their shape", v->d1 == m && v->d2 == 1);
    mu_assert("vector terms are merged", v->type != ATOM_ADD);
    free_expr(v);
    return 0;
}

/* a few entries of each of two large arrays: neither array is gathered for
   them (a gather costs time in the array's size), so the entries are
   concatenated as they are */
const char *test_vectorize_few_entries_of_large_arrays(void)
{
    int n = 200, ok;
    double u[200];
    vt_fill_u(u, n);
    expr *x = new_variable(100, 1, 0, n), *y = new_variable(100, 1, 100, n);
    expr *terms[8];
    for (int i = 0; i < 4; i++)
    {
        terms[i] = new_cos(vt_idx(x, i));
        terms[4 + i] = new_cos(vt_idx(y, i));
    }
    expr *v = vt_check(vt_chain(terms, 8), u, &ok);
    mu_assert("few entries numeric", ok);
    mu_assert("few entries: one cos over the eight entries",
              v->type == ATOM_SUM && v->left->left->type == ATOM_HSTACK &&
                  ((hstack_expr *) v->left->left)->n_args == 8);
    free_expr(v);
    return 0;
}

/* One chain with three groups, interleaved: cos of the entries of three small
   arrays (too few per array for a group each, so one group over the three),
   exp(x_i) and cos(x_i). The groups are summed in the order of their first
   terms, whatever their hashes are. */
const char *test_vectorize_group_order(void)
{
    int n = 9, len = 3, n_vars = 18, ok;
    double u[18];
    vt_fill_u(u, n_vars);
    expr *x = new_variable(n, 1, 0, n_vars);
    expr *small_arrays[3];
    for (int k = 0; k < 3; k++)
    {
        small_arrays[k] = new_variable(len, 1, n + k * len, n_vars);
    }
    expr *terms[27];
    for (int i = 0; i < n; i++)
    {
        terms[3 * i] = new_cos(vt_idx(small_arrays[i % 3], i / 3));
        terms[3 * i + 1] = new_exp(vt_idx(x, i));
        terms[3 * i + 2] = new_cos(vt_idx(x, i));
    }
    expr *v = vt_check(vt_chain(terms, 3 * n), u, &ok);
    mu_assert("group order numeric", ok);
    mu_assert("three sums", v->type == ATOM_ADD && v->left->type == ATOM_ADD &&
                                v->left->left->type == ATOM_SUM &&
                                v->left->right->type == ATOM_SUM &&
                                v->right->type == ATOM_SUM);
    expr *first = v->left->left->left, *second = v->left->right->left;
    expr *third = v->right->left;
    mu_assert("first: cos over the three small arrays",
              first->type == ATOM_COS && first->size == n &&
                  first->left->type == ATOM_HSTACK &&
                  ((hstack_expr *) first->left)->n_args == 3);
    mu_assert("second: exp(x)", second->type == ATOM_EXP && second->left == x);
    mu_assert("third: cos(x)", third->type == ATOM_COS && third->left == x);
    free_expr(v);
    return 0;
}

/* new_problem with vectorize off keeps the roots it is given */
const char *test_vectorize_off(void)
{
    int n = 2 * VECTORIZE_MIN_GROUP;
    expr *x = new_variable(n, 1, 0, n);
    expr **terms = (expr **) malloc(n * sizeof(expr *));
    expr **cons = (expr **) malloc(n * sizeof(expr *));
    for (int i = 0; i < n; i++)
    {
        terms[i] = new_cos(vt_idx(x, i));
        cons[i] = new_exp(vt_idx(x, i));
    }
    expr *obj = vt_chain(terms, n);

    problem *off = new_problem(obj, cons, n, false, false);
    mu_assert("off: objective kept", off->objective == obj);
    mu_assert("off: no pass time", off->stats.time_vectorize == 0.0);
    mu_assert("off: nodes not counted",
              off->stats.n_nodes == 0 && off->stats.n_nodes_vectorized == 0);
    mu_assert("off: constraints kept", off->n_constraints == n);
    for (int i = 0; i < n; i++)
    {
        mu_assert("off: constraint kept", off->constraints[i] == cons[i]);
    }

    problem *on = new_problem(obj, cons, n, false, true);
    mu_assert("on: objective rewritten", on->objective != obj);
    mu_assert("on: pass time", on->stats.time_vectorize > 0.0);
    mu_assert("on: one vector constraint",
              on->n_constraints == 1 && on->total_constraint_size == n);
    /* x, an index and a cos per term with n - 1 adds between them, and an
       index and an exp per constraint */
    mu_assert("on: nodes before", on->stats.n_nodes == 1 + (3 * n - 1) + 2 * n);
    mu_assert("on: fewer nodes after",
              on->stats.n_nodes_vectorized > 0 &&
                  on->stats.n_nodes_vectorized < on->stats.n_nodes);

    free_problem(off);
    free_problem(on);
    free(terms);
    free(cons);
    return 0;
}

/* count_nodes counts a shared node, and a root passed twice, once */
const char *test_vectorize_count_nodes(void)
{
    expr *x = new_variable(4, 1, 0, 4);
    expr *c = new_cos(x);
    expr *root = new_add(c, c); /* x, cos, add */
    expr *other = new_exp(x);   /* shares x */
    expr_retain(root);
    expr_retain(other);
    expr *roots[3] = {root, other, root};
    mu_assert("one root", count_nodes(roots, 1) == 3);
    mu_assert("shared leaf, repeated root", count_nodes(roots, 3) == 4);
    mu_assert("no roots", count_nodes(roots, 0) == 0);

    /* a problem whose graph the pass leaves alone: the same count twice */
    problem *prob = new_problem(new_sum(root, -1), &other, 1, false, true);
    mu_assert("nothing merged",
              prob->stats.n_nodes == 5 && prob->stats.n_nodes_vectorized == 5);
    free_problem(prob);
    free_expr(root);
    free_expr(other);
    return 0;
}

#endif /* TEST_VECTORIZE_H */
