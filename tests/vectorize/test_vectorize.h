#ifndef TEST_VECTORIZE_H
#define TEST_VECTORIZE_H

#include "atoms/affine.h"
#include "atoms/elementwise_full_dom.h"
#include "minunit.h"
#include "numerical_diff.h"
#include "problem.h"
#include "subexpr.h"
#include "test_helpers.h"
#include "vectorize.h"
#include <math.h>

static expr *vt_entry(expr *x, int i)
{
    return new_index(x, 1, 1, &i, 1);
}

static expr *vt_sum(expr **terms, int n, expr *seed)
{
    expr *acc = seed ? new_add(seed, terms[0]) : terms[0];
    for (int i = 1; i < n; i++) acc = new_add(acc, terms[i]);
    return acc;
}

const char *test_vectorize_loop_reduction(void)
{
    const double u[] = {0.5, -0.75, 0.125}, w = 1.5, zero = 0;
    for (int seeded = 0; seeded <= 1; seeded++)
    {
        expr *x = new_variable(3, 1, 0, 3), *terms[3];
        for (int i = 0; i < 3; i++) terms[i] = new_cos(vt_entry(x, i));
        expr *root = vt_sum(
            terms, 3, seeded ? new_parameter(1, 1, PARAM_FIXED, 3, &zero) : NULL);
        problem *off = new_problem(root, NULL, 0, false, false);
        problem *on = new_problem(root, NULL, 0, false, true);
        mu_assert("off keeps the original addition", off->objective == root);
        mu_assert("cos applied once to the whole vector",
                  on->objective != root &&
                      on->objective->left->unary_map == new_cos &&
                      on->objective->left->left == x);
        double expected = problem_objective_forward(off, u);
        free_problem(off);
        mu_assert("sum of cosines",
                  fabs(problem_objective_forward(on, u) - expected) < 1e-12);
        mu_assert("gradient",
                  check_jacobian_num(on->objective, u, NUMERICAL_DIFF_DEFAULT_H));
        mu_assert("Hessian",
                  check_wsum_hess(on->objective, u, &w, NUMERICAL_DIFF_DEFAULT_H));
        free_problem(on);
    }
    return 0;
}

const char *test_vectorize_loop_rows(void)
{
    const double u[] = {1, -0.4, 0.8, 0.1}, weights[] = {1, -2, 0.5};
    for (int use_exp = 0; use_exp <= 1; use_exp++)
    {
        expr *x = new_variable(1, 3, 1, 4), *rows[3];
        for (int i = 0; i < 3; i++)
        {
            rows[i] = vt_entry(x, i);
            if (use_exp) rows[i] = new_exp(rows[i]);
        }
        /* Objective and constraints share their scalar inputs. */
        expr *obj = vt_sum(rows, 3, NULL);
        problem *off = new_problem(obj, rows, 3, false, false);
        problem *on = new_problem(obj, rows, 3, false, true);
        mu_assert("off keeps all rows",
                  off->n_constraints == 3 && off->constraints[2] == rows[2]);
        mu_assert("one ordered vector constraint",
                  on->n_constraints == 1 && on->total_constraint_size == 3);
        expr *batch = on->constraints[0];
        mu_assert("whole variable is reused",
                  use_exp ? batch->left == x : batch == x);
        problem_constraint_forward(off, u);
        problem_constraint_forward(on, u);
        mu_assert("flat row order", cmp_double_array(on->constraint_values,
                                                     off->constraint_values, 3));
        free_problem(off);
        mu_assert("constraint Jacobian",
                  check_jacobian_num(batch, u, NUMERICAL_DIFF_DEFAULT_H));
        mu_assert("weighted Hessian",
                  check_wsum_hess(batch, u, weights, NUMERICAL_DIFF_DEFAULT_H));
        free_problem(on);
    }
    return 0;
}

static bool vt_unmodified(expr **rows, int n)
{
    expr *obj = vt_sum(rows, n, NULL);
    problem *p = new_problem(obj, rows, n, false, true);
    bool same = p->objective == obj && p->n_constraints == n;
    for (int i = 0; same && i < n; i++) same = p->constraints[i] == rows[i];
    free_problem(p);
    return same;
}

const char *test_vectorize_nonloops(void)
{
    expr *x = new_variable(3, 1, 0, 6), *y = new_variable(3, 1, 3, 6);
    expr_retain(x);
    expr *partial[] = {vt_entry(x, 0), vt_entry(x, 1)};
    mu_assert("incomplete range", vt_unmodified(partial, 2));
    expr *reordered[] = {vt_entry(x, 1), vt_entry(x, 0), vt_entry(x, 2)};
    mu_assert("wrong row order", vt_unmodified(reordered, 3));
    expr *mixed[] = {new_cos(vt_entry(x, 0)), new_exp(vt_entry(x, 1)),
                     new_cos(vt_entry(x, 2))};
    mu_assert("mixed loop bodies", vt_unmodified(mixed, 3));
    expr *sources[] = {vt_entry(x, 0), vt_entry(y, 1), vt_entry(x, 2)};
    mu_assert("different variable", vt_unmodified(sources, 3));
    expr *nested[3];
    for (int i = 0; i < 3; i++) nested[i] = new_cos(new_exp(vt_entry(x, i)));
    mu_assert("no recursive fusion", vt_unmodified(nested, 3));
    free_expr(x);
    return 0;
}

const char *test_vectorize_parameter_seed(void)
{
    double zero = 0;
    expr *x = new_variable(2, 1, 0, 2);
    expr *terms[] = {vt_entry(x, 0), vt_entry(x, 1)};
    expr *root = vt_sum(terms, 2, new_parameter(1, 1, 0, 2, &zero));
    expr_retain(root);
    expr *out = vectorize_expr(root);
    mu_assert("a mutable zero is not a reduction identity", out == root);
    free_expr(root);
    free_expr(out);
    return 0;
}

#endif /* TEST_VECTORIZE_H */
