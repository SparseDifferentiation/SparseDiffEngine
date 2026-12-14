#ifndef TEST_CONCAT_H
#define TEST_CONCAT_H

#include "atoms/affine.h"
#include "atoms/bivariate_full_dom.h"
#include "atoms/elementwise_full_dom.h"
#include "expr.h"
#include "minunit.h"
#include "subexpr.h"
#include "vectorize/concat.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Most tests use two arrays of 8 entries, x and y, and evaluate at ct_u. A
   test owns one reference to each of its k nodes and releases them after the
   concatenator. */

#define CT_N_VARS 16

static const double ct_u[CT_N_VARS] = {0.3, 1.1,  -0.7, 2.0, 0.5,  -1.4, 0.9, 1.7,
                                       0.2, -0.6, 1.3,  0.8, -1.1, 0.4,  1.9, 0.6};

static expr *ct_x(void)
{
    return new_variable(8, 1, 0, CT_N_VARS);
}

static expr *ct_y(void)
{
    return new_variable(8, 1, 8, CT_N_VARS);
}

static expr *ct_entry(expr *array, int i)
{
    return new_index(array, 1, 1, &i, 1);
}

/* Returns the entries i and i + 1 of array as a node of shape (2, 1). */
static expr *ct_pair(expr *array, int i)
{
    int idx[2] = {i, i + 1};
    return new_index(array, 2, 1, idx, 2);
}

static expr *ct_const(double value, int n_vars)
{
    return new_parameter(1, 1, PARAM_FIXED, n_vars, &value);
}

static void ct_retain_all(expr **nodes, int k)
{
    for (int j = 0; j < k; j++)
    {
        expr_retain(nodes[j]);
    }
}

static void ct_free_all(expr **nodes, int k)
{
    for (int j = 0; j < k; j++)
    {
        free_expr(nodes[j]);
    }
}

/* Returns 1 if the values of z at u are the values of the k nodes at u, one
   node after the other. */
static int ct_values_match(expr *z, expr **nodes, int k, const double *u)
{
    int total = 0;
    for (int j = 0; j < k; j++)
    {
        total += nodes[j]->size;
    }
    if (z->size != total)
    {
        return 0;
    }
    double *got = (double *) malloc(total * sizeof(double));
    z->forward(z, u);
    memcpy(got, z->value, total * sizeof(double));
    int ok = 1;
    int offset = 0;
    for (int j = 0; j < k; j++)
    {
        nodes[j]->forward(nodes[j], u);
        for (int i = 0; i < nodes[j]->size; i++)
        {
            if (fabs(got[offset + i] - nodes[j]->value[i]) > 1e-12)
            {
                ok = 0;
            }
        }
        offset += nodes[j]->size;
    }
    free(got);
    return ok;
}

/* Returns 1 if z is an hstack of exactly the k nodes. */
static int ct_is_hstack_of(const expr *z, expr **nodes, int k)
{
    if (z->type != ATOM_HSTACK || ((const hstack_expr *) z)->n_args != k)
    {
        return 0;
    }
    return memcmp(((const hstack_expr *) z)->args, nodes, k * sizeof(expr *)) == 0;
}

/* cos(x[0]), ..., cos(x[7]) is cos(x); the first four are cos of one index
   node. */
const char *test_concat_elementwise_unary(void)
{
    expr *x = ct_x();
    expr *nodes[8];
    for (int j = 0; j < 8; j++)
    {
        nodes[j] = new_cos(ct_entry(x, j));
    }
    ct_retain_all(nodes, 8);
    Concatenator *c = new_concatenator();

    expr *all = concat_nodes(c, nodes, 8);
    mu_assert("all: a cos", all->type == ATOM_COS);
    mu_assert("all: of x itself", all->left == x);
    mu_assert("all: values", ct_values_match(all, nodes, 8, ct_u));

    expr *part = concat_nodes(c, nodes, 4);
    mu_assert("part: a cos", part->type == ATOM_COS);
    mu_assert("part: of an index", part->left->type == ATOM_INDEX);
    mu_assert("part: that reads x", part->left->left == x);
    mu_assert("part: values", ct_values_match(part, nodes, 4, ct_u));

    free_concatenator(c);
    ct_free_all(nodes, 8);
    return 0;
}

/* The atoms with a rebuild case of their own: multiply, add, neg, power. */
const char *test_concat_elementwise_binary(void)
{
    expr *x = ct_x();
    expr *y = ct_y();
    expr *mult[8];
    expr *add[8];
    expr *neg[8];
    expr *power[8];
    for (int j = 0; j < 8; j++)
    {
        mult[j] = new_elementwise_mult(ct_entry(x, j), ct_entry(y, j));
        add[j] = new_add(ct_entry(x, j), ct_entry(y, 7 - j));
        neg[j] = new_neg(ct_entry(y, j));
        power[j] = new_power(ct_entry(x, j), 3.0);
    }
    ct_retain_all(mult, 8);
    ct_retain_all(add, 8);
    ct_retain_all(neg, 8);
    ct_retain_all(power, 8);
    Concatenator *c = new_concatenator();

    expr *z = concat_nodes(c, mult, 8);
    mu_assert("multiply: atom", z->type == ATOM_MULTIPLY);
    mu_assert("multiply: of x and y", z->left == x && z->right == y);
    mu_assert("multiply: values", ct_values_match(z, mult, 8, ct_u));

    z = concat_nodes(c, add, 8);
    mu_assert("add: atom", z->type == ATOM_ADD);
    mu_assert("add: x is the left child", z->left == x);
    mu_assert("add: values", ct_values_match(z, add, 8, ct_u));

    z = concat_nodes(c, neg, 8);
    mu_assert("neg: atom", z->type == ATOM_NEG);
    mu_assert("neg: of y", z->left == y);
    mu_assert("neg: values", ct_values_match(z, neg, 8, ct_u));

    z = concat_nodes(c, power, 8);
    mu_assert("power: atom", z->type == ATOM_POWER);
    mu_assert("power: exponent", ((power_expr *) z)->p == 3.0);
    mu_assert("power: values", ct_values_match(z, power, 8, ct_u));

    free_concatenator(c);
    ct_free_all(mult, 8);
    ct_free_all(add, 8);
    ct_free_all(neg, 8);
    ct_free_all(power, 8);
    return 0;
}

/* Powers with different exponents are not one atom. */
const char *test_concat_power_exponents(void)
{
    expr *x = ct_x();
    expr *nodes[8];
    for (int j = 0; j < 8; j++)
    {
        nodes[j] = new_power(ct_entry(x, j), j < 4 ? 2.0 : 3.0);
    }
    ct_retain_all(nodes, 8);
    Concatenator *c = new_concatenator();

    mu_assert("no rule", try_concat_nodes(c, nodes, 8) == NULL);
    expr *z = concat_nodes(c, nodes, 8);
    mu_assert("an hstack of the nodes", ct_is_hstack_of(z, nodes, 8));
    mu_assert("values", ct_values_match(z, nodes, 8, ct_u));

    free_concatenator(c);
    ct_free_all(nodes, 8);
    return 0;
}

/* Entries of one array: the array, or one index node. */
const char *test_concat_index_one_array(void)
{
    expr *x = ct_x();
    expr *nodes[8];
    expr *reversed[8];
    for (int j = 0; j < 8; j++)
    {
        nodes[j] = ct_entry(x, j);
        reversed[7 - j] = nodes[j];
    }
    ct_retain_all(nodes, 8);
    expr_retain(x);
    Concatenator *c = new_concatenator();

    /* a node that existed already, from try_concat_nodes too */
    mu_assert("try: all entries in order are x", try_concat_nodes(c, nodes, 8) == x);
    mu_assert("all entries in order are x", concat_nodes(c, nodes, 8) == x);
    mu_assert("x: values", ct_values_match(x, nodes, 8, ct_u));

    expr *z = concat_nodes(c, reversed, 8);
    mu_assert("reversed: one index", z->type == ATOM_INDEX && z->left == x);
    mu_assert("reversed: values", ct_values_match(z, reversed, 8, ct_u));

    z = concat_nodes(c, nodes + 2, 3);
    mu_assert("part: one index", z->type == ATOM_INDEX && z->left == x);
    mu_assert("part: values", ct_values_match(z, nodes + 2, 3, ct_u));

    free_concatenator(c);
    ct_free_all(nodes, 8);
    free_expr(x);
    return 0;
}

/* Entries of two arrays: one index node for each long run. Scattered entries
   of large arrays fit no rule. */
const char *test_concat_index_two_arrays(void)
{
    expr *x = ct_x();
    expr *y = ct_y();
    expr *runs[8];
    for (int j = 0; j < 4; j++)
    {
        runs[j] = ct_entry(x, j);
        runs[4 + j] = ct_entry(y, j);
    }
    ct_retain_all(runs, 8);

    double u_large[200];
    for (int i = 0; i < 200; i++)
    {
        u_large[i] = 0.01 * i;
    }
    expr *a = new_variable(100, 1, 0, 200);
    expr *b = new_variable(100, 1, 100, 200);
    expr *scattered[8];
    for (int j = 0; j < 8; j++)
    {
        scattered[j] = ct_entry(j % 2 == 0 ? a : b, j);
    }
    ct_retain_all(scattered, 8);
    Concatenator *c = new_concatenator();

    expr *z = concat_nodes(c, runs, 8);
    mu_assert("runs: an hstack", z->type == ATOM_HSTACK);
    mu_assert("runs: of two pieces", ((hstack_expr *) z)->n_args == 2);
    expr *first = ((hstack_expr *) z)->args[0];
    expr *second = ((hstack_expr *) z)->args[1];
    mu_assert("runs: an index of x", first->type == ATOM_INDEX && first->left == x);
    mu_assert("runs: an index of y",
              second->type == ATOM_INDEX && second->left == y);
    mu_assert("runs: values", ct_values_match(z, runs, 8, ct_u));

    mu_assert("scattered: no rule", try_concat_nodes(c, scattered, 8) == NULL);
    z = concat_nodes(c, scattered, 8);
    mu_assert("scattered: an hstack of the nodes", ct_is_hstack_of(z, scattered, 8));
    mu_assert("scattered: values", ct_values_match(z, scattered, 8, u_large));

    free_concatenator(c);
    ct_free_all(runs, 8);
    ct_free_all(scattered, 8);
    return 0;
}

/* Constants become one constant. An updatable parameter is not merged. */
const char *test_concat_constants(void)
{
    expr *constants[8];
    expr *mixed[8];
    double updatable = 5.0;
    for (int j = 0; j < 8; j++)
    {
        constants[j] = ct_const(1.5 * j - 2.0, CT_N_VARS);
        mixed[j] = constants[j];
    }
    mixed[3] = new_parameter(1, 1, 0, CT_N_VARS, &updatable);
    ct_retain_all(constants, 8);
    expr_retain(mixed[3]);
    Concatenator *c = new_concatenator();

    expr *z = concat_nodes(c, constants, 8);
    mu_assert("one parameter", z->type == ATOM_PARAMETER);
    mu_assert("that is fixed", ((parameter_expr *) z)->param_id == PARAM_FIXED);
    mu_assert("values", ct_values_match(z, constants, 8, ct_u));

    mu_assert("updatable: no rule", try_concat_nodes(c, mixed, 8) == NULL);
    mu_assert("updatable first: no rule", try_concat_nodes(c, mixed + 3, 5) == NULL);
    z = concat_nodes(c, mixed, 8);
    mu_assert("updatable: an hstack of the nodes", ct_is_hstack_of(z, mixed, 8));

    free_concatenator(c);
    ct_free_all(constants, 8);
    free_expr(mixed[3]);
    return 0;
}

/* Full sums become one sum over the columns. Axis sums fit no rule. */
const char *test_concat_sums(void)
{
    expr *x = ct_x();
    expr *full[4];
    expr *axis[4];
    for (int j = 0; j < 4; j++)
    {
        full[j] = new_sum(ct_pair(x, 2 * j), -1);
        axis[j] = new_sum(ct_pair(x, 2 * j), 0);
    }
    ct_retain_all(full, 4);
    ct_retain_all(axis, 4);
    Concatenator *c = new_concatenator();

    expr *z = concat_nodes(c, full, 4);
    mu_assert("a sum", z->type == ATOM_SUM);
    mu_assert("over the columns", ((sum_expr *) z)->axis == 0);
    mu_assert("of a (2, 4) node", z->left->d1 == 2 && z->left->d2 == 4);
    mu_assert("values", ct_values_match(z, full, 4, ct_u));

    mu_assert("axis sums: no rule", try_concat_nodes(c, axis, 4) == NULL);
    z = concat_nodes(c, axis, 4);
    mu_assert("axis sums: an hstack of the nodes", ct_is_hstack_of(z, axis, 4));
    mu_assert("axis sums: values", ct_values_match(z, axis, 4, ct_u));

    free_concatenator(c);
    ct_free_all(full, 4);
    ct_free_all(axis, 4);
    return 0;
}

/* Multiplications by constants become one vector_mult. An updatable
   coefficient is not merged. */
const char *test_concat_const_mults(void)
{
    expr *x = ct_x();
    expr *scalar[8];
    expr *vector[4];
    expr *updatable[8];
    double coef[2];
    for (int j = 0; j < 8; j++)
    {
        scalar[j] = new_scalar_mult(ct_const(j + 2.0, CT_N_VARS), ct_entry(x, j));
        coef[0] = j + 0.5;
        updatable[j] =
            new_scalar_mult(new_parameter(1, 1, j, CT_N_VARS, coef), ct_entry(x, j));
    }
    for (int j = 0; j < 4; j++)
    {
        coef[0] = j + 1.0;
        coef[1] = -j - 2.0;
        vector[j] = new_vector_mult(
            new_parameter(2, 1, PARAM_FIXED, CT_N_VARS, coef), ct_pair(x, 2 * j));
    }
    ct_retain_all(scalar, 8);
    ct_retain_all(vector, 4);
    ct_retain_all(updatable, 8);
    Concatenator *c = new_concatenator();

    expr *z = concat_nodes(c, scalar, 8);
    mu_assert("scalar_mult: a vector_mult", z->type == ATOM_VECTOR_MULT);
    mu_assert("scalar_mult: of x", z->left == x);
    mu_assert("scalar_mult: values", ct_values_match(z, scalar, 8, ct_u));

    z = concat_nodes(c, vector, 4);
    mu_assert("vector_mult: a vector_mult", z->type == ATOM_VECTOR_MULT);
    mu_assert("vector_mult: of x", z->left == x);
    mu_assert("vector_mult: values", ct_values_match(z, vector, 4, ct_u));

    mu_assert("updatable: no rule", try_concat_nodes(c, updatable, 8) == NULL);
    z = concat_nodes(c, updatable, 8);
    mu_assert("updatable: an hstack of the nodes", ct_is_hstack_of(z, updatable, 8));
    mu_assert("updatable: values", ct_values_match(z, updatable, 8, ct_u));

    free_concatenator(c);
    ct_free_all(scalar, 8);
    ct_free_all(vector, 4);
    ct_free_all(updatable, 8);
    return 0;
}

/* One node k times: a broadcast if it is a scalar, else no rule. */
const char *test_concat_repeated_node(void)
{
    expr *x = ct_x();
    expr *entry = ct_entry(x, 5);
    expr *pair = ct_pair(x, 2);
    expr *entries[8];
    expr *pairs[8];
    for (int j = 0; j < 8; j++)
    {
        entries[j] = entry;
        pairs[j] = pair;
    }
    expr_retain(entry);
    expr_retain(pair);
    Concatenator *c = new_concatenator();

    expr *z = concat_nodes(c, entries, 8);
    mu_assert("scalar: a broadcast", z->type == ATOM_BROADCAST);
    mu_assert("scalar: of the node", z->left == entry);
    mu_assert("scalar: values", ct_values_match(z, entries, 8, ct_u));

    mu_assert("pair: no rule", try_concat_nodes(c, pairs, 8) == NULL);
    z = concat_nodes(c, pairs, 8);
    mu_assert("pair: an hstack of the nodes", ct_is_hstack_of(z, pairs, 8));
    mu_assert("pair: values", ct_values_match(z, pairs, 8, ct_u));

    free_concatenator(c);
    free_expr(entry);
    free_expr(pair);
    return 0;
}

/* k different nodes that compute the same scalar: the first one, broadcast. */
const char *test_concat_loop_invariant(void)
{
    expr *entry = ct_entry(ct_x(), 3);
    expr *coef = ct_const(2.5, CT_N_VARS);
    expr *cosines[8];
    expr *products[8];
    expr *scaled[8];
    for (int j = 0; j < 8; j++)
    {
        cosines[j] = new_cos(entry);
        products[j] = new_elementwise_mult(entry, coef);
        scaled[j] = new_scalar_mult(coef, entry);
    }
    ct_retain_all(cosines, 8);
    ct_retain_all(products, 8);
    ct_retain_all(scaled, 8);
    Concatenator *c = new_concatenator();

    expr *z = concat_nodes(c, cosines, 8);
    mu_assert("cos: a broadcast", z->type == ATOM_BROADCAST);
    mu_assert("cos: of the first node", z->left == cosines[0]);
    mu_assert("cos: values", ct_values_match(z, cosines, 8, ct_u));

    z = concat_nodes(c, products, 8);
    mu_assert("multiply: a broadcast", z->type == ATOM_BROADCAST);
    mu_assert("multiply: of the first node", z->left == products[0]);
    mu_assert("multiply: values", ct_values_match(z, products, 8, ct_u));

    z = concat_nodes(c, scaled, 8);
    mu_assert("scalar_mult: a broadcast", z->type == ATOM_BROADCAST);
    mu_assert("scalar_mult: of the first node", z->left == scaled[0]);
    mu_assert("scalar_mult: values", ct_values_match(z, scaled, 8, ct_u));

    free_concatenator(c);
    ct_free_all(cosines, 8);
    ct_free_all(products, 8);
    ct_free_all(scaled, 8);
    return 0;
}

/* Different atoms, or one atom with different shapes: no rule, so an hstack. */
const char *test_concat_no_rule(void)
{
    expr *x = ct_x();
    expr *atoms[8];
    expr *shapes[8];
    int idx[2] = {0, 1};
    for (int j = 0; j < 8; j++)
    {
        expr *entry = ct_entry(x, j);
        atoms[j] = j % 2 == 0 ? new_cos(entry) : new_sin(entry);
        shapes[j] = new_cos(j == 5 ? new_index(x, 1, 2, idx, 2) : entry);
    }
    ct_retain_all(atoms, 8);
    ct_retain_all(shapes, 8);
    Concatenator *c = new_concatenator();

    mu_assert("atoms: no rule", try_concat_nodes(c, atoms, 8) == NULL);
    expr *z = concat_nodes(c, atoms, 8);
    mu_assert("atoms: an hstack of the nodes", ct_is_hstack_of(z, atoms, 8));
    mu_assert("atoms: values", ct_values_match(z, atoms, 8, ct_u));

    mu_assert("shapes: no rule", try_concat_nodes(c, shapes, 8) == NULL);
    z = concat_nodes(c, shapes, 8);
    mu_assert("shapes: an hstack of the nodes", ct_is_hstack_of(z, shapes, 8));
    mu_assert("shapes: values", ct_values_match(z, shapes, 8, ct_u));

    free_concatenator(c);
    ct_free_all(atoms, 8);
    ct_free_all(shapes, 8);
    return 0;
}

/* The same pointers in the same order give the same node. Another order, or
   other nodes that look the same, give another node. */
const char *test_concat_same_nodes_same_result(void)
{
    expr *x = ct_x();
    expr *nodes[8];
    expr *copy[8];
    expr *reversed[8];
    expr *alike[8];
    expr *mixed[8];
    for (int j = 0; j < 8; j++)
    {
        nodes[j] = new_cos(ct_entry(x, j));
        alike[j] = new_cos(ct_entry(x, j));
        mixed[j] = j % 2 == 0 ? nodes[j] : alike[j]->left;
    }
    for (int j = 0; j < 8; j++)
    {
        copy[j] = nodes[j];
        reversed[7 - j] = nodes[j];
    }
    ct_retain_all(nodes, 8);
    ct_retain_all(alike, 8);
    Concatenator *c = new_concatenator();

    expr *z = concat_nodes(c, nodes, 8);
    mu_assert("asked again", concat_nodes(c, nodes, 8) == z);
    mu_assert("from another array", concat_nodes(c, copy, 8) == z);
    mu_assert("a prefix is another list", concat_nodes(c, nodes, 7) != z);

    expr *z_reversed = concat_nodes(c, reversed, 8);
    mu_assert("another order: another node", z_reversed != z);
    mu_assert("another order: values",
              ct_values_match(z_reversed, reversed, 8, ct_u));
    mu_assert("another order: asked again",
              concat_nodes(c, reversed, 8) == z_reversed);

    expr *z_alike = concat_nodes(c, alike, 8);
    mu_assert("nodes that look the same: another node", z_alike != z);
    mu_assert("nodes that look the same: asked again",
              concat_nodes(c, alike, 8) == z_alike);

    expr *z_mixed = concat_nodes(c, mixed, 8);
    mu_assert("no rule: an hstack", ct_is_hstack_of(z_mixed, mixed, 8));
    mu_assert("no rule: asked again", concat_nodes(c, mixed, 8) == z_mixed);

    mu_assert("one node is itself", concat_nodes(c, nodes + 3, 1) == nodes[3]);
    mu_assert("the first answer still holds", concat_nodes(c, nodes, 8) == z);

    free_concatenator(c);
    ct_free_all(nodes, 8);
    ct_free_all(alike, 8);
    return 0;
}

/* Enough lists to make the table grow several times. */
const char *test_concat_many_lists(void)
{
    enum
    {
        N = 300
    };
    expr *x = ct_x();
    expr *nodes[N + 1];
    expr *results[N];
    for (int j = 0; j <= N; j++)
    {
        nodes[j] = new_cos(new_exp(ct_entry(x, j % 8)));
    }
    ct_retain_all(nodes, N + 1);
    Concatenator *c = new_concatenator();

    for (int j = 0; j < N; j++)
    {
        results[j] = concat_nodes(c, nodes + j, 2);
    }
    for (int j = 0; j < N; j++)
    {
        mu_assert("the same node after the table grew",
                  concat_nodes(c, nodes + j, 2) == results[j]);
        mu_assert("a cos", results[j]->type == ATOM_COS);
    }
    mu_assert("values", ct_values_match(results[N - 1], nodes + N - 1, 2, ct_u));

    free_concatenator(c);
    ct_free_all(nodes, N + 1);
    return 0;
}

/* try_concat_nodes builds a new node each time. Only the concatenations of
   the children are remembered. */
const char *test_concat_try_is_not_remembered(void)
{
    expr *x = ct_x();
    expr *nodes[4];
    for (int j = 0; j < 4; j++)
    {
        nodes[j] = new_cos(ct_entry(x, j));
    }
    ct_retain_all(nodes, 4);
    Concatenator *c = new_concatenator();

    expr *first = try_concat_nodes(c, nodes, 4);
    expr *second = try_concat_nodes(c, nodes, 4);
    mu_assert("a cos", first->type == ATOM_COS && second->type == ATOM_COS);
    mu_assert("two nodes", first != second);
    mu_assert("that nobody owns", first->refcount == 0 && second->refcount == 0);
    mu_assert("over the same child", first->left == second->left);
    mu_assert("values", ct_values_match(first, nodes, 4, ct_u));

    expr *remembered = concat_nodes(c, nodes, 4);
    mu_assert("concat_nodes builds its own", remembered != first);
    mu_assert("and second", remembered != second);
    mu_assert("over the same child too", remembered->left == first->left);

    free_expr(first);
    free_expr(second);
    free_concatenator(c);
    ct_free_all(nodes, 4);
    return 0;
}

/* Two chains of 1100 nested cos. The rules are asked for the first 1000
   levels; what is left becomes an hstack, and that is remembered. */
const char *test_concat_depth_limit(void)
{
    enum
    {
        DEPTH = 1100,
        LIMIT = 1000
    };
    expr *x = ct_x();
    expr **a = (expr **) malloc((DEPTH + 1) * sizeof(expr *));
    expr **b = (expr **) malloc((DEPTH + 1) * sizeof(expr *));
    a[0] = ct_entry(x, 0);
    b[0] = ct_entry(x, 1);
    for (int i = 1; i <= DEPTH; i++)
    {
        a[i] = new_cos(a[i - 1]);
        b[i] = new_cos(b[i - 1]);
    }
    expr *tops[2] = {a[DEPTH], b[DEPTH]};
    expr *left[2] = {a[DEPTH - LIMIT], b[DEPTH - LIMIT]};
    expr *below[2] = {a[DEPTH - LIMIT - 1], b[DEPTH - LIMIT - 1]};
    ct_retain_all(tops, 2);
    Concatenator *c = new_concatenator();

    expr *z = concat_nodes(c, tops, 2);
    int n_cos = 0;
    expr *node = z;
    while (node->type == ATOM_COS)
    {
        node = node->left;
        n_cos++;
    }
    mu_assert("1000 levels of cos", n_cos == LIMIT);
    mu_assert("over an hstack of what is left", ct_is_hstack_of(node, left, 2));
    mu_assert("values", ct_values_match(z, tops, 2, ct_u));

    mu_assert("the hstack is remembered", concat_nodes(c, left, 2) == node);
    mu_assert("a rule fits one level down",
              concat_nodes(c, below, 2)->type == ATOM_COS);

    free_concatenator(c);
    ct_free_all(tops, 2);
    free(a);
    free(b);
    return 0;
}

/* The concatenator holds one reference to each node it remembers and none to
   the k nodes. */
const char *test_concat_references(void)
{
    expr *x = ct_x();
    expr *nodes[8];
    expr *entries[8];
    for (int j = 0; j < 8; j++)
    {
        entries[j] = ct_entry(x, j);
        nodes[j] = new_cos(entries[j]);
    }
    ct_retain_all(nodes, 8);
    int x_before = x->refcount;
    Concatenator *c = new_concatenator();

    expr *z = concat_nodes(c, nodes, 8);
    mu_assert("one reference to the result", z->refcount == 1);
    concat_nodes(c, nodes, 8);
    mu_assert("still one when asked again", z->refcount == 1);
    for (int j = 0; j < 8; j++)
    {
        mu_assert("none to the k nodes", nodes[j]->refcount == 1);
        mu_assert("none to their children", entries[j]->refcount == 1);
    }

    /* x is the remembered concatenation of the entries, and the child of z */
    mu_assert("the entries are x", concat_nodes(c, entries, 8) == x);
    mu_assert("two more references to x", x->refcount == x_before + 2);

    expr_retain(z);
    free_concatenator(c);
    mu_assert("the result is released", z->refcount == 1);
    mu_assert("x is released", x->refcount == x_before + 1);
    mu_assert("a retained result lives on", ct_values_match(z, nodes, 8, ct_u));

    free_expr(z);
    ct_free_all(nodes, 8);
    return 0;
}

#endif /* TEST_CONCAT_H */
