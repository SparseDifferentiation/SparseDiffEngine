#ifndef TEST_GRAPH_H
#define TEST_GRAPH_H

#include "atoms/affine.h"
#include "atoms/elementwise_full_dom.h"
#include "expr.h"
#include "minunit.h"
#include "vectorize/graph.h"
#include <stdint.h>

/* The tests use two arrays of 8 entries, x and y. An entry is a scalar index
   node, as the Python frontend emits it. */

static expr *gt_x(void)
{
    return new_variable(8, 1, 0, 16);
}

static expr *gt_y(void)
{
    return new_variable(8, 1, 8, 16);
}

static expr *gt_entry(expr *array, int i)
{
    return new_index(array, 1, 1, &i, 1);
}

/* Returns the id of node, or 0 if the graph does not have it. */
static int gt_id(const Graph *graph, const expr *node)
{
    for (int id = 1; id <= graph_n_nodes(graph); id++)
    {
        if (graph_node(graph, id) == node)
        {
            return id;
        }
    }
    return 0;
}

/* Returns 1 if the terms of the sum that starts at head are the n given nodes,
   in this order. */
static int gt_terms_are(const Graph *graph, const expr *head, expr **terms, int n)
{
    int n_terms;
    const int *ids = graph_sum_term_ids(graph, gt_id(graph, head), &n_terms);
    if (ids == NULL || n_terms != n)
    {
        return 0;
    }
    for (int i = 0; i < n; i++)
    {
        if (graph_node(graph, ids[i]) != terms[i])
        {
            return 0;
        }
    }
    return 1;
}

/* Returns 1 if no sum starts at node. */
static int gt_starts_no_sum(const Graph *graph, const expr *node)
{
    int n_terms;
    return graph_sum_term_ids(graph, gt_id(graph, node), &n_terms) == NULL &&
           n_terms == 0;
}

/* cos(x[0]) + cos(x[1]): the right child is numbered before the left one, and
   every child before its parent. */
const char *test_graph_numbering(void)
{
    expr *x = gt_x();
    expr *entry0 = gt_entry(x, 0);
    expr *entry1 = gt_entry(x, 1);
    expr *cos0 = new_cos(entry0);
    expr *cos1 = new_cos(entry1);
    expr *root = new_add(cos0, cos1);
    expr_retain(root);

    Graph *graph = new_graph(&root, 1);
    mu_assert("6 nodes", graph_n_nodes(graph) == 6);
    mu_assert("x is node 1", graph_node(graph, 1) == x);
    mu_assert("x[1] is node 2", graph_node(graph, 2) == entry1);
    mu_assert("cos(x[1]) is node 3", graph_node(graph, 3) == cos1);
    mu_assert("x[0] is node 4", graph_node(graph, 4) == entry0);
    mu_assert("cos(x[0]) is node 5", graph_node(graph, 5) == cos0);
    mu_assert("the add is node 6", graph_node(graph, 6) == root);
    mu_assert("the root is node 6", graph_root_id(graph, 0) == 6);

    free_graph(graph);
    free_expr(root);
    return 0;
}

/* A root passed twice, and a root that shares nodes with another one. */
const char *test_graph_roots(void)
{
    expr *entry = gt_entry(gt_x(), 0);
    expr *roots[3];
    roots[0] = new_cos(entry);
    roots[1] = new_exp(entry);
    roots[2] = roots[0];
    expr_retain(roots[0]);
    expr_retain(roots[1]);

    Graph *graph = new_graph(roots, 3);
    mu_assert("4 nodes", graph_n_nodes(graph) == 4);
    mu_assert("the first root is node 3", graph_root_id(graph, 0) == 3);
    mu_assert("the second root is node 4", graph_root_id(graph, 1) == 4);
    mu_assert("the third root is node 3", graph_root_id(graph, 2) == 3);
    mu_assert("node 3 is cos", graph_node(graph, 3) == roots[0]);
    mu_assert("node 4 is exp", graph_node(graph, 4) == roots[1]);

    free_graph(graph);
    free_expr(roots[0]);
    free_expr(roots[1]);
    return 0;
}

/* One id per child slot, 0 for an empty slot. */
const char *test_graph_child_ids(void)
{
    expr *x = gt_x();
    expr *args[3] = {gt_entry(x, 0), gt_entry(x, 1), gt_entry(x, 2)};
    expr *roots[2];
    roots[0] = new_hstack(args, 3, 16);
    roots[1] = new_add(new_cos(args[0]), args[1]);
    expr_retain(roots[0]);
    expr_retain(roots[1]);

    /* x = 1, x[2] = 2, x[1] = 3, x[0] = 4, hstack = 5, cos = 6, add = 7 */
    Graph *graph = new_graph(roots, 2);
    int n_children;
    const int *ids = graph_child_ids(graph, 5, &n_children);
    mu_assert("an hstack has a slot per arg", n_children == 3);
    mu_assert("the args of the hstack", ids[0] == 4 && ids[1] == 3 && ids[2] == 2);
    ids = graph_child_ids(graph, 7, &n_children);
    mu_assert("an add has two slots", n_children == 2);
    mu_assert("the children of the add", ids[0] == 6 && ids[1] == 3);
    ids = graph_child_ids(graph, 6, &n_children);
    mu_assert("cos has two slots", n_children == 2);
    mu_assert("the right slot of cos is empty", ids[0] == 4 && ids[1] == 0);
    ids = graph_child_ids(graph, 1, &n_children);
    mu_assert("a variable has two slots", n_children == 2);
    mu_assert("the slots of a variable are empty", ids[0] == 0 && ids[1] == 0);

    free_graph(graph);
    free_expr(roots[0]);
    free_expr(roots[1]);
    return 0;
}

/* The sig depends on the atoms and the shapes, not on the indices. */
const char *test_graph_sig(void)
{
    expr *x = gt_x();
    int pair[2] = {0, 1};
    expr *roots[5];
    roots[0] = new_cos(gt_entry(x, 0));
    roots[1] = new_cos(gt_entry(x, 7));
    roots[2] = new_exp(gt_entry(x, 0));
    roots[3] = new_index(x, 2, 1, pair, 2);
    roots[4] = new_index(x, 1, 2, pair, 2);
    for (int i = 0; i < 5; i++)
    {
        expr_retain(roots[i]);
    }

    Graph *graph = new_graph(roots, 5);
    uint64_t sig[5];
    for (int i = 0; i < 5; i++)
    {
        sig[i] = graph_sig(graph, graph_root_id(graph, i));
    }
    mu_assert("the index is not part of the sig", sig[0] == sig[1]);
    mu_assert("the atom is part of the sig", sig[0] != sig[2]);
    mu_assert("the shape is part of the sig", sig[3] != sig[4]);

    free_graph(graph);
    for (int i = 0; i < 5; i++)
    {
        free_expr(roots[i]);
    }
    return 0;
}

/* The sources tell the arrays apart, and the sig does not. */
const char *test_graph_sources(void)
{
    expr *x = gt_x();
    expr *y = gt_y();
    expr *roots[5];
    roots[0] = gt_entry(x, 0);
    roots[1] = gt_entry(x, 7);
    roots[2] = gt_entry(y, 0);
    roots[3] = new_cos(roots[0]);
    roots[4] = new_cos(roots[2]);
    for (int i = 0; i < 5; i++)
    {
        expr_retain(roots[i]);
    }

    Graph *graph = new_graph(roots, 5);
    uint64_t sources[5];
    for (int i = 0; i < 5; i++)
    {
        sources[i] = graph_sources(graph, graph_root_id(graph, i));
    }
    mu_assert("the sources of an index node are the id of its array",
              sources[0] == (uint64_t) gt_id(graph, x) &&
                  sources[2] == (uint64_t) gt_id(graph, y));
    mu_assert("entries of one array have the same sources",
              sources[0] == sources[1]);
    mu_assert("entries of two arrays differ in sources", sources[0] != sources[2]);
    mu_assert("cos(x[0]) and cos(y[0]) have the same sig",
              graph_sig(graph, graph_root_id(graph, 3)) ==
                  graph_sig(graph, graph_root_id(graph, 4)));
    mu_assert("cos(x[0]) and cos(y[0]) differ in sources", sources[3] != sources[4]);

    free_graph(graph);
    for (int i = 0; i < 5; i++)
    {
        free_expr(roots[i]);
    }
    return 0;
}

/* ((a + b) + c) + d */
const char *test_graph_sum_terms_left_deep(void)
{
    expr *x = gt_x();
    expr *terms[4] = {gt_entry(x, 0), gt_entry(x, 1), gt_entry(x, 2),
                      gt_entry(x, 3)};
    expr *ab = new_add(terms[0], terms[1]);
    expr *abc = new_add(ab, terms[2]);
    expr *root = new_add(abc, terms[3]);
    expr_retain(root);

    Graph *graph = new_graph(&root, 1);
    mu_assert("the terms are a, b, c, d", gt_terms_are(graph, root, terms, 4));
    mu_assert("no sum starts at an inner add",
              gt_starts_no_sum(graph, ab) && gt_starts_no_sum(graph, abc));
    mu_assert("no sum starts at a term", gt_starts_no_sum(graph, terms[0]));
    mu_assert("no sum starts at a variable", gt_starts_no_sum(graph, x));

    free_graph(graph);
    free_expr(root);
    return 0;
}

/* a + (b + (c + d)) and (a + b) + (c + d) */
const char *test_graph_sum_terms_other_nestings(void)
{
    expr *x = gt_x();
    expr *terms[4] = {gt_entry(x, 0), gt_entry(x, 1), gt_entry(x, 2),
                      gt_entry(x, 3)};
    expr *cd = new_add(terms[2], terms[3]);
    expr *roots[2];
    roots[0] = new_add(terms[0], new_add(terms[1], cd));
    roots[1] = new_add(new_add(terms[0], terms[1]), new_add(terms[2], terms[3]));
    expr_retain(roots[0]);
    expr_retain(roots[1]);

    Graph *graph = new_graph(roots, 2);
    mu_assert("right deep: the terms are a, b, c, d",
              gt_terms_are(graph, roots[0], terms, 4));
    mu_assert("right deep: no sum starts at an inner add",
              gt_starts_no_sum(graph, cd));
    mu_assert("balanced: the terms are a, b, c, d",
              gt_terms_are(graph, roots[1], terms, 4));

    free_graph(graph);
    free_expr(roots[0]);
    free_expr(roots[1]);
    return 0;
}

/* s + s with s = a + b: s has two parents, one per child slot. */
const char *test_graph_sum_terms_shared_add(void)
{
    expr *x = gt_x();
    expr *ab[2] = {gt_entry(x, 0), gt_entry(x, 1)};
    expr *s = new_add(ab[0], ab[1]);
    expr *ss[2] = {s, s};
    expr *root = new_add(s, s);
    expr_retain(root);

    Graph *graph = new_graph(&root, 1);
    mu_assert("the terms of s + s are s and s", gt_terms_are(graph, root, ss, 2));
    mu_assert("s starts a sum of its own", gt_terms_are(graph, s, ab, 2));

    free_graph(graph);
    free_expr(root);
    return 0;
}

/* s = a + b is a root and a child of the root s + c. */
const char *test_graph_sum_terms_root_add(void)
{
    expr *x = gt_x();
    expr *ab[2] = {gt_entry(x, 0), gt_entry(x, 1)};
    expr *s = new_add(ab[0], ab[1]);
    expr *sc[2] = {s, gt_entry(x, 2)};
    expr *roots[2];
    roots[0] = new_add(sc[0], sc[1]);
    roots[1] = s;
    expr_retain(roots[0]);
    expr_retain(roots[1]);

    Graph *graph = new_graph(roots, 2);
    mu_assert("the terms of s + c are s and c",
              gt_terms_are(graph, roots[0], sc, 2));
    mu_assert("the root s starts a sum of its own", gt_terms_are(graph, s, ab, 2));

    free_graph(graph);
    free_expr(roots[0]);
    free_expr(roots[1]);
    return 0;
}

/* An add whose only parent is not an add: cos(a + b) + c and
   hstack(c + d, a). */
const char *test_graph_sum_terms_other_parent(void)
{
    expr *x = gt_x();
    expr *ab[2] = {gt_entry(x, 0), gt_entry(x, 1)};
    expr *cd[2] = {gt_entry(x, 2), gt_entry(x, 3)};
    expr *under_cos = new_add(ab[0], ab[1]);
    expr *under_hstack = new_add(cd[0], cd[1]);
    expr *cos_c[2] = {new_cos(under_cos), cd[0]};
    expr *args[2] = {under_hstack, ab[0]};
    expr *roots[2];
    roots[0] = new_add(cos_c[0], cos_c[1]);
    roots[1] = new_hstack(args, 2, 16);
    expr_retain(roots[0]);
    expr_retain(roots[1]);

    Graph *graph = new_graph(roots, 2);
    mu_assert("the terms of cos(a + b) + c",
              gt_terms_are(graph, roots[0], cos_c, 2));
    mu_assert("the add under cos starts a sum",
              gt_terms_are(graph, under_cos, ab, 2));
    mu_assert("the add under the hstack starts a sum",
              gt_terms_are(graph, under_hstack, cd, 2));
    mu_assert("no sum starts at an hstack", gt_starts_no_sum(graph, roots[1]));

    free_graph(graph);
    free_expr(roots[0]);
    free_expr(roots[1]);
    return 0;
}

/* The graph holds one reference to every node and leaves pass_id at 0. */
const char *test_graph_references(void)
{
    expr *x = gt_x();
    expr *nodes[6];
    nodes[0] = x;
    nodes[1] = gt_entry(x, 0);
    nodes[2] = gt_entry(x, 1);
    nodes[3] = new_cos(nodes[1]);
    nodes[4] = new_cos(nodes[2]);
    nodes[5] = new_add(nodes[3], nodes[4]);
    expr_retain(nodes[5]);
    int refcount[6];
    for (int i = 0; i < 6; i++)
    {
        refcount[i] = nodes[i]->refcount;
    }

    Graph *graph = new_graph(&nodes[5], 1);
    for (int i = 0; i < 6; i++)
    {
        mu_assert("new_graph retains every node",
                  nodes[i]->refcount == refcount[i] + 1);
        mu_assert("new_graph resets pass_id", nodes[i]->pass_id == 0);
    }
    free_graph(graph);
    for (int i = 0; i < 6; i++)
    {
        mu_assert("free_graph releases every node",
                  nodes[i]->refcount == refcount[i]);
    }

    free_expr(nodes[5]);
    return 0;
}

/* A left-deep chain of 100,000 adds over a and b in turn. */
const char *test_graph_deep_chain(void)
{
    int n_adds = 100000;
    expr *x = gt_x();
    expr *a = gt_entry(x, 0);
    expr *b = gt_entry(x, 1);
    expr *root = a;
    for (int i = 1; i <= n_adds; i++)
    {
        root = new_add(root, i % 2 == 1 ? b : a);
    }
    expr_retain(root);

    Graph *graph = new_graph(&root, 1);
    mu_assert("x, a, b and the adds", graph_n_nodes(graph) == n_adds + 3);
    int n_terms;
    const int *ids = graph_sum_term_ids(graph, graph_root_id(graph, 0), &n_terms);
    mu_assert("the root starts the sum", ids != NULL);
    mu_assert("a term more than adds", n_terms == n_adds + 1);
    for (int i = 0; i < n_terms; i++)
    {
        mu_assert("the terms are a and b in turn",
                  graph_node(graph, ids[i]) == (i % 2 == 1 ? b : a));
    }

    free_graph(graph);
    free_expr(root);
    return 0;
}

#endif /* TEST_GRAPH_H */
