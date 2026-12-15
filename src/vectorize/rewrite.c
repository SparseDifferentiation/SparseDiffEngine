/*
 * Copyright 2026 Daniel Cederberg and William Zhang
 *
 * This file is part of the SparseDiffEngine project.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "atoms/affine.h"
#include "concat.h"
#include "graph.h"
#include "partition.h"
#include "sparsediff_linalg/tracked_alloc.h"
#include "utils.h"
#include "vectorize.h"
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

/* No node is destroyed while the pass runs: the graph holds every node it was
   given, replacement[] its entries and the concatenator what it built. */
typedef struct
{
    const Graph *graph;
    Concatenator *concat;
    expr **replacement; /* by id; set once, at the node's turn; holds one
                           reference to each entry */
    int n_merged;       /* items in the groups merged so far */
} Rewriter;

/* Returns one node for k items, or NULL to leave the items as they are. */
typedef expr *(*Merge_fn)(Concatenator *concat, expr **nodes, int k);

static bool is_zero_constant(const expr *node)
{
    if (!is_constant(node))
    {
        return false;
    }
    for (int i = 0; i < node->size; i++)
    {
        if (node->value[i] != 0.0)
        {
            return false;
        }
    }
    return true;
}

/* Points the child slots of node 'id' at the replacements of its children. */
static void redirect_children(Rewriter *rw, int id)
{
    expr *node = graph_node(rw->graph, id);
    int n_children;
    const int *child_ids = graph_child_ids(rw->graph, id, &n_children);
    for (int i = 0; i < n_children; i++)
    {
        if (child_ids[i] == 0)
        {
            continue;
        }
        expr **slot = child_slot(node, i);
        expr *old = *slot;
        expr *new = rw->replacement[child_ids[i]];
        if (new != old)
        {
            expr_retain(new);
            *slot = new;
            free_expr(old); /* the graph still holds it */
        }
    }
}

/* Writes the pieces of the n items to 'pieces': one node for each group that
   'merge' merges, and the items of every other group. Returns whether any
   merge succeeded. */
static bool merge_groups(Rewriter *rw, const Partition *partition, Merge_fn merge,
                         expr **items, int n, expr **pieces, int *n_pieces)
{
    expr **nodes = (expr **) sp_malloc((size_t) n * sizeof(expr *));
    bool merged = false;
    int n_out = 0;
    int n_groups = partition_n_groups(partition);
    for (int g = 0; g < n_groups; g++)
    {
        int k;
        const int *group = partition_group(partition, g, &k);
        for (int i = 0; i < k; i++)
        {
            nodes[i] = items[group[i]];
        }
        expr *z = k > 1 ? merge(rw->concat, nodes, k) : NULL;
        if (z != NULL)
        {
            pieces[n_out++] = z;
            merged = true;
            rw->n_merged += k;
            continue;
        }
        for (int i = 0; i < k; i++)
        {
            pieces[n_out++] = nodes[i];
        }
    }
    sp_free(nodes);
    *n_pieces = n_out;
    return merged;
}

/* Returns the sum of k terms of a sum as one node: the sum of their
   concatenation. The terms all have the shape of terms[0], and so has the
   result. */
static expr *sum_chain_terms(Concatenator *concat, expr **terms, int k)
{
    const expr *term = terms[0];
    expr *z = concat_nodes(concat, terms, k);
    if (term->size == 1)
    {
        return new_sum(z, -1);
    }
    z = new_sum(as_shape(z, term->size, k), 1);
    return new_reshape(z, term->d1, term->d2);
}

/* Returns k args of an hstack as one arg, or NULL if no rule fits them. The
   args all have the rows of args[0], and so has the result. */
static expr *concat_hstack_args(Concatenator *concat, expr **args, int k)
{
    int d1 = args[0]->d1;
    expr *z = try_concat_nodes(concat, args, k);
    return z != NULL ? as_shape(z, d1, z->size / d1) : NULL;
}

/* The sum that starts at node 'id': every group of terms becomes the sum of
   its concatenation. Returns the node if no group is merged. */
static expr *rewrite_chain(Rewriter *rw, int id, const int *term_ids, int n_terms)
{
    expr **terms = (expr **) sp_malloc((size_t) n_terms * sizeof(expr *));
    uint64_t *sig = (uint64_t *) sp_malloc((size_t) n_terms * sizeof(uint64_t));
    uint64_t *sources = (uint64_t *) sp_malloc((size_t) n_terms * sizeof(uint64_t));
    int n = 0;
    for (int i = 0; i < n_terms; i++)
    {
        expr *term = rw->replacement[term_ids[i]];
        if (is_zero_constant(term))
        {
            continue; /* the `total = 0` a loop starts from */
        }
        terms[n] = term;
        sig[n] = graph_sig(rw->graph, term_ids[i]);
        sources[n] = graph_sources(rw->graph, term_ids[i]);
        n++;
    }

    expr *sum = graph_node(rw->graph, id);
    if (n > 0)
    {
        Partition *partition = new_partition_free_order(sig, sources, n);
        expr **pieces = (expr **) sp_malloc((size_t) n * sizeof(expr *));
        int n_pieces;
        if (merge_groups(rw, partition, sum_chain_terms, terms, n, pieces,
                         &n_pieces))
        {
            sum = pieces[0];
            for (int i = 1; i < n_pieces; i++)
            {
                sum = new_add(sum, pieces[i]);
            }
        }
        sp_free(pieces);
        free_partition(partition);
    }
    sp_free(sources);
    sp_free(sig);
    sp_free(terms);
    return sum;
}

/* The hstack at node 'id': neighbouring args that a rule merges become one
   arg. Returns the node if nothing is merged, unless it has a single arg. */
static expr *rewrite_hstack(Rewriter *rw, int id)
{
    expr *node = graph_node(rw->graph, id);
    int n;
    const int *arg_ids = graph_child_ids(rw->graph, id, &n);
    expr **args = (expr **) sp_malloc((size_t) n * sizeof(expr *));
    expr **pieces = (expr **) sp_malloc((size_t) n * sizeof(expr *));
    uint64_t *sig = (uint64_t *) sp_malloc((size_t) n * sizeof(uint64_t));
    for (int i = 0; i < n; i++)
    {
        args[i] = rw->replacement[arg_ids[i]];
        sig[i] = graph_sig(rw->graph, arg_ids[i]);
    }
    Partition *partition = new_partition_fixed_order(sig, n);
    int n_pieces;
    bool merged =
        merge_groups(rw, partition, concat_hstack_args, args, n, pieces, &n_pieces);
    expr *replacement = node;
    if (n_pieces == 1)
    {
        replacement = pieces[0]; /* also an hstack of one arg: the arg */
    }
    else if (merged)
    {
        replacement = new_hstack(pieces, n_pieces, node->n_vars);
    }
    free_partition(partition);
    sp_free(sig);
    sp_free(pieces);
    sp_free(args);
    return replacement;
}

/* Sets the replacement of node 'id', whose children have theirs: the node
   itself with its children redirected, unless it starts a sum or is an hstack
   that is rewritten. An inner add of a sum is its own replacement. */
static void rewrite_node(Rewriter *rw, int id)
{
    expr *node = graph_node(rw->graph, id);
    expr *replacement = node;
    redirect_children(rw, id);
    int n_terms;
    const int *term_ids = graph_sum_term_ids(rw->graph, id, &n_terms);
    if (term_ids != NULL)
    {
        replacement = rewrite_chain(rw, id, term_ids, n_terms);
    }
    else if (node->type == ATOM_HSTACK)
    {
        replacement = rewrite_hstack(rw, id);
    }
    expr_retain(replacement);
    rw->replacement[id] = replacement;
}

/* Returns one root for the pieces of the n items: an index over the hstack of
   the pieces, which puts the rows back in the order of the items. order[q] is
   the item whose rows come q-th in the pieces. */
static expr *restore_row_order(expr **items, const int *order, int n, expr **pieces,
                               int n_pieces)
{
    int *row_of_item = (int *) sp_malloc((size_t) n * sizeof(int));
    int n_rows = 0;
    for (int i = 0; i < n; i++)
    {
        row_of_item[i] = n_rows;
        n_rows += items[i]->size;
    }
    int *rows = (int *) sp_malloc((size_t) n_rows * sizeof(int));
    int offset = 0;
    for (int q = 0; q < n; q++)
    {
        int size = items[order[q]]->size;
        for (int t = 0; t < size; t++)
        {
            rows[row_of_item[order[q]] + t] = offset + t;
        }
        offset += size;
    }
    expr **flat = (expr **) sp_malloc((size_t) n_pieces * sizeof(expr *));
    for (int p = 0; p < n_pieces; p++)
    {
        flat[p] = as_shape(pieces[p], 1, pieces[p]->size);
    }
    expr *stacked = new_hstack(flat, n_pieces, items[0]->n_vars);
    expr *root = new_index(stacked, n_rows, 1, rows, n_rows);
    sp_free(flat);
    sp_free(rows);
    sp_free(row_of_item);
    return root;
}

/* Writes the new roots to 'separate' and to the front of 'concat', and
   returns the new number of roots in 'concat': roots there that a rule merges
   become one root, wherever they are in the list. If that moves rows, 'concat'
   gets a single root with the rows in their old order. The roots of the graph
   are those of 'separate' followed by those of 'concat'. Takes no reference to
   the new roots. */
static int rewrite_roots(Rewriter *rw, expr **separate, int n_separate,
                         expr **concat, int n)
{
    for (int i = 0; i < n_separate; i++)
    {
        separate[i] = rw->replacement[graph_root_id(rw->graph, i)];
    }
    if (n == 0)
    {
        return 0;
    }
    expr **items = (expr **) sp_malloc((size_t) n * sizeof(expr *));
    expr **pieces = (expr **) sp_malloc((size_t) n * sizeof(expr *));
    uint64_t *sig = (uint64_t *) sp_malloc((size_t) n * sizeof(uint64_t));
    uint64_t *sources = (uint64_t *) sp_malloc((size_t) n * sizeof(uint64_t));
    for (int i = 0; i < n; i++)
    {
        int id = graph_root_id(rw->graph, n_separate + i);
        items[i] = rw->replacement[id];
        sig[i] = graph_sig(rw->graph, id);
        sources[i] = graph_sources(rw->graph, id);
    }
    Partition *partition = new_partition_free_order(sig, sources, n);
    int n_pieces;
    bool merged =
        merge_groups(rw, partition, try_concat_nodes, items, n, pieces, &n_pieces);

    /* the pieces hold the items in the order of the partition */
    int *order = (int *) sp_malloc((size_t) n * sizeof(int));
    bool in_order = true;
    int n_groups = partition_n_groups(partition);
    for (int g = 0, q = 0; g < n_groups; g++)
    {
        int k;
        const int *group = partition_group(partition, g, &k);
        for (int i = 0; i < k; i++, q++)
        {
            order[q] = group[i];
            in_order = in_order && group[i] == q;
        }
    }

    int n_out;
    if (!merged)
    {
        memcpy(concat, items, (size_t) n * sizeof(expr *));
        n_out = n;
    }
    else if (in_order)
    {
        memcpy(concat, pieces, (size_t) n_pieces * sizeof(expr *));
        n_out = n_pieces;
    }
    else
    {
        concat[0] = restore_row_order(items, order, n, pieces, n_pieces);
        n_out = 1;
    }
    sp_free(order);
    free_partition(partition);
    sp_free(sources);
    sp_free(sig);
    sp_free(pieces);
    sp_free(items);
    return n_out;
}

int vectorize_exprs(expr **separate, int n_separate, expr **concat, int n_concat,
                    int *n_merged)
{
    /* the graph takes one list of roots */
    int n_roots = n_separate + n_concat;
    expr **roots = (expr **) sp_malloc((size_t) n_roots * sizeof(expr *));
    if (n_separate > 0)
    {
        memcpy(roots, separate, (size_t) n_separate * sizeof(expr *));
    }
    if (n_concat > 0)
    {
        memcpy(roots + n_separate, concat, (size_t) n_concat * sizeof(expr *));
    }
    Graph *graph = new_graph(roots, n_roots);
    sp_free(roots);
    int n = graph_n_nodes(graph);
    Rewriter rw;
    rw.graph = graph;
    rw.concat = new_concatenator();
    rw.replacement = (expr **) sp_calloc((size_t) n + 1, sizeof(expr *));
    rw.n_merged = 0;

    /* children before parents */
    for (int id = 1; id <= n; id++)
    {
        rewrite_node(&rw, id);
    }
    int n_out = rewrite_roots(&rw, separate, n_separate, concat, n_concat);
    if (n_merged != NULL)
    {
        *n_merged = rw.n_merged;
    }

    /* the caller's references move from the roots it passed in to the roots
       it gets back */
    for (int i = 0; i < n_separate; i++)
    {
        expr_retain(separate[i]);
    }
    for (int i = 0; i < n_out; i++)
    {
        expr_retain(concat[i]);
    }
    for (int i = 0; i < n_roots; i++)
    {
        free_expr(graph_node(graph, graph_root_id(graph, i)));
    }

    /* the concatenator first: the nodes it was asked about must outlive it */
    free_concatenator(rw.concat);
    for (int id = n; id >= 1; id--)
    {
        free_expr(rw.replacement[id]);
    }
    sp_free(rw.replacement);
    free_graph(graph);
    return n_out;
}

expr *vectorize_expr(expr *root)
{
    vectorize_exprs(&root, 1, NULL, 0, NULL);
    return root;
}
