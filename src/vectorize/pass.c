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
#include "sparsediff_linalg/tracked_alloc.h"
#include "subexpr.h"
#include "vectorize.h"
#include "vectorize_internal.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* The pass over the graph: which nodes to merge (vectorize_exprs), and the
   concatenation of the nodes it merges (vec_concat). */

/* ------------------------------------------------------------------------
   The pass state: info[node->pass_id] for every node under the roots,
   numbered children first, a table of the concatenations built so far, and
   the list of the nodes the pass keeps alive (hold): the nodes under the
   roots, their replacements and every concatenation. Nothing is freed while
   the pass runs.
   ------------------------------------------------------------------------ */
typedef struct
{
    expr *node;
    expr *replacement;    /* the node's replacement (itself until it is rewritten) */
    uint64_t sig;         /* structure of the subtree: equal for isomorphic nodes */
    uint64_t sources;     /* the nodes that the subtree's index nodes read from */
    int n_parents;        /* references from other nodes' children, and from roots */
    bool in_parent_chain; /* an add that is part of its only parent's chain */
} Node_info;

/* One slot of the table of concatenations; nodes is NULL in an empty slot */
typedef struct
{
    expr **nodes; /* a copy of the k nodes */
    int k;
    uint64_t hash; /* of the k nodes */
    expr *concat;
} Concat_memo;

struct Pass
{
    Node_info *info; /* 1-based: the nodes under the roots */
    int n_info, cap_info;
    Concat_memo *memo; /* hash table; cap_memo is 0 or a power of two */
    int n_memo, cap_memo;
    expr **held; /* one reference to each, dropped when the pass ends */
    int n_held, cap_held;
    int depth; /* of the recursion in vec_concat */
};

/* room for element n of the array v */
static inline void *grow(void *v, int n, int *cap, size_t size)
{
    if (n < *cap)
    {
        return v;
    }
    *cap = 2 * n + 64;
    return sp_realloc(v, *cap * size);
}
#define PUSH(v, n, cap, x) ((v) = grow(v, n, &(cap), sizeof *(v)), (v)[(n)++] = (x))

/* Keep node alive until the pass ends. This is the only way the pass takes a
   reference for itself. */
static void hold(Pass *p, expr *node)
{
    expr_retain(node);
    PUSH(p->held, p->n_held, p->cap_held, node);
}

static uint64_t hash_combine(uint64_t h, uint64_t x)
{
    x *= 0x9E3779B97F4A7C15ull;
    x ^= x >> 29;
    h ^= x;
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 32;
    return h;
}

/* ------------------------------------------------------------------------
   The table of concatenations: a hash table with open addressing, keyed on
   the list of nodes that were concatenated (their addresses, in order)
   ------------------------------------------------------------------------ */
static uint64_t hash_nodes(expr **nodes, int k)
{
    uint64_t h = (uint64_t) k;
    for (int j = 0; j < k; j++)
    {
        h = hash_combine(h, (uint64_t) (uintptr_t) nodes[j]);
    }
    return h;
}

/* The slot of these k nodes: the one that holds them, or else the empty one
   where they go. The table is never full. */
static Concat_memo *memo_slot(const Pass *p, expr **nodes, int k, uint64_t hash)
{
    uint64_t mask = (uint64_t) p->cap_memo - 1;
    for (uint64_t i = hash & mask;; i = (i + 1) & mask)
    {
        Concat_memo *slot = &p->memo[i];
        if (slot->nodes == NULL)
        {
            return slot;
        }
        if (slot->hash == hash && slot->k == k &&
            memcmp(slot->nodes, nodes, k * sizeof(expr *)) == 0)
        {
            return slot;
        }
    }
}

/* double the table and move its entries to their new slots */
static void grow_memo(Pass *p)
{
    Concat_memo *old = p->memo;
    int old_cap = p->cap_memo;
    p->cap_memo = old_cap > 0 ? 2 * old_cap : 64;
    p->memo = (Concat_memo *) sp_calloc(p->cap_memo, sizeof(Concat_memo));
    for (int i = 0; i < old_cap; i++)
    {
        if (old[i].nodes != NULL)
        {
            *memo_slot(p, old[i].nodes, old[i].k, old[i].hash) = old[i];
        }
    }
    sp_free(old);
}

/* the concatenation of these k nodes, if it was built before */
static expr *find_concat(const Pass *p, expr **nodes, int k)
{
    if (p->n_memo == 0)
    {
        return NULL;
    }
    return memo_slot(p, nodes, k, hash_nodes(nodes, k))->concat;
}

/* Remember z as the concatenation of these k nodes, which is not in the table
   yet */
static void remember_concat(Pass *p, expr **nodes, int k, expr *z)
{
    if (2 * (p->n_memo + 1) > p->cap_memo)
    {
        grow_memo(p); /* keeps the table at most half full */
    }
    uint64_t hash = hash_nodes(nodes, k);
    Concat_memo *slot = memo_slot(p, nodes, k, hash);
    slot->nodes = (expr **) sp_malloc(k * sizeof(expr *));
    memcpy(slot->nodes, nodes, k * sizeof(expr *));
    slot->k = k;
    slot->hash = hash;
    slot->concat = z;
    hold(p, z);
    p->n_memo++;
}

/* ------------------------------------------------------------------------
   Concatenation
   ------------------------------------------------------------------------ */

/* vec_concat: what is the same for every kind of node. Look up a concatenation built
   before, try the rules (rules.c), fall back to an hstack, and remember the
   result. */

/* vec_concat recurses down the terms; below this depth it hstacks what is left */
#define MAX_CONCAT_DEPTH 1000

/* Each concatenation is built once, so shared subexpressions stay shared and the
   work follows the DAG, not its expansion */
expr *vec_concat(Pass *p, expr **nodes, int k)
{
    if (k == 1)
    {
        return nodes[0];
    }
    expr *z = find_concat(p, nodes, k);
    if (z != NULL)
    {
        return z;
    }
    p->depth++;
    if (p->depth <= MAX_CONCAT_DEPTH)
    {
        z = vec_try_concat(p, nodes, k);
    }
    p->depth--;
    if (z == NULL)
    {
        z = new_hstack(nodes, k, nodes[0]->n_vars);
    }
    remember_concat(p, nodes, k, z);
    return z;
}

/* ------------------------------------------------------------------------
   The pass
   ------------------------------------------------------------------------ */

/* The children the pass walks: an hstack's args, else left and right */
static int n_child_slots(const expr *node)
{
    return node->type == ATOM_HSTACK ? ((const hstack_expr *) node)->n_args : 2;
}

static expr **child_slot(expr *node, int i)
{
    if (node->type == ATOM_HSTACK)
    {
        return &((hstack_expr *) node)->args[i];
    }
    return i == 0 ? &node->left : &node->right;
}

/* Give node (whose children are numbered) its number and its Node_info:

   sig        hash of the subtree's structure: the atom's type, the shape and the
              children's signatures, but no data (indices, constants). The
              iterations of a loop therefore get equal signatures:
                  cos(x[3]), cos(x[7]), cos(y[2])    all equal
                  cos(x[3]), exp(x[3])               differ
              It only proposes what to merge; vec_try_concat looks at the
              nodes themselves before it merges them, so a collision costs
              nothing.

   sources    hash of the arrays that the subtree's index nodes read from. It
              separates cos(x[i]) from cos(y[i]), which have the same sig, so
              that each loop becomes a group of its own.

   n_parents  how many children slots point at the node (counted here, on
              the children). An add with one parent is part of that parent's
              chain. */
static void record_node(Pass *p, expr *node)
{
    uint64_t sig = hash_combine(0x243F6A8885A308D3ull, (uint64_t) node->type);
    sig = hash_combine(hash_combine(sig, (uint64_t) node->d1), (uint64_t) node->d2);
    uint64_t sources = 0;
    for (int i = 0, n_children = n_child_slots(node); i < n_children; i++)
    {
        expr *child = *child_slot(node, i);
        if (child == NULL)
        {
            continue;
        }
        Node_info *child_info = &p->info[child->pass_id];
        sig = hash_combine(sig, child_info->sig);
        sources = hash_combine(sources, child_info->sources);
        child_info->n_parents++;
    }
    if (node->type == ATOM_INDEX)
    {
        sources = (uint64_t) node->left->pass_id; /* the array it reads from */
    }
    p->info =
        (Node_info *) grow(p->info, p->n_info + 1, &p->cap_info, sizeof(Node_info));
    node->pass_id = ++p->n_info;
    Node_info *info = &p->info[node->pass_id];
    memset(info, 0, sizeof(Node_info));
    info->node = info->replacement = node;
    info->sig = sig;
    info->sources = sources;
    hold(p, node);
}

/* Record the nodes under root that are not recorded yet, children first. This
   is a depth-first walk with its own stack in place of recursion, because a
   chain of adds can be 1e5 deep. node->pass_id says how far a node is:
       0    not seen
      -1    on the stack, waiting for its children
      > 0   recorded (its number) */
static void number_nodes(Pass *p, expr *root)
{
    expr **stack = NULL;
    int n = 0, cap = 0;
    PUSH(stack, n, cap, root);
    while (n > 0)
    {
        expr *node = stack[n - 1];
        if (node->pass_id == 0)
        {
            /* first visit: leave it on the stack and put its children above */
            node->pass_id = -1;
            for (int i = 0, n_children = n_child_slots(node); i < n_children; i++)
            {
                expr *child = *child_slot(node, i);
                if (child != NULL && child->pass_id == 0)
                {
                    PUSH(stack, n, cap, child);
                }
            }
            continue;
        }
        /* second visit: everything above it is done, so its children are */
        n--;
        if (node->pass_id == -1)
        {
            record_node(p, node);
        }
        /* else it was pushed by two parents and recorded at the first pop */
    }
    sp_free(stack);
}

/* point a child slot at the child's replacement */
static void redirect_to_replacement(Pass *p, expr **slot)
{
    expr *old = *slot;
    if (old == NULL || p->info[old->pass_id].replacement == old)
    {
        return;
    }
    *slot = p->info[old->pass_id].replacement;
    expr_retain(*slot);
    free_expr(old); /* drops the slot's reference; the pass still holds old */
}

/* Replace every run of at least VECTORIZE_MIN_GROUP nodes of equal group
   by its concatenation (when `always` is false, only if a rule applies). Returns the
   new length. */
static int concat_runs(Pass *p, expr **nodes, const uint64_t *group, int n,
                       bool always)
{
    int n_out = 0;
    for (int start = 0, end; start < n; start = end)
    {
        /* [start, end): the run of nodes in the group of nodes[start] */
        end = start + 1;
        while (end < n && group[end] == group[start])
        {
            end++;
        }
        int k = end - start;
        expr *z = NULL;
        if (k >= VECTORIZE_MIN_GROUP && always)
        {
            z = vec_concat(p, nodes + start, k);
        }
        else if (k >= VECTORIZE_MIN_GROUP)
        {
            z = vec_try_concat(p, nodes + start, k);
        }
        if (z != NULL)
        {
            nodes[n_out++] = z;
            continue;
        }
        for (int i = start; i < end; i++)
        {
            nodes[n_out++] = nodes[i];
        }
    }
    return n_out;
}

typedef struct
{
    uint64_t sig, sources;
    uint64_t group; /* set by group_terms */
    int pos;
    expr *node;
} Chain_term;

static int by_sig_sources_pos(const void *pa, const void *pb)
{
    const Chain_term *a = (const Chain_term *) pa, *b = (const Chain_term *) pb;
    if (a->sig != b->sig)
    {
        return a->sig < b->sig ? -1 : 1;
    }
    if (a->sources != b->sources)
    {
        return a->sources < b->sources ? -1 : 1;
    }
    return a->pos - b->pos;
}

static int by_group_sources_pos(const void *pa, const void *pb)
{
    const Chain_term *a = (const Chain_term *) pa, *b = (const Chain_term *) pb;
    if (a->group != b->group)
    {
        return a->group < b->group ? -1 : 1;
    }
    if (a->sources != b->sources)
    {
        return a->sources < b->sources ? -1 : 1;
    }
    return a->pos - b->pos;
}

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

/* The terms of the chain under head (its children that are not inner adds),
   in source order, each redirected to its replacement. Constant zeros are left
   out: they only matter if the chain is rewritten, and then they add nothing. */
static Chain_term *collect_chain_terms(Pass *p, expr *head, int *n_terms)
{
    expr ***stack = NULL;
    Chain_term *terms = NULL;
    int n_stack = 0, cap_stack = 0, n = 0, cap = 0;
    PUSH(stack, n_stack, cap_stack, &head->right);
    PUSH(stack, n_stack, cap_stack, &head->left);
    while (n_stack > 0)
    {
        expr **slot = stack[--n_stack];
        const Node_info *info = &p->info[(*slot)->pass_id];
        if (info->in_parent_chain)
        {
            PUSH(stack, n_stack, cap_stack, &(*slot)->right);
            PUSH(stack, n_stack, cap_stack, &(*slot)->left);
            continue;
        }
        redirect_to_replacement(p, slot);
        if (is_zero_constant(*slot))
        {
            continue; /* the `total = 0` a loop starts from */
        }
        terms = (Chain_term *) grow(terms, n, &cap, sizeof(Chain_term));
        terms[n].sig = info->sig;
        terms[n].sources = info->sources;
        terms[n].pos = n;
        terms[n++].node = *slot;
    }
    sp_free(stack);
    *n_terms = n;
    return terms;
}

/* Sort the terms into groups and set each term's group: the terms of one
   signature that read the same arrays, if there are enough of them, and the
   signature's other terms together. A group is named by the position of its
   first term, which keeps the order of the sum independent of hash values. */
static void group_terms(Chain_term *terms, int n)
{
    qsort(terms, n, sizeof(Chain_term), by_sig_sources_pos);
    for (int sig_start = 0, sig_end; sig_start < n; sig_start = sig_end)
    {
        /* [sig_start, sig_end): the terms of one signature */
        sig_end = sig_start + 1;
        while (sig_end < n && terms[sig_end].sig == terms[sig_start].sig)
        {
            sig_end++;
        }
        int rest_pos = n; /* first position among the small runs */
        for (int src_start = sig_start, src_end; src_start < sig_end;
             src_start = src_end)
        {
            /* [src_start, src_end): those of them that read the same arrays */
            src_end = src_start + 1;
            while (src_end < sig_end &&
                   terms[src_end].sources == terms[src_start].sources)
            {
                src_end++;
            }
            bool own_group = src_end - src_start >= VECTORIZE_MIN_GROUP;
            if (!own_group && terms[src_start].pos < rest_pos)
            {
                rest_pos = terms[src_start].pos;
            }
            for (int i = src_start; i < src_end; i++)
            {
                terms[i].group =
                    own_group ? (uint64_t) terms[src_start].pos : (uint64_t) n;
            }
        }
        for (int i = sig_start; i < sig_end; i++)
        {
            if (terms[i].group == (uint64_t) n)
            {
                terms[i].group = (uint64_t) rest_pos;
            }
        }
    }
    qsort(terms, n, sizeof(Chain_term), by_group_sources_pos);
}

/* A chain of adds: every large enough group of isomorphic terms becomes the
   sum of its concatenation. Returns head when there is no such group. */
static expr *rewrite_chain(Pass *p, expr *head)
{
    int n;
    Chain_term *terms = collect_chain_terms(p, head, &n);
    group_terms(terms, n);
    expr **nodes = (expr **) sp_malloc(n * sizeof(expr *));
    uint64_t *group = (uint64_t *) sp_malloc(n * sizeof(uint64_t));
    for (int i = 0; i < n; i++)
    {
        nodes[i] = terms[i].node;
        group[i] = terms[i].group;
    }
    int n_out = concat_runs(p, nodes, group, n, true);
    expr *sum = head;
    for (int i = 0; i < n_out && n_out < n; i++)
    {
        /* a term has the chain's size; a concatenation of k terms has k times that
         */
        expr *z = nodes[i];
        int k = z->size / head->size;
        if (k > 1 && head->size == 1)
        {
            z = new_sum(z, -1);
        }
        else if (k > 1)
        {
            /* the sum of the blocks, as a node of the blocks' shape */
            z = new_sum(as_shape(z, head->size, k), 1);
            z = new_reshape(z, head->d1, head->d2);
        }
        sum = i > 0 ? new_add(sum, z) : z;
    }
    sp_free(group);
    sp_free(nodes);
    sp_free(terms);
    return sum;
}

/* hstack: merge the runs of isomorphic args */
static expr *rewrite_hstack(Pass *p, expr *node)
{
    hstack_expr *hs = (hstack_expr *) node;
    int n = hs->n_args;
    uint64_t *sig = (uint64_t *) sp_malloc(n * sizeof(uint64_t));
    expr **pieces = (expr **) sp_malloc(n * sizeof(expr *));
    for (int i = 0; i < n; i++)
    {
        sig[i] = p->info[hs->args[i]->pass_id].sig;
        redirect_to_replacement(p, &hs->args[i]);
        pieces[i] = hs->args[i];
    }
    int n_out = concat_runs(p, pieces, sig, n, false);
    for (int i = 0; i < n_out && n_out < n; i++)
    {
        pieces[i] = as_shape(pieces[i], node->d1, pieces[i]->size / node->d1);
    }
    expr *replacement = node;
    if (n_out == 1)
    {
        replacement = pieces[0];
    }
    else if (n_out < n)
    {
        replacement = new_hstack(pieces, n_out, node->n_vars);
    }
    sp_free(pieces);
    sp_free(sig);
    return replacement;
}

/* ------------------------------------------------------------------------
   The steps of the pass, in the order vectorize_exprs runs them
   ------------------------------------------------------------------------ */

/* Number the nodes under the roots and fill in their Node_info. A root counts
   as a parent of its node. */
static void number_roots(Pass *p, expr **roots, int n_roots)
{
    for (int i = 0; i < n_roots; i++)
    {
        number_nodes(p, roots[i]);
    }
    for (int i = 0; i < n_roots; i++)
    {
        p->info[roots[i]->pass_id].n_parents++;
    }
}

/* Find the chains of adds: an add whose only parent is an add belongs to that
   parent's chain; a shared add starts its own chain */
static void mark_chains(Pass *p)
{
    for (int i = 1; i <= p->n_info; i++)
    {
        expr *node = p->info[i].node;
        if (node->type == ATOM_ADD)
        {
            Node_info *left = &p->info[node->left->pass_id];
            Node_info *right = &p->info[node->right->pass_id];
            left->in_parent_chain =
                left->node->type == ATOM_ADD && left->n_parents == 1;
            right->in_parent_chain =
                right->node->type == ATOM_ADD && right->n_parents == 1;
        }
    }
}

/* The replacement of node, whose children have their replacements: node itself,
   with its children redirected, unless it is the head of a chain or an hstack
   that is rewritten */
static expr *rewrite_node(Pass *p, expr *node)
{
    if (node->type == ATOM_ADD)
    {
        return rewrite_chain(p, node);
    }
    if (node->type == ATOM_HSTACK)
    {
        return rewrite_hstack(p, node);
    }
    redirect_to_replacement(p, &node->left);
    redirect_to_replacement(p, &node->right);
    return node;
}

/* Give every node its replacement. Children first: a node's children are final
   when it is rewritten. */
static void rewrite_nodes(Pass *p)
{
    for (int i = 1; i <= p->n_info; i++)
    {
        if (p->info[i].in_parent_chain)
        {
            continue; /* rewritten with its chain's head */
        }
        expr *node = p->info[i].node;
        expr *replacement = rewrite_node(p, node);
        p->info[i].replacement = replacement;
        if (replacement != node)
        {
            hold(p, replacement);
        }
    }
}

/* Put each root's replacement in its place. The roots after the first
   n_separate are a concatenation: runs of isomorphic ones are merged. Returns
   the new number of roots. */
static int replace_roots(Pass *p, expr **roots, int n_roots, int n_separate)
{
    uint64_t *sig = (uint64_t *) sp_malloc(n_roots * sizeof(uint64_t));
    for (int i = 0; i < n_roots; i++)
    {
        sig[i] = p->info[roots[i]->pass_id].sig;
        roots[i] = p->info[roots[i]->pass_id].replacement;
    }
    int n_out = n_separate + concat_runs(p, roots + n_separate, sig + n_separate,
                                         n_roots - n_separate, false);
    sp_free(sig);
    return n_out;
}

/* Clear the numbering, then drop the pass's references, which frees what was
   replaced and what the pass built and did not use */
static void end_pass(Pass *p)
{
    for (int i = 1; i <= p->n_info; i++)
    {
        p->info[i].node->pass_id = 0;
    }
    for (int i = 0; i < p->cap_memo; i++)
    {
        sp_free(p->memo[i].nodes);
    }
    for (int i = 0; i < p->n_held; i++)
    {
        free_expr(p->held[i]);
    }
    sp_free(p->held);
    sp_free(p->memo);
    sp_free(p->info);
}

int vectorize_exprs(expr **roots, int n_roots, int n_separate)
{
    Pass p = {0};
    number_roots(&p, roots, n_roots);
    mark_chains(&p);
    rewrite_nodes(&p);
    int n_out = replace_roots(&p, roots, n_roots, n_separate);
    for (int i = 0; i < n_out; i++)
    {
        expr_retain(roots[i]); /* the caller's reference to the new root */
    }
    end_pass(&p);
    return n_out;
}

expr *vectorize_expr(expr *root)
{
    vectorize_exprs(&root, 1, 1);
    return root;
}
