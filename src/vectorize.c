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
#include "vectorize.h"
#include "atoms/affine.h"
#include "sparsediff_linalg/tracked_alloc.h"
#include "subexpr.h"
#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------------
   Memo: the pass state lives in the nodes (vt_* fields of expr), tagged with
   the epoch of the running pass so stale state from an earlier pass (or the
   zero state of a fresh node) is reset on first touch. Nothing is freed while
   the pass runs (releases are deferred), so every touched node stays valid.
   ------------------------------------------------------------------------ */
typedef struct
{
    uint32_t epoch;
    expr **released; /* old children to free_expr once the walk is done */
    int n_released, cap_released;
} Vectorizer;

static uint32_t vt_epoch_counter = 0;

static uint64_t mix(uint64_t h, uint64_t x)
{
    x *= 0x9E3779B97F4A7C15ull;
    x ^= x >> 29;
    h ^= x;
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 32;
    return h;
}

/* make node's pass state current (reset if it belongs to another epoch) */
static void touch(const Vectorizer *v, expr *node)
{
    if (node->vt_epoch == v->epoch) return;
    node->vt_epoch = v->epoch;
    node->vt_repl = NULL;
    node->vt_hash = 0;
    node->vt_parents = 0;
}

static void defer_release(Vectorizer *v, expr *node)
{
    if (v->n_released == v->cap_released)
    {
        v->cap_released = v->cap_released ? 2 * v->cap_released : 256;
        v->released =
            (expr **) sp_realloc(v->released, v->cap_released * sizeof(expr *));
    }
    v->released[v->n_released++] = node;
}

/* ------------------------------------------------------------------------
   Skeleton hash: op identity, shape and children, recursively. Data (indices,
   constant values) and attributes (exponent, axis) are excluded; the hooks
   catch attribute mismatches at zip time, so a collision only costs
   compactness, never correctness. var_id is deliberately excluded: a loop over
   distinct scalar variables must bucket too (its zip is an hstack of them).
   ------------------------------------------------------------------------ */
static uint64_t skeleton_hash(Vectorizer *v, expr *node)
{
    touch(v, node);
    if (node->vt_hash != 0) return node->vt_hash;

    uint64_t h = 0x243F6A8885A308D3ull;
    h = mix(h, (uint64_t) (uintptr_t) node->forward_impl);
    h = mix(h, (uint64_t) (uintptr_t) node->jacobian_init_impl);
    h = mix(h, (uint64_t) (uintptr_t) node->local_jacobian);
    h = mix(h, (uint64_t) (uintptr_t) node->stack);
    h = mix(h, (uint64_t) node->d1);
    h = mix(h, (uint64_t) node->d2);
    h = mix(h, node->left ? skeleton_hash(v, node->left) : 1);
    h = mix(h, node->right ? skeleton_hash(v, node->right) : 2);
    if (expr_is_hstack(node))
    {
        hstack_expr *hs = (hstack_expr *) node;
        h = mix(h, (uint64_t) hs->n_args);
        for (int i = 0; i < hs->n_args; i++)
        {
            h = mix(h, skeleton_hash(v, hs->args[i]));
        }
    }
    if (h == 0) h = 1; /* 0 means "not computed" */
    node->vt_hash = h;
    return h;
}

/* ------------------------------------------------------------------------
   Zip: concatenation of k equal-shape nodes along the flat layout
   ------------------------------------------------------------------------ */
expr *vectorize_zip(expr **nodes, int k)
{
    expr *first = nodes[0];
    if (k == 1) return first;

    bool same_ptr = true, agree = true;
    for (int j = 1; j < k; j++)
    {
        expr *n = nodes[j];
        if (n != first) same_ptr = false;
        if (n->forward_impl != first->forward_impl ||
            n->jacobian_init_impl != first->jacobian_init_impl ||
            n->local_jacobian != first->local_jacobian || n->stack != first->stack ||
            n->d1 != first->d1 || n->d2 != first->d2)
        {
            agree = false;
        }
    }

    /* k copies of one node: a broadcast when scalar */
    if (same_ptr && first->size == 1) return new_broadcast(first, 1, k);

    if (!same_ptr && agree && first->stack != NULL)
    {
        expr *z = first->stack(nodes, k);
        if (z != NULL) return z;
    }

    /* always correct: this is the definition of zip */
    return new_hstack(nodes, k, first->n_vars);
}

expr *vectorize_zip_children(expr **nodes, int k, bool right)
{
    expr **children = (expr **) sp_malloc(k * sizeof(expr *));
    for (int j = 0; j < k; j++)
    {
        children[j] = right ? nodes[j]->right : nodes[j]->left;
    }
    expr *z = vectorize_zip(children, k);
    sp_free(children);
    return z;
}

void vectorize_align(expr **a, expr **b)
{
    expr *x = *a, *y = *b;
    if (x->d1 == y->d1 && x->d2 == y->d2) return;
    assert(x->size == y->size);
    /* keep a bare variable as is: the atoms' fast paths depend on it */
    if (y->var_id != NOT_A_VARIABLE && x->var_id == NOT_A_VARIABLE)
    {
        *a = new_reshape(x, y->d1, y->d2);
    }
    else
    {
        *b = new_reshape(y, x->d1, x->d2);
    }
}

/* ------------------------------------------------------------------------
   Parent counts: how many references (left/right/hstack args of reachable
   nodes, plus root references) each node has. An inner add with one parent is
   part of its parent's chain; a shared one is an operand, vectorized once as
   its own chain. Without this, flattening through shared adds replicates the
   shared subtree (exponentially for s = s + s repeated).
   ------------------------------------------------------------------------ */
static void count_parents(Vectorizer *v, expr **roots, int n_roots)
{
    int n_stack = 0, cap_stack = 256;
    expr **stack = (expr **) sp_malloc(cap_stack * sizeof(expr *));
    for (int i = 0; i < n_roots; i++)
    {
        if (roots[i] == NULL) continue;
        touch(v, roots[i]);
        if (roots[i]->vt_parents++ == 0) stack[n_stack++] = roots[i];
    }
    while (n_stack > 0)
    {
        expr *node = stack[--n_stack];
        expr *lr[2] = {node->left, node->right};
        expr **children = lr;
        int n_children = 2;
        if (expr_is_hstack(node))
        {
            children = ((hstack_expr *) node)->args;
            n_children = ((hstack_expr *) node)->n_args;
        }
        for (int i = 0; i < n_children; i++)
        {
            expr *c = children[i];
            if (c == NULL) continue;
            touch(v, c);
            if (c->vt_parents++ != 0) continue;
            if (n_stack == cap_stack)
            {
                cap_stack *= 2;
                stack = (expr **) sp_realloc(stack, cap_stack * sizeof(expr *));
            }
            stack[n_stack++] = c;
        }
    }
    sp_free(stack);
}

static int n_parents(Vectorizer *v, expr *node)
{
    touch(v, node);
    return node->vt_parents;
}

/* ------------------------------------------------------------------------
   Rewrite driver
   ------------------------------------------------------------------------ */
static expr *rewrite(Vectorizer *v, expr *node);

/* Replace *slot (a child of parent) by its rewritten form. */
static void rewire(Vectorizer *v, expr *parent, expr **slot)
{
    expr *old = *slot;
    if (old == NULL) return;
    expr *r = rewrite(v, old);
    if (r == old) return;
    assert(parent->jacobian == NULL && parent->wsum_hess == NULL);
    assert(r->d1 == old->d1 && r->d2 == old->d2);
    (void) parent;
    *slot = r;
    expr_retain(r);
    defer_release(v, old);
}

typedef struct
{
    uint64_t hash;
    int idx;
} Sort_key;

static int cmp_sort_key(const void *pa, const void *pb)
{
    const Sort_key *a = (const Sort_key *) pa, *b = (const Sort_key *) pb;
    if (a->hash != b->hash) return a->hash < b->hash ? -1 : 1;
    return a->idx - b->idx;
}

/* sum of the k equal-shape blocks of z, as a node of the blocks' shape */
static expr *sum_of_blocks(expr *z, int k, int d1, int d2)
{
    if (d1 * d2 == 1) return new_sum(z, -1);
    expr *cols = new_reshape(z, d1 * d2, k);
    return new_reshape(new_sum(cols, 1), d1, d2);
}

int vectorize_min_group = VECTORIZE_MIN_GROUP_DEFAULT;

/* a group of one is never stacked, whatever the setting */
static int min_group(void)
{
    return vectorize_min_group < 2 ? 2 : vectorize_min_group;
}

/* A chain of binary adds: flatten (iteratively, chains can be 1e5 deep; only
   through inner adds with a single parent, shared ones are operands), rewrite
   the operands, bucket them by skeleton, replace each bucket of at least
   vectorize_min_group operands by sum(zip(bucket)). Returns the chain's root when
   nothing merges. */
static expr *rewrite_add_chain(Vectorizer *v, expr *root)
{
    int cap = 16, n_ops = 0, n_work = 0, cap_work = 16;
    expr **ops = (expr **) sp_malloc(cap * sizeof(expr *));
    expr ***slots = (expr ***) sp_malloc(cap * sizeof(expr **));
    expr ***work = (expr ***) sp_malloc(cap_work * sizeof(expr **));

    work[n_work++] = &root->right;
    work[n_work++] = &root->left; /* popped first: operands in source order */
    while (n_work > 0)
    {
        expr **slot = work[--n_work];
        if (expr_is_add(*slot) && n_parents(v, *slot) == 1)
        {
            if (n_work + 2 > cap_work)
            {
                cap_work *= 2;
                work = (expr ***) sp_realloc(work, cap_work * sizeof(expr **));
            }
            work[n_work++] = &(*slot)->right;
            work[n_work++] = &(*slot)->left;
            continue;
        }
        if (n_ops == cap)
        {
            cap *= 2;
            ops = (expr **) sp_realloc(ops, cap * sizeof(expr *));
            slots = (expr ***) sp_realloc(slots, cap * sizeof(expr **));
        }
        slots[n_ops] = slot;
        ops[n_ops++] = rewrite(v, *slot);
    }
    sp_free(work);

    Sort_key *keys = (Sort_key *) sp_malloc(n_ops * sizeof(Sort_key));
    for (int i = 0; i < n_ops; i++)
    {
        keys[i].hash = skeleton_hash(v, ops[i]);
        keys[i].idx = i;
    }
    qsort(keys, n_ops, sizeof(Sort_key), cmp_sort_key);

    /* merge only groups of at least vectorize_min_group isomorphic operands */
    bool any_merge = false;
    for (int a = 0; a < n_ops && !any_merge;)
    {
        int b = a + 1;
        while (b < n_ops && keys[b].hash == keys[a].hash) b++;
        any_merge = b - a >= min_group();
        a = b;
    }

    expr *repl;
    if (!any_merge)
    {
        /* keep the chain; only its operands may have been rewritten */
        for (int i = 0; i < n_ops; i++)
        {
            if (ops[i] == *slots[i]) continue;
            defer_release(v, *slots[i]);
            *slots[i] = ops[i];
            expr_retain(ops[i]);
        }
        repl = root;
    }
    else
    {
        expr **bucket = (expr **) sp_malloc(n_ops * sizeof(expr *));
        repl = NULL;
        for (int a = 0; a < n_ops;)
        {
            int b = a + 1;
            while (b < n_ops && keys[b].hash == keys[a].hash) b++;
            int k = b - a;
            if (k < min_group())
            {
                /* too few to be worth stacking: keep them as separate terms */
                for (int j = 0; j < k; j++)
                {
                    expr *term = ops[keys[a + j].idx];
                    repl = repl ? new_add(repl, term) : term;
                }
            }
            else
            {
                for (int j = 0; j < k; j++) bucket[j] = ops[keys[a + j].idx];
                expr *z = vectorize_zip(bucket, k);
                expr *term = sum_of_blocks(z, k, root->d1, root->d2);
                repl = repl ? new_add(repl, term) : term;
            }
            a = b;
        }
        sp_free(bucket);
    }

    sp_free(keys);
    sp_free(slots);
    sp_free(ops);
    return repl;
}

/* hstack whose args hold maximal runs of isomorphic nodes: zip each run. */
static expr *rewrite_hstack(Vectorizer *v, expr *node)
{
    hstack_expr *hs = (hstack_expr *) node;
    int n = hs->n_args;
    for (int i = 0; i < n; i++) rewire(v, node, &hs->args[i]);
    if (n < 2) return node;

    uint64_t *hashes = (uint64_t *) sp_malloc(n * sizeof(uint64_t));
    for (int i = 0; i < n; i++) hashes[i] = skeleton_hash(v, hs->args[i]);

    expr **pieces = (expr **) sp_malloc(n * sizeof(expr *));
    int n_pieces = 0;
    bool any_merge = false;
    for (int a = 0; a < n;)
    {
        int b = a + 1;
        while (b < n && hashes[b] == hashes[a]) b++;
        int k = b - a;
        expr *z = k >= min_group() ? vectorize_zip(hs->args + a, k) : NULL;
        if (z == NULL || (expr_is_hstack(z) && z->refcount == 0))
        {
            /* nothing stacked: a fresh fallback hstack is discarded */
            if (z != NULL) free_expr(z);
            for (int i = a; i < b; i++) pieces[n_pieces++] = hs->args[i];
        }
        else
        {
            int d2 = 0;
            for (int i = a; i < b; i++) d2 += hs->args[i]->d2;
            if (z->d1 != node->d1 || z->d2 != d2) z = new_reshape(z, node->d1, d2);
            pieces[n_pieces++] = z;
            any_merge = true;
        }
        a = b;
    }
    sp_free(hashes);

    expr *repl = node;
    if (any_merge)
    {
        repl =
            n_pieces == 1 ? pieces[0] : new_hstack(pieces, n_pieces, node->n_vars);
    }
    sp_free(pieces);
    return repl;
}

static expr *rewrite(Vectorizer *v, expr *node)
{
    touch(v, node);
    if (node->vt_repl != NULL) return node->vt_repl;

    expr *repl;
    if (expr_is_add(node))
    {
        repl = rewrite_add_chain(v, node);
    }
    else if (expr_is_hstack(node))
    {
        repl = rewrite_hstack(v, node);
    }
    else
    {
        /* variable-bearing children live in left/right (and hstack args);
           every other expr field is a constant param_source and is left alone */
        rewire(v, node, &node->left);
        rewire(v, node, &node->right);
        repl = node;
    }

    node->vt_repl = repl;
    return repl;
}

void vectorize_exprs(expr **roots, int n_roots, expr **out)
{
    Vectorizer v;
    memset(&v, 0, sizeof(v));
    if (++vt_epoch_counter == 0) vt_epoch_counter = 1; /* 0 = never touched */
    v.epoch = vt_epoch_counter;
    count_parents(&v, roots, n_roots);
    for (int i = 0; i < n_roots; i++)
    {
        out[i] = roots[i] ? rewrite(&v, roots[i]) : NULL;
    }
    for (int i = 0; i < v.n_released; i++) free_expr(v.released[i]);
    sp_free(v.released);
}

expr *vectorize_expr(expr *root)
{
    expr *out;
    vectorize_exprs(&root, 1, &out);
    return out;
}
