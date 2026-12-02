#ifndef TEST_FREE_LONG_CHAIN_H
#define TEST_FREE_LONG_CHAIN_H

#include "atoms/affine.h"
#include "expr.h"
#include "minunit.h"

/* x + x + ... + x built as a loop does: a left-deep chain of n add nodes.
   Freeing it must not need stack in proportion to n (a recursive free_expr
   overflows an 8 MB stack at about half this length). */
const char *test_free_long_add_chain(void)
{
    int n = 500000;
    expr *x = new_variable(1, 1, 0, 1);
    expr_retain(x);
    expr *chain = x;
    for (int i = 0; i < n; i++) chain = new_add(chain, x);
    free_expr(chain);
    mu_assert("the chain released its references to x", x->refcount == 1);
    free_expr(x);
    return 0;
}

#endif /* TEST_FREE_LONG_CHAIN_H */
