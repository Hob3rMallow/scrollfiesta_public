/* lemon/config.h -- hand-written for the vesuvius-c vendored copy (no CMake run).
 *
 * LEMON 1.3.1 is used header-only for StaticDigraph + NetworkSimplex (src/common/l1sync_wrap.cpp), plus
 * lemon/base.cc for the INVALID constant.  No LP/MIP back ends and no thread support: lemon::bits::Lock
 * becomes a no-op, which is correct for the single-threaded solver calls made here. */
#ifndef LEMON_CONFIG_H
#define LEMON_CONFIG_H

#define LEMON_VERSION "1.3.1"
#define LEMON_HAVE_LONG_LONG 1

#define _LEMON_CPLEX 1
#define _LEMON_CLP 2
#define _LEMON_GLPK 3
#define _LEMON_SOPLEX 4
#define _LEMON_CBC 5

#endif
