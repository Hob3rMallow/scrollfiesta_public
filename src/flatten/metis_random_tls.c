/* metis_random_tls.c -- GKlib's random number generators with the Mersenne Twister's state per thread (2026-11-19, lqa25).
 *
 * A copy of deps/src/gklib-3b7d61b/src/random.c (GKlib, Apache-2.0; the MT19937-64 code is Takuji Nishimura's and
 * Makoto Matsumoto's, BSD-style licence below), compiled into ves_gklib IN PLACE of that file (cmake/VesMetis.cmake); the
 * vendored source itself stays unmodified.  The one change: the generator's state (mt[], mti) is __thread, so concurrent
 * METIS calls (src/flatten/sparse_solve.c orders large systems with METIS_NodeND from every worker thread) cannot race on
 * it.  METIS seeds the generator at the start of every call (SetupCtrl -> InitRandom), so each call's ordering depends only
 * on its graph and options, whichever thread runs it and whatever runs beside it.  Every other GKlib global METIS touches
 * is already __thread (error.c, memory.c).  Built with USE_GKRAND, as ves_gklib is.
 *
 * MT19937-64 (2004/9/29 version), coded by Takuji Nishimura and Makoto Matsumoto.  Copyright (C) 2004, Makoto Matsumoto
 * and Takuji Nishimura, All rights reserved.  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND
 * FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY
 * DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
 * OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT
 * OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE. */

#include <GKlib.h>

#ifndef USE_GKRAND
#error "metis_random_tls.c replaces GKlib's random.c for a USE_GKRAND build (cmake/VesMetis.cmake)"
#endif

/* the generators random.c instantiates, unchanged */
GK_MKRANDOM(gk_c,   size_t, char)
GK_MKRANDOM(gk_i,   size_t, int)
GK_MKRANDOM(gk_i32, size_t, int32_t)
GK_MKRANDOM(gk_f,   size_t, float)
GK_MKRANDOM(gk_d,   size_t, double)
GK_MKRANDOM(gk_idx, size_t, gk_idx_t)
GK_MKRANDOM(gk_z,   size_t, ssize_t)
GK_MKRANDOM(gk_zu,  size_t, size_t)

#define NN 312
#define MM 156
#define MATRIX_A 0xB5026F5AA96619E9ULL
#define UM 0xFFFFFFFF80000000ULL /* Most significant 33 bits */
#define LM 0x7FFFFFFFULL /* Least significant 31 bits */

/* the state vector, one per thread (random.c: static) */
static __thread uint64_t mt[NN];
/* mti==NN+1 means mt[NN] is not initialized */
static __thread int mti = NN+1;

/* initializes mt[NN] with a seed */
void gk_randinit(uint64_t seed)
{
  mt[0] = seed;
  for (mti=1; mti<NN; mti++)
    mt[mti] = (6364136223846793005ULL * (mt[mti-1] ^ (mt[mti-1] >> 62)) + (uint64_t)mti);
}

/* generates a random number on [0, 2^64-1]-interval */
uint64_t gk_randint64(void)
{
  int i;
  unsigned long long x;
  static const uint64_t mag01[2]={0ULL, MATRIX_A};

  if (mti >= NN) { /* generate NN words at one time */
    /* if gk_randinit() has not been called, a default initial seed is used */
    if (mti == NN+1)
      gk_randinit(5489ULL);

    for (i=0; i<NN-MM; i++) {
      x = (mt[i]&UM)|(mt[i+1]&LM);
      mt[i] = mt[i+MM] ^ (x>>1) ^ mag01[(int)(x&1ULL)];
    }
    for (; i<NN-1; i++) {
      x = (mt[i]&UM)|(mt[i+1]&LM);
      mt[i] = mt[i+(MM-NN)] ^ (x>>1) ^ mag01[(int)(x&1ULL)];
    }
    x = (mt[NN-1]&UM)|(mt[0]&LM);
    mt[NN-1] = mt[MM-1] ^ (x>>1) ^ mag01[(int)(x&1ULL)];

    mti = 0;
  }

  x = mt[mti++];

  x ^= (x >> 29) & 0x5555555555555555ULL;
  x ^= (x << 17) & 0x71D67FFFEDA60000ULL;
  x ^= (x << 37) & 0xFFF7EEE000000000ULL;
  x ^= (x >> 43);

  return x & 0x7FFFFFFFFFFFFFFF;
}

/* generates a random number on [0, 2^32-1]-interval */
uint32_t gk_randint32(void)
{
  return (uint32_t)(gk_randint64() & 0x7FFFFFFF);
}
