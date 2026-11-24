
#include <stdlib.h>
#include <string.h>
#include "taucs.h"

#undef malloc
#undef calloc
#undef realloc
#undef free

#if defined(_WIN32) && defined(SPARSE_TAUCS_THREAD_SAFE) && !defined(TAUCS_PROCESS_HEAP)
/* vesuvius-c: sheet_assemble runs many factorizations at once, and TAUCS
 * allocates and frees blocks per supernode; on the process heap they queued
 * on its lock (PHerc0139 21^3, 2026-09-27). Each thread allocates from a
 * private heap. A 16-byte header names the block's heap, so any thread may
 * free or resize it, and blocks keep the heap's 16-byte alignment. Memory
 * handed out by TAUCS must return through taucs_free (sparse_solve.c does). */
#include <windows.h>
#define TAUCS_HEAP_HEADER 16
/* (2026-11-02, vesuvius-c-4c) The header's second word points at the allocating thread's live-byte counter (allocated
 * once from that thread's heap and never freed, so it outlives the thread); any thread's free gives the bytes back to
 * their owner. taucs_thread_live_bytes() is a deterministic measure of a thread's own factors and solver blocks. */
static __declspec(thread) HANDLE taucs_thread_heap;
static __declspec(thread) volatile long long* taucs_tls_live;
static volatile long long taucs_live_fallback;
static HANDLE taucs_heap(void)
{
  if (!taucs_thread_heap) taucs_thread_heap = HeapCreate(0, 0, 0);
  if (taucs_thread_heap && !taucs_tls_live) {
    volatile long long* c = (volatile long long*) HeapAlloc(taucs_thread_heap, HEAP_ZERO_MEMORY, sizeof(long long));
    taucs_tls_live = c ? c : &taucs_live_fallback;
  }
  return taucs_thread_heap;
}
long long taucs_thread_live_bytes(void) { return taucs_tls_live ? *taucs_tls_live : 0; }
static void taucs_live_add(volatile long long* c, long long d)
{
  if (c) InterlockedExchangeAdd64((volatile LONG64*) c, d);
}
static void* taucs_heap_block(HANDLE h, char* p, size_t size)
{
  if (!p) return NULL;
  ((HANDLE*) p)[0] = h;
  ((volatile long long**) p)[1] = taucs_tls_live;
  taucs_live_add(taucs_tls_live, (long long) size);
  return p + TAUCS_HEAP_HEADER;
}
/* (2026-11-02; diagnostics) VES_ARENA_POISON=1 also fills fresh counted-heap blocks with 0xFF bytes */
static int taucs_poison_mode = -1;
static void taucs_poison(void *p, size_t size)
{
  if (taucs_poison_mode < 0) { const char *e = getenv("VES_ARENA_POISON"); taucs_poison_mode = e && *e && *e != '0'; }
  if (taucs_poison_mode && p) memset(p, 0xFF, size);
}
void* taucs_malloc_stub (size_t size)
{
  HANDLE h = taucs_heap();
  if (!h || size > (size_t)-1 - TAUCS_HEAP_HEADER) return NULL;
  void *p = taucs_heap_block(h, (char*) HeapAlloc(h, 0, size + TAUCS_HEAP_HEADER), size);
  taucs_poison(p, size);
  return p;
}
void* taucs_calloc_stub (size_t nmemb, size_t size)
{
  HANDLE h = taucs_heap();
  if (!h || (size && nmemb > ((size_t)-1 - TAUCS_HEAP_HEADER) / size)) return NULL;
  return taucs_heap_block(h, (char*) HeapAlloc(h, HEAP_ZERO_MEMORY, nmemb * size + TAUCS_HEAP_HEADER), nmemb * size);
}
void  taucs_free_stub   (void* ptr)
{
  char* p;
  HANDLE h;
  SIZE_T total;
  if (!ptr) return;
  p = (char*) ptr - TAUCS_HEAP_HEADER;
  h = ((HANDLE*) p)[0];
  total = HeapSize(h, 0, p);
  if (total != (SIZE_T)-1 && total >= TAUCS_HEAP_HEADER)
    taucs_live_add(((volatile long long**) p)[1], -(long long)(total - TAUCS_HEAP_HEADER));
  HeapFree(h, 0, p);
}
void* taucs_realloc_stub(void* ptr, size_t size)
{
  char* p;
  HANDLE h;
  SIZE_T total;
  volatile long long* owner;
  if (!ptr) return taucs_malloc_stub(size);
  if (!size) { taucs_free_stub(ptr); return NULL; }
  if (size > (size_t)-1 - TAUCS_HEAP_HEADER) return NULL;
  p = (char*) ptr - TAUCS_HEAP_HEADER; h = ((HANDLE*) p)[0]; owner = ((volatile long long**) p)[1];
  total = HeapSize(h, 0, p);
  p = (char*) HeapReAlloc(h, 0, p, size + TAUCS_HEAP_HEADER);
  if (!p) return NULL;
  if (total != (SIZE_T)-1 && total >= TAUCS_HEAP_HEADER) taucs_live_add(owner, (long long) size - (long long)(total - TAUCS_HEAP_HEADER));
  return p + TAUCS_HEAP_HEADER;
}
#elif defined(SPARSE_TAUCS_THREAD_SAFE) && !defined(_WIN32) && !defined(TAUCS_PROCESS_HEAP)
/* (2026-11-02, vesuvius-c-4c) The same accounting on the C library's heap (sheet_assemble's non-Windows builds): a
 * 16-byte header holds the block's size and its allocating thread's counter, so blocks handed out here must return
 * through taucs_free_stub, as on Windows. Builds without SPARSE_TAUCS_THREAD_SAFE keep the plain stubs below. */
#define TAUCS_HEAP_HEADER 16
static __thread volatile long long* taucs_tls_live;
static volatile long long taucs_live_fallback;
static volatile long long* taucs_live_counter(void)
{
  if (!taucs_tls_live) {
    volatile long long* c = (volatile long long*) calloc(1, sizeof(long long));
    taucs_tls_live = c ? c : &taucs_live_fallback;
  }
  return taucs_tls_live;
}
long long taucs_thread_live_bytes(void) { return taucs_tls_live ? *taucs_tls_live : 0; }
static void* taucs_counted_block(char* p, size_t size)
{
  volatile long long* owner;
  if (!p) return NULL;
  owner = taucs_live_counter();
  ((size_t*) p)[0] = size;
  ((volatile long long**) p)[1] = owner;
  __atomic_add_fetch(owner, (long long) size, __ATOMIC_RELAXED);
  return p + TAUCS_HEAP_HEADER;
}
void* taucs_malloc_stub (size_t size)
{
  if (size > (size_t)-1 - TAUCS_HEAP_HEADER) return NULL;
  return taucs_counted_block((char*) malloc(size + TAUCS_HEAP_HEADER), size);
}
void* taucs_calloc_stub (size_t nmemb, size_t size)
{
  if (size && nmemb > ((size_t)-1 - TAUCS_HEAP_HEADER) / size) return NULL;
  return taucs_counted_block((char*) calloc(1, nmemb * size + TAUCS_HEAP_HEADER), nmemb * size);
}
void  taucs_free_stub   (void* ptr)
{
  char* p;
  if (!ptr) return;
  p = (char*) ptr - TAUCS_HEAP_HEADER;
  __atomic_add_fetch(((volatile long long**) p)[1], -(long long)((size_t*) p)[0], __ATOMIC_RELAXED);
  free(p);
}
void* taucs_realloc_stub(void* ptr, size_t size)
{
  char* p;
  size_t old;
  volatile long long* owner;
  if (!ptr) return taucs_malloc_stub(size);
  if (!size) { taucs_free_stub(ptr); return NULL; }
  if (size > (size_t)-1 - TAUCS_HEAP_HEADER) return NULL;
  p = (char*) ptr - TAUCS_HEAP_HEADER; old = ((size_t*) p)[0]; owner = ((volatile long long**) p)[1];
  p = (char*) realloc(p, size + TAUCS_HEAP_HEADER);
  if (!p) return NULL;
  ((size_t*) p)[0] = size;
  __atomic_add_fetch(owner, (long long) size - (long long) old, __ATOMIC_RELAXED);
  return p + TAUCS_HEAP_HEADER;
}
#else
long long taucs_thread_live_bytes(void) { return 0; }   /* not counted without SPARSE_TAUCS_THREAD_SAFE */
void* taucs_malloc_stub (size_t size)               { return malloc(size); }
void* taucs_calloc_stub (size_t nmemb, size_t size) { return calloc(nmemb,size); }
void* taucs_realloc_stub(void* ptr, size_t size)    { return realloc(ptr,size); }
void  taucs_free_stub   (void* ptr)                 { free(ptr); }
#endif

#if !defined(TAUCS_MEMORY_TEST_yes)

double taucs_allocation_amount()   { return 0.0; }
int    taucs_allocation_count()    { return 0; }
int    taucs_allocation_attempts() { return 0; }
void   taucs_allocation_assert_clean() {}
void   taucs_allocation_mark_clean() {}
void   taucs_allocation_induce_failure(int i) {}

#else /* we do want memory testing */

#define TABLE_SIZE 100000

static int    allocation_initialized = 0;

static void*  allocation_ptr  [TABLE_SIZE];
static double allocation_size [TABLE_SIZE];
static char*  allocation_file [TABLE_SIZE];
static int    allocation_line [TABLE_SIZE];
static int    allocation_clean[TABLE_SIZE];

static int    allocation_attempts;
static int    allocation_count;
static double allocation_amount;
static int    allocation_clean_count;
static double allocation_clean_amount;

static int    allocation_induced_failure;

static void allocation_init()
{
  int i;

  allocation_initialized = 1;

  allocation_induced_failure = -1;
  allocation_attempts = 0;
  allocation_count = 0;
  allocation_amount = 0.0;

  for (i=0; i<TABLE_SIZE; i++)
    allocation_ptr[i] = NULL;
}

static void allocation_insert(void* ptr, double size, char* file, int line)
{
  int i,j,slot;
  union {
    void* p;
    int   i;
  } converter;

  slot = -1; /* none found yet */

  converter.p = ptr;
  j = converter.i % TABLE_SIZE;

  for (i=0; i<TABLE_SIZE; i++) {
    if (allocation_ptr[j] == NULL) {
      slot = j;
      break;
    }
    j++;
  }

  if (slot == -1) {
    taucs_printf("TAUCS ALLOCATION ERROR: ALLOCATION TABLE IS FULL\n");
    exit(1);
  }

  allocation_ptr  [slot] = ptr;
  allocation_size [slot] = size;
  allocation_file [slot] = file;
  allocation_line [slot] = line;
  allocation_clean[slot] = 0;
}

static double allocation_delete(void* ptr)
{
  int i,j,slot;
  union {
    void* p;
    int   i;
  } converter;
  double size;

  slot = -1; /* none found yet */

  converter.p = ptr;
  j = converter.i % TABLE_SIZE;

  for (i=0; i<TABLE_SIZE; i++) {
    if (allocation_ptr[j] == ptr) {
      slot = j;
      break;
    }
    j++;
  }

  if (slot == -1) return -1.0;

  size = allocation_size[slot];

  allocation_ptr[slot] = NULL;

  return size;
}

double taucs_allocation_amount()   { return allocation_amount; }
int    taucs_allocation_count()    { return allocation_count; }
int    taucs_allocation_attempts() { return allocation_attempts; }

void   taucs_allocation_induce_failure(int i)  { allocation_induced_failure = i; }

void taucs_allocation_assert_clean() 
{
  int i,clean = 1;
 
  for (i=0; i<TABLE_SIZE; i++) {
    if (allocation_ptr[i] != NULL && !allocation_clean[i]) {
      clean = 0;
    }
  }

  if (!clean) {
    taucs_printf("TAUCS ALLOCATION ERROR: ASSERTED CLEAN, BUT FOUND\n");

    for (i=0; i<TABLE_SIZE; i++) {
      if (allocation_ptr[i] != NULL && !allocation_clean[i]) {
	taucs_printf("\tBLOCK ALLOCATED AT %s:%d STILL ALLOCATED (%.2e BYTES)\n",
		     allocation_file[i],allocation_line[i],allocation_size[i]);
      }
    }
    exit(1);
  }
}

void taucs_allocation_mark_clean() 
{
  int i;

  allocation_attempts = 0;
  allocation_clean_count  = allocation_count;
  allocation_clean_amount = allocation_amount;

  for (i=0; i<TABLE_SIZE; i++) {
    if (allocation_ptr[i] != NULL)
      allocation_clean[i] = 1;
  }
}

void* taucs_internal_calloc(size_t nmemb, size_t size,
			    char* file, int line)
{
  void* ptr;

  if (nmemb*size == 0) {
    taucs_printf("TAUCS ALLOCATION: ZERO SIZE (%s:%d)\n",
		 file, line);
    return NULL;
  }

  if (!allocation_initialized) allocation_init();

  if (allocation_induced_failure == allocation_attempts) {
    allocation_induced_failure = -1;
    taucs_printf("TAUCS ALLOCATION: INDUCING FAILURE (%s:%d, count=%d)\n",
		 file, line, allocation_attempts);
    return NULL;
  }

  ptr = calloc(nmemb,size);
  
  if (ptr) {
    allocation_count++;
    allocation_attempts++;
    allocation_amount += (double) nmemb * (double) size;
    allocation_insert(ptr, (double) nmemb * (double) size, file, line);
  } else 
    taucs_printf("TAUCS ALLOCATION WARNING: CALLOC AT %s:%d FAILED\n",
		 file,line);

  return ptr;
}

void* taucs_internal_malloc(size_t size,
			    char* file, int line)
{
  void* ptr;

  if (size == 0) {
    taucs_printf("TAUCS ALLOCATION: ZERO SIZE (%s:%d)\n",
		 file, line);
    return NULL;
  }

  if (!allocation_initialized) allocation_init();

  if (allocation_induced_failure == allocation_attempts) {
    allocation_induced_failure = -1;
    taucs_printf("TAUCS ALLOCATION: INDUCING FAILURE (%s:%d, count=%d)\n",
		 file, line, allocation_attempts);
    return NULL;
  }

  ptr = malloc(size);

  if (ptr) {
    allocation_count++;
    allocation_attempts++;
    allocation_amount += (double) size;
    allocation_insert(ptr, (double) size, file, line);
  } else 
    taucs_printf("TAUCS ALLOCATION WARNING: CALLOC AT %s:%d FAILED\n",
		 file,line);

  return ptr;
}

void* taucs_internal_realloc(void *oldptr, size_t size,
			    char* file, int line)
     
{
  void* ptr;

  if (size == 0) {
    taucs_printf("TAUCS ALLOCATION: ZERO SIZE (%s:%d)\n",
		 file, line);
    return NULL;
  }

  if (!allocation_initialized) allocation_init();


  if (allocation_induced_failure == allocation_attempts) {
    allocation_induced_failure = -1;
    taucs_printf("TAUCS ALLOCATION: INDUCING FAILURE (%s:%d, count=%d)\n",
		 file, line, allocation_attempts);
    return NULL;
  }

  ptr= realloc(oldptr,size);

  /* if realloc returns NULL, nothing happened (memory is not freed) */

  if (ptr) {
    double oldsize;

    oldsize = allocation_delete(oldptr);
    if (oldsize == -1.0) {
      taucs_printf("TAUCS ALLOCATION ERROR: REALLOC AT %s:%d NOT ALLOCATED\n",
		   file,line);
      exit(1);
    }
    allocation_count--;
    allocation_amount -= oldsize;

    allocation_count++;
    allocation_attempts++;
    allocation_amount += (double) size;
    allocation_insert(ptr, (double) size, file, line);
  } else 
    taucs_printf("TAUCS ALLOCATION WARNING: REALLOC AT %s:%d FAILED\n",
		 file,line);

  return ptr;
}

void taucs_internal_free(void *oldptr,
			 char* file, int line)
{
  double oldsize;

  if (!allocation_initialized) allocation_init();

  if (!oldptr) return;

  oldsize = allocation_delete(oldptr);
  if (oldsize == -1.0) {
    taucs_printf("TAUCS ALLOCATION ERROR: FREE AT %s:%d NOT ALLOCATED\n",
		 file,line);
    exit(1);
  }
  allocation_count--;
  allocation_amount -= oldsize;

  free(oldptr);
}

#endif /* TAUCS_MEMORY_TEST_yes */

