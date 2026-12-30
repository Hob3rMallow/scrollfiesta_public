/* roll_table.c -- named arrays of records in one file (see roll_table.h). */

#include "roll_table.h"

#include <limits.h>
#include <stdio.h>
#include <string.h>

enum { MAX_SECTIONS = 32, NAME = 16 };

static const char MAGIC[8] = {'R', 'O', 'L', 'L', 'T', 'A', 'B', '1'};

typedef struct Header { char name[NAME]; uint32_t record, zero; uint64_t count; } Header;

struct RollTable {
    int     n;
    Header  head[MAX_SECTIONS];
    void   *data[MAX_SECTIONS];
};

static int read_all(FILE *f, void *out, size_t bytes) { return bytes == 0 || fread(out, 1, bytes, f) == bytes; }

int RollTable_load(Arena_T arena, const char *path, RollTable_T *out)
{
    char magic[8];
    uint32_t n = 0;
    *out = NULL;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    struct RollTable *t = ARENA_CALLOC(arena, 1, sizeof *t);
    int ok = read_all(f, magic, sizeof magic) && memcmp(magic, MAGIC, sizeof magic) == 0 && read_all(f, &n, sizeof n) &&
             n <= MAX_SECTIONS;
    for (uint32_t i = 0; ok && i < n; i++) {
        Header *h = &t->head[i];
        ok = read_all(f, h, sizeof *h) && h->record > 0 && h->count <= (uint64_t)LONG_MAX * 64u / h->record &&
             h->name[NAME - 1] == '\0';
        if (!ok) break;
        const size_t bytes = (size_t)h->record * (size_t)h->count;
        t->data[i] = ARENA_ALLOC(arena, bytes ? bytes : 1);
        ok = read_all(f, t->data[i], bytes);
        t->n++;
    }
    fclose(f);
    if (ok) *out = t;
    return ok ? 0 : -1;
}

const void *RollTable_get(RollTable_T table, const char *name, size_t record, size_t *count)
{
    *count = 0;
    for (int i = 0; i < table->n; i++)
        if (strcmp(table->head[i].name, name) == 0) {
            if (table->head[i].record != record) return NULL;
            *count = (size_t)table->head[i].count;
            return table->data[i];
        }
    return NULL;
}

int RollTable_save(const char *path, const RollSection *section, int n_sections)
{
    char part[1024];
    if (n_sections < 0 || n_sections > MAX_SECTIONS || snprintf(part, sizeof part, "%s.part", path) >= (int)sizeof part) return -1;
    FILE *f = fopen(part, "wb");
    if (!f) return -1;
    const uint32_t n = (uint32_t)n_sections;
    int ok = fwrite(MAGIC, 1, sizeof MAGIC, f) == sizeof MAGIC && fwrite(&n, sizeof n, 1, f) == 1;
    for (int i = 0; ok && i < n_sections; i++) {
        Header h;
        memset(&h, 0, sizeof h);
        ok = strlen(section[i].name) < NAME && section[i].record > 0 && section[i].record <= UINT32_MAX;
        if (!ok) break;
        memcpy(h.name, section[i].name, strlen(section[i].name));
        h.record = (uint32_t)section[i].record;
        h.count = section[i].count;
        ok = fwrite(&h, sizeof h, 1, f) == 1 &&
             (section[i].count == 0 || fwrite(section[i].data, section[i].record, section[i].count, f) == section[i].count);
    }
    ok = fclose(f) == 0 && ok;
    if (!ok) {
        remove(part);
        return -1;
    }
    remove(path);
    return rename(part, path) == 0 ? 0 : -1;
}

/* ---------------------------------------------------------------- selftest */

int RollTable_selftest(const char *dir)
{
    typedef struct Rec { int32_t a; float b; } Rec;
    const Rec rec[3] = {{1, 1.5f}, {-2, 0.25f}, {7, 9.0f}};
    const RollSection s[2] = {{"rec", sizeof(Rec), 3, rec}, {"none", 4, 0, NULL}};
    char path[1024];
    size_t n = 0;
    int bad = 0;
    RollTable_T t = NULL;
    Arena_T arena = Arena_new();
    if (snprintf(path, sizeof path, "%s/roll_table_selftest.tab", dir) >= (int)sizeof path) bad++;
    if (bad == 0 && (RollTable_save(path, s, 2) != 0 || RollTable_save(path, s, 2) != 0 || RollTable_load(arena, path, &t) != 0)) bad++;
    if (bad == 0) {
        const Rec *r = RollTable_get(t, "rec", sizeof(Rec), &n);
        bad += !r || n != 3 || memcmp(r, rec, sizeof rec) != 0;
        bad += RollTable_get(t, "none", 4, &n) == NULL || n != 0;
        bad += RollTable_get(t, "rec", 12, &n) != NULL || RollTable_get(t, "other", 4, &n) != NULL;
        FILE *f = fopen(path, "rb");
        char whole[256];
        const size_t bytes = f ? fread(whole, 1, sizeof whole, f) : 0;
        if (f) fclose(f);
        f = fopen(path, "wb");
        if (f) {
            fwrite(whole, 1, bytes > 60 ? 60 : bytes, f);
            fclose(f);
        }
        bad += RollTable_load(arena, path, &t) != -1 || t != NULL;
    }
    remove(path);
    Arena_dispose(&arena);
    fprintf(stderr, "  roll_table selftest: %s\n", bad ? "FAILED" : "ok");
    return bad ? 1 : 0;
}
