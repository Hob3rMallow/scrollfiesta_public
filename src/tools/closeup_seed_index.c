#include "../flatten/closeup_seed.h"
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv)
{
    if (argc == 2 && strcmp(argv[1], "--selftest") == 0) return CloseupSeed_selftest();
    if (argc != 3) {
        fprintf(stderr, "usage: closeup_seed_index MESH.vmesh INDEX.idx\n");
        return 2;
    }
    if (CloseupSeed_index(argv[1], argv[2])) {
        fprintf(stderr, "Failed to index render mesh %s into %s\n", argv[1], argv[2]);
        return 1;
    }
    return 0;
}
