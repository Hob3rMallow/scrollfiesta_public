/* A minimal executable for the existing native import library. It cannot
 * deform, weld, drop faces, or invoke another flattening solver. */
#include "../flatten/closeup_import.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc,char **argv)
{
    if(argc==2 && (!strcmp(argv[1],"--selftest") || !strcmp(argv[1],"--import-selftest")))
        return CloseupImport_selftest()?1:0;
    if(!getenv("ORCH_JOB_ID")){
        fprintf(stderr,"assembly_surface_import: run through the orchestrator\n");
        return 2;
    }
    if((argc==5 || argc==6) && !strcmp(argv[1],"--import-surface"))
        return CloseupImport_write(argv[2],argv[3],argv[4],argc==6?argv[5]:NULL)?1:0;
    fprintf(stderr,"assembly_surface_import --import-surface mesh chart_labels output_stem [chart_map]\n");
    return 2;
}
