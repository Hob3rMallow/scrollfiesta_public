int AsmStore_reference_case(const char *graph_path,const char *graph_index,const char *source_list,
    const char *chart_map,const char *output,const char *output_index)
{
    Arena_T arena=Arena_new();AsmRun graph={0};graph.arena=arena;AsmStoreSource *source=NULL;
    size_t sources=0,capacity=0;int rc=-1;FILE *fp=NULL;char line[8192],g[2048],gi[2048],out[2048],oi[2048];
    ves_ensure_parent_dir(output);ves_ensure_parent_dir(output_index);
    if(asrc_absolute(graph_path,g) || asrc_absolute(graph_index,gi) || asrc_target(output,out) ||
        asrc_target(output_index,oi) || asrc_same(g,out) || asrc_same(g,oi) || asrc_same(gi,out) || asrc_same(gi,oi))goto done;
    const AsmStoreIndex *index=AsmStore_open_index(arena,graph_path,graph_index);
    if(!index || AsmStore_index_graph(index,&graph,NULL) || graph.repair_resume_size)goto done;
    fp=fopen(source_list,"rb");if(!fp)goto done;
    while(fgets(line,sizeof line,fp)){
        size_t n=strcspn(line,"\r\n");if(n==sizeof line-1)goto done;line[n]=0;
        if(!n)goto done;char *tab=strchr(line,'\t');if(!tab || tab==line || !tab[1] || strchr(tab+1,'\t'))goto done;
        *tab++=0;if(strlen(line)>=2048 || strlen(tab)>=2048 || sources==INT32_MAX)goto done;
        if(sources==capacity){
            size_t next=capacity?capacity*2:8;if(next>INT32_MAX)next=INT32_MAX;
            AsmStoreSource *grown=realloc(source,next*sizeof *source);if(!grown)goto done;source=grown;capacity=next;
        }
        char *path=ARENA_ALLOC(arena,strlen(line)+1),*idx=ARENA_ALLOC(arena,strlen(tab)+1);
        strcpy(path,line);strcpy(idx,tab);source[sources++]=(AsmStoreSource){path,idx};
    }
    if(ferror(fp))goto done;if(fclose(fp)){fp=NULL;goto done;}fp=NULL;if(!sources)goto done;
    AsmStoreChartRef *ref=ARENA_CALLOC(arena,graph.n_charts,sizeof *ref);uint8_t *seen=ARENA_CALLOC(arena,graph.n_charts,1);
    fp=fopen(chart_map,"rb");if(!fp || !fgets(line,sizeof line,fp))goto done;
    line[strcspn(line,"\r\n")]=0;if(strcmp(line,"chart,source,source_chart"))goto done;
    size_t rows=0;
    while(fgets(line,sizeof line,fp)){
        unsigned long long c,s,sc;int used=0;
        if(sscanf(line,"%llu,%llu,%llu%n",&c,&s,&sc,&used)!=3 || c>=graph.n_charts || s>=sources || seen[c])goto done;
        if(line[used] && strcmp(line+used,"\n") && strcmp(line+used,"\r\n"))goto done;
        seen[c]=1;rows++;ref[c].source=(uint64_t)s;ref[c].chart=(uint64_t)sc;
    }
    if(ferror(fp))goto done;if(fclose(fp)){fp=NULL;goto done;}fp=NULL;if(rows!=graph.n_charts)goto done;
    if(AsmStore_write_reference_graph(output,output_index,&graph,source,sources,ref))goto done;
    fprintf(stderr,"[assembly source references] %zu charts, %zu relations, %zu witnesses; %zu indexed child sources; no geometry copied\n",
        graph.n_charts,graph.n_rels,graph.n_corr,sources);rc=0;
done:
    if(fp && fclose(fp))rc=-1;free(source);Arena_dispose(&arena);return rc;
}
