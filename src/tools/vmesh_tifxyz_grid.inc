/* Validate/repair already exported grids without moving any surviving sample.
 * Historical close-up blocks can lack bridge.tif; their physical discontinuity
 * is still measurable. Outputs are new directories, never replacements. */
static void grid_json(FILE *fp, const JsonValue *v)
{
    switch (Json_type(v)) {
    case JSON_NULL: fputs("null",fp); break;
    case JSON_BOOL: fputs(Json_as_bool(v,0) ? "true" : "false",fp); break;
    case JSON_NUMBER: fprintf(fp,"%.17g",Json_as_double(v,0)); break;
    case JSON_STRING: json_str(fp,Json_as_string(v)); break;
    case JSON_ARRAY:
        fputc('[',fp);
        for (size_t k = 0; k < Json_array_len(v); k++) {
            if (k) fputc(',',fp); grid_json(fp,Json_array_get(v,k));
        }
        fputc(']',fp); break;
    case JSON_OBJECT:
        fputc('{',fp);
        for (size_t k = 0; k < Json_object_len(v); k++) {
            if (k) fputc(',',fp);
            json_str(fp,Json_object_key(v,k)); fputc(':',fp); grid_json(fp,Json_object_value_at(v,k));
        }
        fputc('}',fp); break;
    }
}

static int grid_repair(const char *input, const char *output)
{
    Arena_T arena = Arena_new();
    char path[4096]; const char *error = NULL;
    float *xyz[3] = {NULL,NULL,NULL}; uint8_t *state = NULL, *removed = NULL;
    int W = 0, H = 0, rc = 1;
    const char *axis[3] = {"x","y","z"};
    TifXYZContinuityStats before = {0}, after = {0};
    struct stat sb;
    if (output && stat(output,&sb) == 0) { fprintf(stderr,"Refusing existing output: %s\n",output); goto done; }
    snprintf(path,sizeof path,"%s/meta.json",input);
    const JsonValue *meta = Json_parse_file(arena,path,&error);
    const JsonValue *scale = Json_object_get(meta,"scale");
    double su = Json_as_double(Json_array_get(scale,0),0), sv = Json_as_double(Json_array_get(scale,1),0);
    if (Json_type(meta) != JSON_OBJECT || !isfinite(su) || !isfinite(sv) || su <= 0 || sv <= 0) {
        fprintf(stderr,"Invalid grid metadata/scale: %s (%s)\n",path,error ? error : "scale"); goto done;
    }
    for (int d = 0; d < 3; d++) {
        int w = 0, h = 0;
        snprintf(path,sizeof path,"%s/%s.tif",input,axis[d]);
        fprintf(stderr,"[grid] reading %s\n",path);
        if (TiffIO_load_float2d(arena,path,&xyz[d],&w,&h) != 0 || (d && (w != W || h != H))) goto done;
        W = w; H = h;
    }
    int md = 0, mh = 0, mw = 0;
    snprintf(path,sizeof path,"%s/mask.tif",input);
    if (TiffIO_load(arena,path,&state,&md,&mh,&mw) != 0 || md != 1 || mw != W || mh != H) goto done;
    size_t n = (size_t)W*(size_t)H, valid_before = 0;
    removed = ARENA_CALLOC(arena,n,1);
    for (size_t k = 0; k < n; k++) {
        state[k] = state[k] ? TIFXYZ_CELL_SHEET : TIFXYZ_CELL_EMPTY;
        valid_before += state[k] == TIFXYZ_CELL_SHEET;
    }
    if (TifXYZ_reject_discontinuities(arena,xyz[0],xyz[1],xyz[2],state,W,H,fmax(su,sv),&before) != 0) goto done;
    for (size_t k = 0; k < n; k++) removed[k] = state[k] == TIFXYZ_CELL_CONTESTED ? 255 : 0;
    if (TifXYZ_reject_discontinuities(arena,xyz[0],xyz[1],xyz[2],state,W,H,fmax(su,sv),&after) != 0 || after.edges_bad || after.nodes_invalidated) goto done;
    fprintf(stdout,"{\"source\":"); json_str(stdout,input);
    fprintf(stdout,",\"width\":%d,\"height\":%d,\"valid_before\":%zu,\"bad_edges\":%zu,"
                   "\"nodes_invalidated\":%zu,\"max_edge_before\":%.9g,\"max_edge_after\":%.9g,\"output\":",
            W,H,valid_before,before.edges_bad,before.nodes_invalidated,before.max_edge_vox,after.max_edge_vox);
    if (output && before.nodes_invalidated) json_str(stdout,output); else fputs("null",stdout);
    fputs("}\n",stdout); fflush(stdout);
    if (!output || !before.nodes_invalidated) { rc = 0; goto done; }
    snprintf(path,sizeof path,"%s/meta.json",output); ves_ensure_parent_dir(path);
    for (int d = 0; d < 3; d++) {
        snprintf(path,sizeof path,"%s/%s.tif",output,axis[d]);
        if (TiffIO_save_float2d_deflate(path,xyz[d],W,H) != 0) goto done;
    }
    for (size_t k = 0; k < n; k++) state[k] = state[k] == TIFXYZ_CELL_SHEET ? 255 : 0;
    snprintf(path,sizeof path,"%s/mask.tif",output);
    if (TiffIO_save_deflate(path,state,1,H,W) != 0) goto done;
    snprintf(path,sizeof path,"%s/discontinuity.tif",output);
    if (TiffIO_save_deflate(path,removed,1,H,W) != 0) goto done;
    snprintf(path,sizeof path,"%s/bridge.tif",input);
    if (stat(path,&sb) == 0) {
        uint8_t *bridge = NULL;
        if (TiffIO_load(arena,path,&bridge,&md,&mh,&mw) != 0 || md != 1 || mw != W || mh != H) goto done;
        for (size_t k = 0; k < n; k++) if (!state[k]) bridge[k] = 0;
        snprintf(path,sizeof path,"%s/bridge.tif",output);
        if (TiffIO_save_deflate(path,bridge,1,H,W) != 0) goto done;
    }
    /* Commit metadata last. Original metadata remains intact as provenance;
     * retain unknown fields (grid transforms, origin, handedness, etc.). */
    snprintf(path,sizeof path,"%s/source_meta.json",output);
    FILE *fp = fopen(path,"wb");
    if (!fp) goto done;
    grid_json(fp,meta); fputc('\n',fp);
    int failed = ferror(fp); if (fclose(fp) != 0 || failed) goto done;
    snprintf(path,sizeof path,"%s/meta.json",output);
    fp = fopen(path,"wb"); if (!fp) goto done;
    fputs("{\n",fp);
    for (size_t k = 0; k < Json_object_len(meta); k++) {
        const char *key = Json_object_key(meta,k);
        if (!strcmp(key,"grid_continuity_repair")) continue;
        json_str(fp,key); fputc(':',fp);
        if (!strcmp(key,"valid_nodes")) fprintf(fp,"%zu",valid_before-before.nodes_invalidated);
        else grid_json(fp,Json_object_value_at(meta,k));
        fputs(",\n",fp);
    }
    fputs("\"grid_continuity_repair\":{\"source\":",fp); json_str(fp,input);
    fprintf(fp,",\"rule\":\"invalidate both ends of physically discontinuous grid edges; surviving coordinates unchanged\","
               "\"max_grid_stretch\":%.17g,\"nodes_invalidated\":%zu,\"bad_edges\":%zu,\"bad_edges_after\":0,"
               "\"valid_nodes_before\":%zu,\"valid_nodes_after\":%zu,"
               "\"max_edge_before\":%.9g,\"max_edge_after\":%.9g,\"mask\":\"discontinuity.tif\"}}\n",
            TIFXYZ_MAX_GRID_STRETCH,before.nodes_invalidated,before.edges_bad,
            valid_before,valid_before-before.nodes_invalidated,before.max_edge_vox,after.max_edge_vox);
    failed = ferror(fp); if (fclose(fp) != 0 || failed) goto done;
    rc = 0;
done:
    Arena_dispose(&arena);
    return rc;
}
