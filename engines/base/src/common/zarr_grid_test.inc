/* Native coordinate, codec, readback and refusal checks. Included privately. */
static uint8_t zgt_value(long z, long y, long x)
{
    return (uint8_t)((37*z + 11*y + 3*x) % 251);
}

static int zgt_metadata(const char *root, int compressed, const char *order)
{
    char path[ZG_PATH];
    FILE *f;
    int bad;
    snprintf(path,sizeof path,"%s/.zarray",root);
    f = fopen(path,"w");
    if (f == NULL) return -1;
    bad = fprintf(f,"{\"zarr_format\":2,\"shape\":[9,10,11],"
        "\"chunks\":[3,5,4],\"dtype\":\"|u1\",\"order\":\"%s\","
        "\"dimension_separator\":\"/\",\"fill_value\":0,\"filters\":null,"
        "\"compressor\":%s}",order,
        compressed?"{\"id\":\"blosc\",\"cname\":\"zstd\",\"clevel\":1,\"shuffle\":1}":"null") < 0;
    if (fclose(f)) bad = 1;
    return bad ? -1 : 0;
}

static int zgt_fixture(const char *root, int compressed)
{
    char path[ZG_PATH];
    uint8_t data[60], encoded[60+BLOSC2_MAX_OVERHEAD];
    if (ves_mkdir(root) || zgt_metadata(root,compressed,"C")) return -1;
    for (long z = 0; z < 3; z++) {
        snprintf(path,sizeof path,"%s/%ld",root,z);
        if (ves_mkdir(path)) return -1;
        for (long y = 0; y < 2; y++) {
            snprintf(path,sizeof path,"%s/%ld/%ld",root,z,y);
            if (ves_mkdir(path)) return -1;
            for (long x = 0; x < 3; x++) {
                const uint8_t *bytes = data;
                size_t n = sizeof data;
                FILE *f;
                int bad;
                for (long dz = 0; dz < 3; dz++)
                for (long dy = 0; dy < 5; dy++)
                for (long dx = 0; dx < 4; dx++)
                    data[(dz*5+dy)*4+dx] = zgt_value(z*3+dz,y*5+dy,x*4+dx);
                if (compressed) {
                    int nb = blosc1_compress(1,BLOSC_SHUFFLE,1,sizeof data,
                                            data,encoded,sizeof encoded);
                    if (nb <= 0) return -1;
                    bytes = encoded; n = (size_t)nb;
                }
                snprintf(path,sizeof path,"%s/%ld/%ld/%ld",root,z,y,x);
                f = fopen(path,"wb");
                if (f == NULL) return -1;
                bad = fwrite(bytes,1,n,f) != n;
                if (fclose(f)) bad = 1;
                if (bad) return -1;
            }
        }
    }
    return 0;
}

int ZarrGrid_selftest(void)
{
    char base[ZG_PATH], root[ZG_PATH], out[ZG_PATH], path[ZG_PATH];
    int fails = 0;
    /* scratch under selftest/ (it was zarr_grid_selftest_<pid> in the working directory, never removed: 7 such folders
     * in the repo root on 2026-11-05), removed after a pass */
    if (ves_selftest_dir(base,sizeof base,"zarr_grid")) return 1;
#define ZGT_CHECK(expr,what) do { if (!(expr)) { \
    fprintf(stderr,"[zarr grid selftest] FAIL %s\n",what); fails++; } } while(0)
    for (int compressed = 0; compressed <= 1; compressed++) {
        Arena_T arena = Arena_new();
        ZgArray a;
        uint8_t cube[64];
        const long origin[3] = {5,6,7}, zero[3] = {0,0,0};
        const long bad_origin[3] = {6,6,7};
        const long bbox[6] = {0,8,0,8,0,8};
        const long bad_bbox[6] = {0,12,0,8,0,8};
        snprintf(root,sizeof root,"%s/%s",base,compressed?"blosc":"raw");
        ZGT_CHECK(zgt_fixture(root,compressed) == 0,"fixture creation");
        if (zg_open(arena,root,&a)) {
            ZGT_CHECK(0,"valid metadata"); Arena_dispose(&arena); continue;
        }
        ZGT_CHECK(zg_cube(&a,origin,4,0,cube) == 0,"edge and chunk-straddling read");
        for (int z = 0; z < 4; z++)
        for (int y = 0; y < 4; y++)
        for (int x = 0; x < 4; x++)
            ZGT_CHECK(cube[(z*4+y)*4+x] == zgt_value(z+5,y+6,x+7),"ZYX byte identity");
        ZGT_CHECK(zg_cube(&a,zero,4,1,cube) == 0,"binary read");
        for (int z = 0; z < 4; z++)
        for (int y = 0; y < 4; y++)
        for (int x = 0; x < 4; x++)
            ZGT_CHECK(cube[(z*4+y)*4+x] == (zgt_value(z,y,x)?255:0),"binary preserves all nonzero voxels");
        ZGT_CHECK(zg_cube(&a,bad_origin,4,0,cube) != 0,"out-of-volume refused");
        snprintf(out,sizeof out,"%s/export",root);
        ZGT_CHECK(zg_export(&a,out,bad_bbox,4,0) != 0,"out-of-volume export refused");
        ZGT_CHECK(zg_export(&a,out,bbox,4,0) == 0,"TIFF export and complete readback");
        ZGT_CHECK(zg_export(&a,out,bbox,4,0) != 0,"existing output not overwritten");
        snprintf(path,sizeof path,"%s/z00004_y00004_x00004.tif",out);
        {
            uint8_t *v = NULL;
            int d = 0,h = 0,w = 0;
            int ok = TiffIO_load(arena,path,&v,&d,&h,&w) == 0 && d == 4 && h == 4 && w == 4;
            ZGT_CHECK(ok,"TIFF world-coordinate name and dimensions");
            if (ok) for (int z = 0; z < 4; z++)
            for (int y = 0; y < 4; y++)
            for (int x = 0; x < 4; x++)
                ZGT_CHECK(v[(z*4+y)*4+x] == zgt_value(z+4,y+4,x+4),"TIFF independent expected coordinates");
        }
        /* Break our own fixture, then open a fresh reader so cached chunks
         * cannot conceal a corrupt or missing file. */
        snprintf(path,sizeof path,"%s/0/0/0",root);
        {
            FILE *f = fopen(path,"wb");
            if (f) { fputc(0,f); fclose(f); }
            ZGT_CHECK(f != NULL,"corruption fixture opened");
        }
        ZGT_CHECK(zg_open(arena,root,&a) == 0,"fresh corrupt-chunk reader");
        ZGT_CHECK(zg_cube(&a,zero,4,0,cube) != 0,"truncated source refused");
        ZGT_CHECK(ves_unlink(path) == 0,"remove owned corruption fixture");
        ZGT_CHECK(zg_open(arena,root,&a) == 0,"fresh missing-chunk reader");
        ZGT_CHECK(zg_cube(&a,zero,4,0,cube) != 0,"missing source is not zero-filled");
        ZGT_CHECK(zgt_metadata(root,compressed,"F") == 0,"unsupported metadata fixture");
        ZGT_CHECK(zg_open(arena,root,&a) != 0,"Fortran-order input refused");
        Arena_dispose(&arena);
    }
    /* the plan mode (region_job's f0.skip_empty carve): a data cube is the box export's cube; a zero cube over unstored
     * chunks is all zeros (and stays so with a zero-filled local chunk); a data cube over a missing chunk, a zero cube
     * over a chunk holding data, a bad plan line and an existing output are refused */
    for (int compressed = 0; compressed <= 1; compressed++) {
        Arena_T arena = Arena_new();
        ZgArray a;
        char plan[ZG_PATH], pout[ZG_PATH], ref[ZG_PATH];
        const long bbox[6] = {0,8,0,8,0,8};
        snprintf(root,sizeof root,"%s/plan_%s",base,compressed?"blosc":"raw");
        ZGT_CHECK(zgt_fixture(root,compressed) == 0,"plan fixture creation");
        snprintf(ref,sizeof ref,"%s/ref",root);
        ZGT_CHECK(zg_open(arena,root,&a) == 0 && zg_export(&a,ref,bbox,4,0) == 0,"plan reference export");
        /* unstore the four chunks under cube (4, 4, 4): z chunks 1-2, y chunks 0-1, x chunk 1 */
        for (long iz = 1; iz <= 2; iz++)
        for (long iy = 0; iy <= 1; iy++) {
            snprintf(path,sizeof path,"%s/%ld/%ld/1",root,iz,iy);
            ZGT_CHECK(ves_unlink(path) == 0,"unstore a chunk");
        }
        snprintf(plan,sizeof plan,"%s/plan.txt",root);
        FILE *f = fopen(plan,"w");
        if (f) { fputs("# a plan\nz00000_y00000_x00000 data\nz00004_y00004_x00004 zero\n",f); fclose(f); }
        snprintf(pout,sizeof pout,"%s/plan_out",root);
        ZGT_CHECK(f != NULL && zg_open(arena,root,&a) == 0 && zg_export_plan(&a,pout,plan,4,0) == 0,"plan export");
        {
            uint8_t *v = NULL, *r = NULL;
            int d = 0,h = 0,w = 0, d2 = 0,h2 = 0,w2 = 0;
            char p2[ZG_PATH];
            snprintf(path,sizeof path,"%s/z00000_y00000_x00000.tif",pout);
            snprintf(p2,sizeof p2,"%s/z00000_y00000_x00000.tif",ref);
            int ok = TiffIO_load(arena,path,&v,&d,&h,&w) == 0 && TiffIO_load(arena,p2,&r,&d2,&h2,&w2) == 0 &&
                     d == 4 && d2 == 4 && memcmp(v,r,64) == 0;
            ZGT_CHECK(ok,"plan data cube == the box export's cube");
            snprintf(path,sizeof path,"%s/z00004_y00004_x00004.tif",pout);
            ok = TiffIO_load(arena,path,&v,&d,&h,&w) == 0 && d == 4 && h == 4 && w == 4;
            for (int i = 0; ok && i < 64; i++) if (v[i]) ok = 0;
            ZGT_CHECK(ok,"plan zero cube is all zero");
        }
        ZGT_CHECK(zg_open(arena,root,&a) == 0 && zg_export_plan(&a,pout,plan,4,0) != 0,"plan: existing output not overwritten");
        /* the report is JSON whatever the plan path holds: a Windows path's backslashes and a quote are escaped, and the
         * "plan" value reads back as the path (2026-11-06: carve_complete.json was invalid JSON on any Windows path) */
        {
            char bplan[ZG_PATH], bout[ZG_PATH];
#ifdef _WIN32
            snprintf(bplan,sizeof bplan,"%s/plan_backslashed.txt",root);       /* a quote is no Windows file name */
            for (char *s = bplan; *s; s++) if (*s == '/') *s = '\\';
#else
            snprintf(bplan,sizeof bplan,"%s/plan \"q\" \\.txt",root);
#endif
            FILE *src = fopen(plan,"rb"), *dst = fopen(bplan,"wb");
            int ch;
            while (src && dst && (ch = fgetc(src)) != EOF) fputc(ch,dst);
            if (src) fclose(src);
            if (dst) fclose(dst);
            snprintf(bout,sizeof bout,"%s/plan_escaped",root);
            ZGT_CHECK(dst && zg_open(arena,root,&a) == 0 && zg_export_plan(&a,bout,bplan,4,0) == 0,"plan: an awkward plan path");
            snprintf(path,sizeof path,"%s/carve_complete.json",bout);
            const JsonValue *rep = Json_parse_file(arena,path,NULL);
            const char *got = rep ? Json_as_string(Json_object_get(rep,"plan")) : NULL;
            ZGT_CHECK(rep != NULL && got != NULL && strcmp(got,bplan) == 0,"plan: the report is JSON and names the plan exactly");
        }
        /* a zero-filled local chunk under the zero cube is accepted (an older download's 404 fill) */
        if (!compressed) {
            snprintf(path,sizeof path,"%s/1/0/1",root);
            f = fopen(path,"wb");
            if (f) { uint8_t zz[60]; memset(zz,0,sizeof zz); fwrite(zz,1,sizeof zz,f); fclose(f); }
            snprintf(plan,sizeof plan,"%s/plan_zero_only.txt",root);
            FILE *g = fopen(plan,"w");
            if (g) { fputs("z00004_y00004_x00004 zero\n",g); fclose(g); }
            snprintf(pout,sizeof pout,"%s/plan_zero_fill",root);
            ZGT_CHECK(f && g && zg_open(arena,root,&a) == 0 && zg_export_plan(&a,pout,plan,4,0) == 0,"plan: a zero-filled local chunk accepted");
            (void)ves_unlink(path);
        }
        /* refusals */
        snprintf(plan,sizeof plan,"%s/plan_bad_data.txt",root);
        f = fopen(plan,"w");
        if (f) { fputs("z00004_y00004_x00004 data\n",f); fclose(f); }
        snprintf(pout,sizeof pout,"%s/plan_bad_data",root);
        ZGT_CHECK(zg_open(arena,root,&a) == 0 && zg_export_plan(&a,pout,plan,4,0) != 0,"plan: a data cube over a missing chunk refused");
        snprintf(plan,sizeof plan,"%s/plan_bad_zero.txt",root);
        f = fopen(plan,"w");
        if (f) { fputs("z00000_y00000_x00000 zero\n",f); fclose(f); }
        snprintf(pout,sizeof pout,"%s/plan_bad_zero",root);
        ZGT_CHECK(zg_open(arena,root,&a) == 0 && zg_export_plan(&a,pout,plan,4,0) != 0,"plan: a zero cube over a chunk holding data refused");
        snprintf(plan,sizeof plan,"%s/plan_bad_line.txt",root);
        f = fopen(plan,"w");
        if (f) { fputs("z00002_y00000_x00000 data\n",f); fclose(f); }
        snprintf(pout,sizeof pout,"%s/plan_bad_line",root);
        ZGT_CHECK(zg_open(arena,root,&a) == 0 && zg_export_plan(&a,pout,plan,4,0) != 0,"plan: an unaligned cube refused");
        /* without the offset directive a partial cube stays refused (the plan mode before f0_boundary) */
        snprintf(plan,sizeof plan,"%s/plan_partial_legacy.txt",root);
        f = fopen(plan,"w");
        if (f) { fputs("z00008_y00000_x00000 data\n",f); fclose(f); }
        snprintf(pout,sizeof pout,"%s/plan_partial_legacy",root);
        ZGT_CHECK(zg_open(arena,root,&a) == 0 && zg_export_plan(&a,pout,plan,4,0) != 0,"plan: a partial cube refused without the directive");
        snprintf(path,sizeof path,"%s/plan_out/carve_complete.json",root);
        {
            FILE *r = fopen(path,"rb");
            char text[2048] = { 0 };
            size_t got = r ? fread(text,1,sizeof text - 1,r) : 0;
            if (r) fclose(r);
            ZGT_CHECK(got > 0 && strstr(text,"frame_offset_zyx") == NULL && strstr(text,"fill_cubes") == NULL,
                      "plan: no frame or fill fields without the directive or a fill cube");
        }
        Arena_dispose(&arena);
    }
    /* frame mode (f0_boundary): the "offset dz dy dx" directive names cubes world + offset; a partial data cube is the
     * array's voxels and zero past its shape (the fixture's x edge chunk holds bytes past the shape: never copied); a zero
     * cube may lie outside the array; a partial zero cube over unstored chunks, or over a local chunk zero inside the
     * array, is accepted; refusals: data outside the array, a negative world origin, the directive late, twice,
     * unaligned or with trailing text, a partial zero cube over data inside the array */
    for (int compressed = 0; compressed <= 1; compressed++) {
        Arena_T arena = Arena_new();
        ZgArray a;
        char plan[ZG_PATH], pout[ZG_PATH], ref[ZG_PATH];
        const long bbox[6] = {0,8,0,8,0,8};
        FILE *f;
        snprintf(root,sizeof root,"%s/frame_%s",base,compressed?"blosc":"raw");
        ZGT_CHECK(zgt_fixture(root,compressed) == 0,"frame fixture creation");
        snprintf(ref,sizeof ref,"%s/ref",root);
        ZGT_CHECK(zg_open(arena,root,&a) == 0 && zg_export(&a,ref,bbox,4,0) == 0,"frame reference export");
        snprintf(plan,sizeof plan,"%s/frame.txt",root);
        f = fopen(plan,"w");
        if (f) {
            fputs("# a boundary frame\noffset 4 4 4\n"
                  "z00004_y00004_x00004 data\n"       /* world (0,0,0), full */
                  "z00012_y00012_x00012 data\n"       /* world (8,8,8), partial on every axis */
                  "z00000_y00000_x00000 zero\n"       /* world (-4,-4,-4), outside */
                  "z00016_y00016_x00016 zero\n",      /* world (12,12,12), outside */
                  f);
            fclose(f);
        }
        snprintf(pout,sizeof pout,"%s/frame_out",root);
        ZGT_CHECK(f != NULL && zg_open(arena,root,&a) == 0 && zg_export_plan(&a,pout,plan,4,0) == 0,"frame export");
        {
            uint8_t *v = NULL, *r = NULL;
            int d = 0,h = 0,w = 0, d2 = 0,h2 = 0,w2 = 0, ok;
            char p2[ZG_PATH];
            snprintf(path,sizeof path,"%s/z00004_y00004_x00004.tif",pout);
            snprintf(p2,sizeof p2,"%s/z00000_y00000_x00000.tif",ref);
            ok = TiffIO_load(arena,path,&v,&d,&h,&w) == 0 && TiffIO_load(arena,p2,&r,&d2,&h2,&w2) == 0 &&
                 d == 4 && d2 == 4 && memcmp(v,r,64) == 0;
            ZGT_CHECK(ok,"frame: a full data cube under its shifted name == the box export's world cube");
            snprintf(path,sizeof path,"%s/z00012_y00012_x00012.tif",pout);
            ok = TiffIO_load(arena,path,&v,&d,&h,&w) == 0 && d == 4 && h == 4 && w == 4;
            for (int z = 0; ok && z < 4; z++)
            for (int y = 0; ok && y < 4; y++)
            for (int x = 0; ok && x < 4; x++) {
                const int inside = z + 8 < 9 && y + 8 < 10 && x + 8 < 11;
                if (v[(z*4+y)*4+x] != (inside ? zgt_value(z+8,y+8,x+8) : 0)) ok = 0;
            }
            ZGT_CHECK(ok,"frame: a partial data cube = the array's voxels, zero past the shape");
            ZGT_CHECK(zgt_value(8,8,11) != 0,"frame fixture: the edge chunk holds data past the shape");
            for (int c = 0; c < 2; c++) {
                snprintf(path,sizeof path,"%s/%s.tif",pout,c ? "z00016_y00016_x00016" : "z00000_y00000_x00000");
                ok = TiffIO_load(arena,path,&v,&d,&h,&w) == 0 && d == 4 && h == 4 && w == 4;
                for (int i = 0; ok && i < 64; i++) if (v[i]) ok = 0;
                ZGT_CHECK(ok,"frame: a zero cube outside the array is all zero");
            }
            snprintf(path,sizeof path,"%s/carve_complete.json",pout);
            FILE *rep = fopen(path,"rb");
            char text[2048] = { 0 };
            size_t got = rep ? fread(text,1,sizeof text - 1,rep) : 0;
            if (rep) fclose(rep);
            ZGT_CHECK(got > 0 && strstr(text,"\"frame_offset_zyx\":[4,4,4]") && strstr(text,"\"partial_cubes\":1") &&
                      strstr(text,"\"outside_cubes\":2"),"frame: the report states the offset, partial and outside cubes");
        }
        /* a partial zero cube over a chunk that holds data inside the array is refused */
        snprintf(plan,sizeof plan,"%s/frame_bad_zero.txt",root);
        f = fopen(plan,"w");
        if (f) { fputs("offset 0 0 0\nz00008_y00000_x00008 zero\n",f); fclose(f); }
        snprintf(pout,sizeof pout,"%s/frame_bad_zero",root);
        ZGT_CHECK(zg_open(arena,root,&a) == 0 && zg_export_plan(&a,pout,plan,4,0) != 0,"frame: a partial zero cube over data refused");
        /* unstore the edge chunk under world (8,8,8): a zero cube there is accepted, a data cube refused */
        snprintf(path,sizeof path,"%s/2/1/2",root);
        ZGT_CHECK(ves_unlink(path) == 0,"frame: unstore the edge chunk");
        snprintf(plan,sizeof plan,"%s/frame_zero_partial.txt",root);
        f = fopen(plan,"w");
        if (f) { fputs("offset 0 0 0\nz00008_y00008_x00008 zero\n",f); fclose(f); }
        snprintf(pout,sizeof pout,"%s/frame_zero_partial",root);
        ZGT_CHECK(zg_open(arena,root,&a) == 0 && zg_export_plan(&a,pout,plan,4,0) == 0,"frame: a partial zero cube over an unstored chunk");
        snprintf(plan,sizeof plan,"%s/frame_data_missing.txt",root);
        f = fopen(plan,"w");
        if (f) { fputs("offset 0 0 0\nz00008_y00008_x00008 data\n",f); fclose(f); }
        snprintf(pout,sizeof pout,"%s/frame_data_missing",root);
        ZGT_CHECK(zg_open(arena,root,&a) == 0 && zg_export_plan(&a,pout,plan,4,0) != 0,"frame: a partial data cube over a missing chunk refused");
        /* a local edge chunk zero inside the array but not past its shape: a zero cube is accepted (not scan data) */
        if (!compressed) {
            uint8_t zz[60];
            memset(zz,0,sizeof zz);
            for (int dz = 0; dz < 3; dz++)
            for (int dy = 0; dy < 5; dy++) zz[(dz*5+dy)*4+3] = 0xFF;        /* x = 11, past the shape 11 */
            f = fopen(path,"wb");
            if (f) { fwrite(zz,1,sizeof zz,f); fclose(f); }
            snprintf(plan,sizeof plan,"%s/frame_zero_partial.txt",root);
            snprintf(pout,sizeof pout,"%s/frame_zero_past_shape",root);
            ZGT_CHECK(f && zg_open(arena,root,&a) == 0 && zg_export_plan(&a,pout,plan,4,0) == 0,
                      "frame: a zero cube over a local chunk with bytes only past the shape accepted");
            (void)ves_unlink(path);
        }
        {
            static const char *const bad[] = {
                "offset 0 0 0\nz00012_y00000_x00000 data\n",        /* data wholly outside the array */
                "offset 4 0 0\nz00000_y00000_x00000 data\n",        /* data with a negative world origin */
                "z00000_y00000_x00000 data\noffset 0 0 0\n",        /* the directive after a cube */
                "offset 0 0 0\noffset 4 4 4\nz00000_y00000_x00000 data\n",
                "offset 2 0 0\nz00000_y00000_x00000 data\n",        /* not a multiple of the cube */
                "offset 0 0 0 4\nz00000_y00000_x00000 data\n",      /* trailing text */
            };
            for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
                snprintf(plan,sizeof plan,"%s/frame_bad_%zu.txt",root,i);
                f = fopen(plan,"w");
                if (f) { fputs(bad[i],f); fclose(f); }
                snprintf(pout,sizeof pout,"%s/frame_bad_%zu",root,i);
                ZGT_CHECK(f && zg_open(arena,root,&a) == 0 && zg_export_plan(&a,pout,plan,4,0) != 0,"frame: a bad plan refused");
            }
        }
        /* fill (f0_skip_empty.fill_known_empty): the cube [0,4)^3 lies on chunks (0,0,0) and (1,0,0); made the
         * reconstruction's fill (43), a fill line writes zeros; 43 and 0 is fill too; a second nonzero value is scan data
         * and an absent stored chunk is no evidence: both refused */
        if (!compressed) {
            uint8_t ch[60];
            char c0[ZG_PATH], c1[ZG_PATH];
            snprintf(c0,sizeof c0,"%s/0/0/0",root);
            snprintf(c1,sizeof c1,"%s/1/0/0",root);
            memset(ch,43,sizeof ch);
            for (int i = 0; i < 2; i++) {
                f = fopen(i ? c1 : c0,"wb");
                if (f) { fwrite(ch,1,sizeof ch,f); fclose(f); }
            }
            snprintf(plan,sizeof plan,"%s/fill.txt",root);
            f = fopen(plan,"w");
            if (f) { fputs("# fill\nz00000_y00000_x00000 fill\n",f); fclose(f); }
            snprintf(pout,sizeof pout,"%s/fill_ok",root);
            ZGT_CHECK(f && zg_open(arena,root,&a) == 0 && zg_export_plan(&a,pout,plan,4,0) == 0,"fill: a fill cube carved");
            {
                uint8_t *v = NULL;
                int d = 0,h = 0,w = 0,ok;
                char text[2048] = { 0 };
                snprintf(path,sizeof path,"%s/z00000_y00000_x00000.tif",pout);
                ok = TiffIO_load(arena,path,&v,&d,&h,&w) == 0 && d == 4 && h == 4 && w == 4;
                for (int i = 0; ok && i < 64; i++) if (v[i]) ok = 0;
                ZGT_CHECK(ok,"fill: the cube is all zero");
                snprintf(path,sizeof path,"%s/carve_complete.json",pout);
                FILE *rep = fopen(path,"rb");
                size_t got = rep ? fread(text,1,sizeof text - 1,rep) : 0;
                if (rep) fclose(rep);
                ZGT_CHECK(got > 0 && strstr(text,"\"fill_cubes\":1") && strstr(text,"\"43\":2"),
                          "fill: the report states one fill cube over two chunks of 43");
            }
            for (int i = 0; i < 60; i += 2) ch[i] = 0;               /* 43 and 0: still fill */
            f = fopen(c1,"wb");
            if (f) { fwrite(ch,1,sizeof ch,f); fclose(f); }
            snprintf(pout,sizeof pout,"%s/fill_mixed",root);
            ZGT_CHECK(f && zg_open(arena,root,&a) == 0 && zg_export_plan(&a,pout,plan,4,0) == 0,"fill: 43 and 0 accepted");
            ch[1] = 44;                                              /* a second nonzero value: scan data */
            f = fopen(c1,"wb");
            if (f) { fwrite(ch,1,sizeof ch,f); fclose(f); }
            snprintf(pout,sizeof pout,"%s/fill_data",root);
            ZGT_CHECK(f && zg_open(arena,root,&a) == 0 && zg_export_plan(&a,pout,plan,4,0) != 0,"fill: scan data refused");
            ZGT_CHECK(ves_unlink(c1) == 0,"fill: unstore a chunk");
            snprintf(pout,sizeof pout,"%s/fill_absent",root);
            ZGT_CHECK(zg_open(arena,root,&a) == 0 && zg_export_plan(&a,pout,plan,4,0) != 0,"fill: an absent stored chunk refused");
        }
        Arena_dispose(&arena);
    }
#undef ZGT_CHECK
    if (!fails && ves_selftest_clean(base) != 0) {
        fprintf(stderr,"[zarr grid selftest] could not remove the scratch %s\n",base);
        fails++;
    }
    fprintf(stderr,"[zarr grid selftest] %s (%d failures)%s%s\n",fails?"FAIL":"PASS",fails,
            fails ? "; scratch kept: " : "",fails ? base : "");
    return fails;
}
