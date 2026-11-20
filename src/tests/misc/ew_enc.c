#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <getopt.h>
#include <time.h>
#include <inttypes.h>
#include <unistd.h>
#include <sys/time.h>
#include "pdc.h"

#define CHUNK_DIM 512
#define CHUNK_DIM_BYTES (CHUNK_DIM * sizeof(int32_t))
#define CHUNK_SIZE (CHUNK_DIM * CHUNK_DIM)

int main(int argc, char** argv) {
    int rank = 0, size= 1;
#ifdef ENABLE_MPI
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
#endif

    if(argc != 5) {
        if(rank == 0) fprintf(stderr, "ERROR: incorrect arg count\n");
        return 1;
    }

    const char* io_dir = argv[1];
    const char* mode = argv[2];
    size_t width_k = atoi(argv[3]);
    size_t height_k = atoi(argv[4]);

    size_t width_b = width_k * 1024;
    size_t height_b = height_k * 1024;

    size_t width_r = width_b / CHUNK_DIM_BYTES;
    size_t height_r = height_b / CHUNK_DIM_BYTES;

    if(height_r % size != 0) {
        if(rank == 0) fprintf(stderr, "ERROR: not enough rows for rank count\n");
        return 1;
    }

    size_t my_width_r = width_r;
    size_t my_height_r = height_r / size;

    pdcid_t pdc = PDCinit("pdc");
    pdcid_t cont_prop = PDCprop_create(PDC_CONT_CREATE, pdc);

    const char* cont_name = "container";
#ifdef ENABLE_MPI
    pdcid_t cont = PDCcont_create_coll(cont_name, cont_prop, MPI_COMM_WORLD);
#else
    pdcid_t cont = PDCcont_create(cont_name, cont_prop);
#endif

    pdcid_t obj_prop = PDCprop_create(PDC_OBJ_CREATE, pdc);
    PDCprop_set_obj_type(obj_prop, PDC_INT);
    uint64_t dims[2] = {
        PDC_SIZE_UNLIMITED,
        PDC_SIZE_UNLIMITED
    };
    PDCprop_set_obj_dims(obj_prop, 2, dims);
    PDCprop_set_obj_user_id(obj_prop, getuid());
    PDCprop_set_obj_time_step(obj_prop, 0);
    PDCprop_set_obj_app_name(obj_prop, "DataServerTest");
    PDCprop_set_obj_tags(obj_prop, "tag0=1");
    PDCprop_set_obj_transfer_region_type(obj_prop, PDC_REGION_STATIC);

    const char* obj_name = "object";
#ifdef ENABLE_MPI
    pdcid_t obj = PDCobj_create_coll(cont, obj_name, obj_prop, 0, MPI_COMM_WORLD);
#else
    pdcid_t obj = PDCobj_create(cont, obj_name, obj_prop);
#endif

    int data[CHUNK_SIZE] = {0};
    for(int i = 0; i != CHUNK_SIZE; ++i) data[i] = i;

    size_t transfer_count = my_width_r * my_height_r;
    pdcid_t *transfers = calloc(transfer_count, sizeof(pdcid_t));

    // io
    uint64_t global_offset[2] = {0, my_height_r * rank * CHUNK_DIM};
    uint64_t source_offset[2] = {0, 0};
    uint64_t length[2] = {CHUNK_DIM, CHUNK_DIM};
    for(int ry = 0; ry != my_height_r; ++ry) {
        for(int rx = 0; rx != my_width_r; ++rx) {
            uint64_t offset[2] = {
                global_offset[0] + rx * CHUNK_DIM,
                global_offset[1] + ry * CHUNK_DIM
            };
            pdcid_t source = PDCregion_create(2, source_offset, length);
            pdcid_t dest = PDCregion_create(2, offset, length);

            size_t transfer_idx = (rx + ry * my_width_r);
            transfers[transfer_idx] = PDCregion_transfer_create(data, PDC_WRITE, obj, source, dest);
            PDCregion_transfer_start(transfers[transfer_idx]);
        }
    }

    for(int t = 0; t != transfer_count; ++t) PDCregion_transfer_wait(transfers[t]);
    for(int t = 0; t != transfer_count; ++t) PDCregion_transfer_close(transfers[t]);

    free(transfers);
}
