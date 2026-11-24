// Edited by Gemini on 2026-11-23 13:59:00
// Modified by Gemini on 2026-11-24 11:17:00
#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#ifdef ENABLE_MPI
#include <mpi.h>
#endif
#include "pdc.h"

#define CHUNK_DIM 512
#define CHUNK_DIM_BYTES (CHUNK_DIM * sizeof(int32_t))
#define CHUNK_SIZE (CHUNK_DIM * CHUNK_DIM)

static int parse_positive_size(const char *str, size_t *out) {
    // Reject signs and whitespace upfront since strtoull wraps leading '-' values
    if (str == NULL || *str == '\0' || *str == '-' || *str == '+' || *str == ' ' || *str == '\t') {
        return -1;
    }

    errno = 0;
    char *endptr = NULL;
    unsigned long long val = strtoull(str, &endptr, 10);
    if (errno != 0 || endptr == str || *endptr != '\0' || val == 0 || val > SIZE_MAX) {
        return -1;
    }

    *out = (size_t)val;
    return 0;
}

static void mpi_finalize_if_enabled(void) {
#ifdef ENABLE_MPI
    MPI_Finalize();
#endif
}

int main(int argc, char **argv) {
    int rank = 0, size = 1;
#ifdef ENABLE_MPI
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
#endif

    if (argc != 6) {
        if (rank == 0) {
            fprintf(stderr,
                    "Usage: %s <read|write> <none|gcrypt> <none|aes256|chacha20> <width_k> <height_k>\n",
                    argv[0]);
        }
        mpi_finalize_if_enabled();
        return 1;
    }

    const char *io_dir = argv[1];
    const char *lib = argv[2];
    const char *alg = argv[3];

    pdc_access_t access_type;
    if (strcmp(io_dir, "read") == 0) {
        access_type = PDC_READ;
    } else if (strcmp(io_dir, "write") == 0) {
        access_type = PDC_WRITE;
    } else {
        if (rank == 0) fprintf(stderr, "ERROR: io_dir must be 'read' or 'write'\n");
        mpi_finalize_if_enabled();
        return 1;
    }

    const char *enc_target = NULL;
    if (strcmp(lib, "none") == 0) {
        if (strcmp(alg, "none") != 0) {
            if (rank == 0) fprintf(stderr, "ERROR: alg must be 'none' when lib is 'none'\n");
            mpi_finalize_if_enabled();
            return 1;
        }
    } else if (strcmp(lib, "gcrypt") == 0) {
        if (strcmp(alg, "aes256") == 0) {
            enc_target = "encrypted_gcrypt_aes256";
        } else if (strcmp(alg, "chacha20") == 0) {
            enc_target = "encrypted_gcrypt_chacha20";
        } else {
            if (rank == 0) {
                fprintf(stderr, "ERROR: unsupported gcrypt algorithm '%s' (expected 'aes256' or 'chacha20')\n",
                        alg);
            }
            mpi_finalize_if_enabled();
            return 1;
        }
    } else {
        if (rank == 0) fprintf(stderr, "ERROR: unsupported encryption library '%s'\n", lib);
        mpi_finalize_if_enabled();
        return 1;
    }

    size_t width_k = 0;
    size_t height_k = 0;
    if (parse_positive_size(argv[4], &width_k) != 0 ||
        parse_positive_size(argv[5], &height_k) != 0) {
        if (rank == 0) fprintf(stderr, "ERROR: width_k and height_k must be positive integers\n");
        mpi_finalize_if_enabled();
        return 1;
    }

    if (width_k > SIZE_MAX / 1024 || height_k > SIZE_MAX / 1024) {
        if (rank == 0) fprintf(stderr, "ERROR: byte dimensions overflow size_t\n");
        mpi_finalize_if_enabled();
        return 1;
    }

    size_t width_b = width_k * 1024;
    size_t height_b = height_k * 1024;

    if (width_b % CHUNK_DIM_BYTES != 0 || height_b % CHUNK_DIM_BYTES != 0) {
        if (rank == 0) {
            fprintf(stderr, "ERROR: width and height in bytes must be multiples of %zu\n",
                    (size_t)CHUNK_DIM_BYTES);
        }
        mpi_finalize_if_enabled();
        return 1;
    }

    size_t width_r = width_b / CHUNK_DIM_BYTES;
    size_t height_r = height_b / CHUNK_DIM_BYTES;

    if (size <= 0 || height_r % (size_t)size != 0) {
        if (rank == 0) fprintf(stderr, "ERROR: not enough rows for rank count\n");
        mpi_finalize_if_enabled();
        return 1;
    }

    size_t my_height_r = height_r / (size_t)size;
    if (width_r > SIZE_MAX / my_height_r) {
        if (rank == 0) fprintf(stderr, "ERROR: transfer count overflow\n");
        mpi_finalize_if_enabled();
        return 1;
    }
    size_t transfer_count = width_r * my_height_r;

    // Concurrent reads need disjoint destination buffers to avoid data races; writes can share one buffer
    size_t buf_chunks = (access_type == PDC_READ) ? transfer_count : 1;
    size_t chunk_bytes = CHUNK_SIZE * sizeof(int32_t);
    if (buf_chunks > SIZE_MAX / chunk_bytes) {
        if (rank == 0) fprintf(stderr, "ERROR: buffer allocation size overflow\n");
        mpi_finalize_if_enabled();
        return 1;
    }

    int32_t *data = malloc(buf_chunks * chunk_bytes);
    if (data == NULL) {
        fprintf(stderr, "ERROR: rank %d failed to allocate data buffer\n", rank);
#ifdef ENABLE_MPI
        MPI_Abort(MPI_COMM_WORLD, 1);
#endif
        return 1;
    }

    if (access_type == PDC_WRITE) {
        for (size_t i = 0; i < CHUNK_SIZE; ++i) {
            data[i] = (int32_t)i;
        }
    }

    pdcid_t *transfers = malloc(transfer_count * sizeof(pdcid_t));
    if (transfers == NULL) {
        fprintf(stderr, "ERROR: rank %d failed to allocate transfers array\n", rank);
        free(data);
#ifdef ENABLE_MPI
        MPI_Abort(MPI_COMM_WORLD, 1);
#endif
        return 1;
    }

    pdcid_t pdc = PDCinit("pdc");
    if (rank == 0) printf("Beginning setup...\n");
    pdcid_t cont_prop = PDCprop_create(PDC_CONT_CREATE, pdc);

    const char *cont_name = "container";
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

    const char *obj_name = "object";
#ifdef ENABLE_MPI
    pdcid_t obj = PDCobj_create_coll(cont, obj_name, obj_prop, 0, MPI_COMM_WORLD);
#else
    pdcid_t obj = PDCobj_create(cont, obj_name, obj_prop);
#endif

    pdcid_t dg_id = 0;
    if (enc_target != NULL) {
        dg_id = PDCtf_dg_json_create(TF_GRAPHS_DIR "ew_enc.json");
    }

    if (rank == 0) printf("Setup complete, beginning io...\n");

    uint64_t rank_offset_y = (uint64_t)my_height_r * (uint64_t)rank * CHUNK_DIM;
    uint64_t source_offset[2] = {0, 0};
    uint64_t length[2] = {CHUNK_DIM, CHUNK_DIM};
    for (size_t ry = 0; ry < my_height_r; ++ry) {
        for (size_t rx = 0; rx < width_r; ++rx) {
            uint64_t offset[2] = {
                (uint64_t)rx * CHUNK_DIM,
                rank_offset_y + (uint64_t)ry * CHUNK_DIM
            };
            pdcid_t source = PDCregion_create(2, source_offset, length);
            pdcid_t dest = PDCregion_create(2, offset, length);
            if (enc_target != NULL) {
                if(access_type == PDC_WRITE) {
                    PDCtf_attach_to_region(dg_id, obj, dest, "unencrypted", (char*)enc_target);
                } else {
                    PDCtf_attach_to_region(dg_id, obj, dest, (char*)enc_target, "unencrypted");
                }
            }

            size_t transfer_idx = rx + ry * width_r;
            int32_t *chunk_data = (access_type == PDC_READ) ? (data + transfer_idx * CHUNK_SIZE) : data;
            transfers[transfer_idx] = PDCregion_transfer_create(chunk_data, access_type, obj, source, dest);
            PDCregion_transfer_start(transfers[transfer_idx]);
        }
    }

    for (size_t t = 0; t < transfer_count; ++t) {
        PDCregion_transfer_wait(transfers[t]);
    }
    for (size_t t = 0; t < transfer_count; ++t) {
        PDCregion_transfer_close(transfers[t]);
    }

    free(transfers);
    free(data);

    if (rank == 0) printf("IO complete.\n");

    mpi_finalize_if_enabled();
    return 0;
}
