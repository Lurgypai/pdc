#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef ENABLE_MPI
#include <mpi.h>
#endif

#include "pdc.h"
#include "pdc_client_connect.h"

#define CHUNK_DIM 512
#define CHUNK_SIZE ((size_t)CHUNK_DIM * (size_t)CHUNK_DIM)
#define MAX_IN_FLIGHT 256

typedef struct {
    pdcid_t transfer;
    pdcid_t remote_region;
} transfer_slot_t;

static int
parse_positive_size(const char *str, size_t *out)
{
    char *             endptr = NULL;
    unsigned long long val;

    if (str == NULL || *str == '\0' || *str == '-' || *str == '+' || *str == ' ' || *str == '\t')
        return -1;

    errno = 0;
    val   = strtoull(str, &endptr, 10);
    if (errno != 0 || endptr == str || *endptr != '\0' || val == 0 || val > SIZE_MAX)
        return -1;

    *out = (size_t)val;
    return 0;
}

static void
mpi_finalize_if_enabled(void)
{
#ifdef ENABLE_MPI
    MPI_Finalize();
#endif
}

static void
fatal_api(int rank, const char *what)
{
    fprintf(stderr, "ERROR: rank %d: %s failed\n", rank, what);
#ifdef ENABLE_MPI
    MPI_Abort(MPI_COMM_WORLD, 1);
#endif
    exit(EXIT_FAILURE);
}

static double
write_clock(int rank)
{
    struct timespec now;

    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0)
        fatal_api(rank, "clock_gettime");
    return (double)now.tv_sec + (double)now.tv_nsec * 1e-9;
}

static void
report_write_timings(int rank, double api_return, double native_complete)
{
    double elapsed[2] = {api_return, native_complete};
#ifdef ENABLE_MPI
    double local[2] = {api_return, native_complete};
    if (MPI_Reduce(local, elapsed, 2, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD) != MPI_SUCCESS)
        fatal_api(rank, "MPI_Reduce");
#endif
    if (rank == 0) {
        printf("api_return\t%.9f\n", elapsed[0]);
        printf("native_complete\t%.9f\n", elapsed[1]);
    }
}

int
main(int argc, char **argv)
{
    if (argc == 2 && strcmp(argv[1], "--version") == 0) {
        puts("ew_enc 2");
        return EXIT_SUCCESS;
    }

    int rank = 0, size = 1;

#ifdef ENABLE_MPI
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
#endif

    if (argc != 6) {
        if (rank == 0)
            fprintf(stderr,
                    "Usage: %s <read|write> <none|gcrypt> <none|aes256|chacha20> <width_k> <height_k>\n",
                    argv[0]);
        mpi_finalize_if_enabled();
        return EXIT_FAILURE;
    }

    const char *io_dir = argv[1];
    const char *lib    = argv[2];
    const char *alg    = argv[3];

    pdc_access_t access_type;
    if (strcmp(io_dir, "read") == 0)
        access_type = PDC_READ;
    else if (strcmp(io_dir, "write") == 0)
        access_type = PDC_WRITE;
    else {
        if (rank == 0)
            fprintf(stderr, "ERROR: io_dir must be 'read' or 'write'\n");
        mpi_finalize_if_enabled();
        return EXIT_FAILURE;
    }

    char *enc_target = NULL;
    if (strcmp(lib, "none") == 0) {
        if (strcmp(alg, "none") != 0) {
            if (rank == 0)
                fprintf(stderr, "ERROR: alg must be 'none' when lib is 'none'\n");
            mpi_finalize_if_enabled();
            return EXIT_FAILURE;
        }
    }
    else if (strcmp(lib, "gcrypt") == 0) {
        if (strcmp(alg, "aes256") == 0)
            enc_target = "encrypted_gcrypt_aes256";
        else if (strcmp(alg, "chacha20") == 0)
            enc_target = "encrypted_gcrypt_chacha20";
        else {
            if (rank == 0)
                fprintf(stderr,
                        "ERROR: unsupported gcrypt algorithm '%s' (expected 'aes256' or 'chacha20')\n",
                        alg);
            mpi_finalize_if_enabled();
            return EXIT_FAILURE;
        }
    }
    else {
        if (rank == 0)
            fprintf(stderr, "ERROR: unsupported encryption library '%s'\n", lib);
        mpi_finalize_if_enabled();
        return EXIT_FAILURE;
    }

    size_t width_k = 0, height_k = 0;
    if (parse_positive_size(argv[4], &width_k) != 0 || parse_positive_size(argv[5], &height_k) != 0) {
        if (rank == 0)
            fprintf(stderr, "ERROR: width_k and height_k must be positive integers\n");
        mpi_finalize_if_enabled();
        return EXIT_FAILURE;
    }

    if (width_k > SIZE_MAX / 1024 || height_k > SIZE_MAX / 1024) {
        if (rank == 0)
            fprintf(stderr, "ERROR: dimensions overflow size_t\n");
        mpi_finalize_if_enabled();
        return EXIT_FAILURE;
    }

    /* width_k and height_k are KiB along each dimension. Convert to PDC elements. */
    size_t width_elems  = (width_k * 1024) / sizeof(int32_t);
    size_t height_elems = (height_k * 1024) / sizeof(int32_t);

    if (width_elems % CHUNK_DIM != 0 || height_elems % CHUNK_DIM != 0) {
        if (rank == 0)
            fprintf(stderr,
                    "ERROR: each dimension must contain an integral number of %d-element chunks\n",
                    CHUNK_DIM);
        mpi_finalize_if_enabled();
        return EXIT_FAILURE;
    }

    size_t chunk_cols = width_elems / CHUNK_DIM;
    size_t chunk_rows = height_elems / CHUNK_DIM;

    if (chunk_rows % (size_t)size != 0) {
        if (rank == 0)
            fprintf(stderr, "ERROR: chunk rows must be evenly divisible by the MPI rank count\n");
        mpi_finalize_if_enabled();
        return EXIT_FAILURE;
    }

    size_t my_chunk_rows = chunk_rows / (size_t)size;
    if (chunk_cols > SIZE_MAX / my_chunk_rows) {
        if (rank == 0)
            fprintf(stderr, "ERROR: transfer count overflow\n");
        mpi_finalize_if_enabled();
        return EXIT_FAILURE;
    }
    size_t transfer_count = chunk_cols * my_chunk_rows;
    size_t window_size    = transfer_count < MAX_IN_FLIGHT ? transfer_count : MAX_IN_FLIGHT;

    /* Reads need one destination per active transfer. Writes share one immutable chunk. */
    size_t buffer_chunks = (access_type == PDC_READ) ? window_size : 1;
    size_t chunk_bytes   = CHUNK_SIZE * sizeof(int32_t);
    int32_t *data = malloc(buffer_chunks * chunk_bytes);
    if (data == NULL) {
        fprintf(stderr, "ERROR: rank %d failed to allocate data buffer\n", rank);
#ifdef ENABLE_MPI
        MPI_Abort(MPI_COMM_WORLD, 1);
#endif
        return EXIT_FAILURE;
    }

    if (access_type == PDC_WRITE) {
        for (size_t i = 0; i < CHUNK_SIZE; ++i)
            data[i] = (int32_t)i;
    }

    transfer_slot_t *slots = malloc(window_size * sizeof(*slots));
    if (slots == NULL) {
        fprintf(stderr, "ERROR: rank %d failed to allocate request metadata\n", rank);
        free(data);
#ifdef ENABLE_MPI
        MPI_Abort(MPI_COMM_WORLD, 1);
#endif
        return EXIT_FAILURE;
    }

    pdcid_t pdc = PDCinit("pdc");
    if (pdc == 0)
        fatal_api(rank, "PDCinit");

    if (rank == 0)
        printf("Beginning setup...\n");

    const char *obj_name = "object";
    pdcid_t     cont_prop = 0, cont = 0, obj_prop = 0, obj = 0;

    if (access_type == PDC_WRITE) {
        cont_prop = PDCprop_create(PDC_CONT_CREATE, pdc);
        if (cont_prop == 0)
            fatal_api(rank, "PDCprop_create(PDC_CONT_CREATE)");

#ifdef ENABLE_MPI
        cont = PDCcont_create_coll("container", cont_prop, MPI_COMM_WORLD);
#else
        cont = PDCcont_create("container", cont_prop);
#endif
        if (cont == 0)
            fatal_api(rank, "PDCcont_create");

        obj_prop = PDCprop_create(PDC_OBJ_CREATE, pdc);
        if (obj_prop == 0)
            fatal_api(rank, "PDCprop_create(PDC_OBJ_CREATE)");

        if (PDCprop_set_obj_type(obj_prop, PDC_INT) < 0)
            fatal_api(rank, "PDCprop_set_obj_type");

        /* Static partitioning divides the declared height across data servers.
         * Pad it so each partition boundary falls between chunks. Splitting a
         * chunk would prevent the transfer from matching its encryption graph. */
        uint64_t partition_alignment = (uint64_t)pdc_server_num_g * CHUNK_DIM;
        uint64_t object_height = ((height_elems - 1) / partition_alignment + 1) * partition_alignment;
        uint64_t dims[2] = {width_elems, object_height};
        if (PDCprop_set_obj_dims(obj_prop, 2, dims) < 0)
            fatal_api(rank, "PDCprop_set_obj_dims");

        if (PDCprop_set_obj_transfer_region_type(obj_prop, PDC_REGION_STATIC) < 0)
            fatal_api(rank, "PDCprop_set_obj_transfer_region_type");

#ifdef ENABLE_MPI
        obj = PDCobj_create_coll(cont, obj_name, obj_prop, 0, MPI_COMM_WORLD);
#else
        obj = PDCobj_create(cont, obj_name, obj_prop);
#endif
        if (obj == 0)
            fatal_api(rank, "PDCobj_create");
    }
    else {
#ifdef ENABLE_MPI
        obj = PDCobj_open_coll(obj_name, pdc, MPI_COMM_WORLD);
#else
        obj = PDCobj_open(obj_name, pdc);
#endif
        if (obj == 0)
            fatal_api(rank, "PDCobj_open");
    }

    /*
     * Transform mappings are attached and sent to the server on writes. Reads
     * use the mapping stored by the server for the matching object region.
     */
    pdcid_t dg_id = 0;
    if (access_type == PDC_WRITE && enc_target != NULL) {
        dg_id = PDCtf_dg_json_create(TF_GRAPHS_DIR "ew_enc.json");
        if (dg_id == 0)
            fatal_api(rank, "PDCtf_dg_json_create");
    }

    if (rank == 0)
        printf("Setup complete, beginning io...\n");

    uint64_t local_offset[2] = {0, 0};
    uint64_t region_size[2]  = {CHUNK_DIM, CHUNK_DIM};
    pdcid_t  local_region    = PDCregion_create(2, local_offset, region_size);
    if (local_region == 0)
        fatal_api(rank, "PDCregion_create(local)");

    uint64_t rank_offset_y = (uint64_t)my_chunk_rows * (uint64_t)rank * CHUNK_DIM;
    double write_start = 0.0, api_return = 0.0, native_complete = 0.0;
    if (access_type == PDC_WRITE) {
#ifdef ENABLE_MPI
        if (MPI_Barrier(MPI_COMM_WORLD) != MPI_SUCCESS)
            fatal_api(rank, "MPI_Barrier");
#endif
        write_start = write_clock(rank);
    }

    /* Close each batch to release its bulk handles before starting more transfers. */
    for (size_t first = 0; first < transfer_count;) {
        size_t remaining  = transfer_count - first;
        size_t batch_size = remaining < window_size ? remaining : window_size;
        for (size_t t = 0; t < batch_size; ++t) {
            size_t   chunk     = first + t;
            uint64_t offset[2] = {(uint64_t)(chunk % chunk_cols) * CHUNK_DIM,
                                  rank_offset_y + (uint64_t)(chunk / chunk_cols) * CHUNK_DIM};

            slots[t].remote_region = PDCregion_create(2, offset, region_size);
            if (slots[t].remote_region == 0)
                fatal_api(rank, "PDCregion_create(remote)");

            if (dg_id != 0 &&
                PDCtf_attach_to_region(dg_id, obj, slots[t].remote_region, "unencrypted", enc_target) < 0)
                fatal_api(rank, "PDCtf_attach_to_region");

            int32_t *chunk_data = (access_type == PDC_READ) ? data + t * CHUNK_SIZE : data;

            slots[t].transfer =
                PDCregion_transfer_create(chunk_data, access_type, obj, local_region, slots[t].remote_region);
            if (slots[t].transfer == 0)
                fatal_api(rank, "PDCregion_transfer_create");

            if (PDCregion_transfer_start(slots[t].transfer) < 0)
                fatal_api(rank, "PDCregion_transfer_start");
        }
        int last_write_batch = access_type == PDC_WRITE && batch_size == remaining;
        if (last_write_batch)
            api_return = write_clock(rank) - write_start;

        for (size_t t = 0; t < batch_size; ++t) {
            if (PDCregion_transfer_wait(slots[t].transfer) < 0)
                fatal_api(rank, "PDCregion_transfer_wait");
            if (last_write_batch && t + 1 == batch_size)
                native_complete = write_clock(rank) - write_start;
            if (PDCregion_transfer_close(slots[t].transfer) < 0)
                fatal_api(rank, "PDCregion_transfer_close");
            if (PDCregion_close(slots[t].remote_region) < 0)
                fatal_api(rank, "PDCregion_close(remote)");
        }

        if (access_type == PDC_READ) {
            for (size_t t = 0; t < batch_size; ++t) {
                for (size_t i = 0; i < CHUNK_SIZE; ++i) {
                    if (data[t * CHUNK_SIZE + i] != (int32_t)i) {
                        fprintf(stderr, "ERROR: rank %d read incorrect data in chunk %zu at element %zu\n",
                                rank, first + t, i);
                        fatal_api(rank, "read verification");
                    }
                }
            }
        }
        first += batch_size;
    }

    if (access_type == PDC_WRITE)
        report_write_timings(rank, api_return, native_complete);

    if (PDCregion_close(local_region) < 0)
        fatal_api(rank, "PDCregion_close(local)");

    if (dg_id != 0 && PDCtf_close_dg(dg_id) < 0)
        fatal_api(rank, "PDCtf_close_dg");

    if (PDCobj_close(obj) < 0)
        fatal_api(rank, "PDCobj_close");

    if (access_type == PDC_WRITE) {
        if (PDCcont_close(cont) < 0)
            fatal_api(rank, "PDCcont_close");
        if (PDCprop_close(obj_prop) < 0)
            fatal_api(rank, "PDCprop_close(object)");
        if (PDCprop_close(cont_prop) < 0)
            fatal_api(rank, "PDCprop_close(container)");
    }

    if (PDCclose(pdc) < 0)
        fatal_api(rank, "PDCclose");

    free(slots);
    free(data);

    if (rank == 0)
        printf("IO complete.\n");

    mpi_finalize_if_enabled();
    return EXIT_SUCCESS;
}

