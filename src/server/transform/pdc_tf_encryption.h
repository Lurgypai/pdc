#ifndef PDC_TF_ENCRYPTION_H
#define PDC_TF_ENCRYPTION_H

#include "pdc_client_server_common.h"
#include "pdc_logger.h"
#include "pdc_tf_user.h"

#include <stdlib.h>
#include <string.h>

#define PDC_TF_KEY_BYTES 32

static inline bool
load_encryption_key(const char *name, unsigned char key[PDC_TF_KEY_BYTES])
{
    static const char digits[] = "0123456789abcdefABCDEF";
    const char       *hex      = getenv(name);
    if (!hex || strlen(hex) != 2 * PDC_TF_KEY_BYTES || strspn(hex, digits) != 2 * PDC_TF_KEY_BYTES) {
        LOG_ERROR("%s must contain a 32-byte key encoded as 64 hexadecimal digits\n", name);
        return false;
    }

    for (size_t i = 0; i < PDC_TF_KEY_BYTES; i++) {
        size_t high = strchr(digits, hex[2 * i]) - digits;
        size_t low  = strchr(digits, hex[2 * i + 1]) - digits;
        key[i]      = ((high < 16 ? high : high - 6) << 4) | (low < 16 ? low : low - 6);
    }
    return true;
}

static inline void
clear_encryption_key(unsigned char key[PDC_TF_KEY_BYTES])
{
    volatile unsigned char *bytes = key;
    for (size_t i = 0; i < PDC_TF_KEY_BYTES; i++)
        bytes[i] = 0;
}

static inline bool
encryption_region_bytes(const pdc_tf_region_t *region, size_t *length)
{
    int unit = PDC_get_var_type_size(region->pdc_var_type);
    if (unit <= 0 || region->ndim == 0 || region->ndim > DIM_MAX)
        return false;

    size_t bytes = (size_t)unit;
    for (size_t i = 0; i < region->ndim; i++) {
        if (region->size[i] == 0 || region->size[i] > SIZE_MAX / bytes)
            return false;
        bytes *= region->size[i];
    }
    *length = bytes;
    return true;
}

static inline bool
save_encryption_region(pdc_tf_internal_param *param, char *name, const pdc_tf_region_t *region)
{
    pdc_tf_region_t  shape = {.ndim = region->ndim, .pdc_var_type = region->pdc_var_type};
    pdc_tf_region_t *saved;
    uint64_t         size;
    void            *data = NULL;

    memcpy(shape.size, region->size, region->ndim * sizeof(*region->size));

    if (PDCtf_get_func_param(param->dg, name, PDC_TF_CPU_DEVICE, param->flat_conceptual_offset, &data,
                             &size) &&
        data && size == sizeof(*saved)) {
        saved  = data;
        *saved = shape;
        return true;
    }

    saved = malloc(sizeof(*saved));
    if (!saved)
        return false;
    *saved = shape;
    if (!PDCtf_set_func_param(param->dg, name, PDC_TF_CPU_DEVICE, param->flat_conceptual_offset, saved,
                              sizeof(*saved))) {
        free(saved);
        return false;
    }
    return true;
}

static inline bool
load_encryption_region(pdc_tf_internal_param *param, char *name, pdc_tf_region_t *region,
                       size_t *plaintext_len)
{
    void    *data = NULL;
    uint64_t size;
    if (!PDCtf_get_func_param(param->dg, name, PDC_TF_CPU_DEVICE, param->flat_conceptual_offset, &data,
                              &size) ||
        !data || size != sizeof(*region)) {
        LOG_ERROR("Missing or invalid region metadata for %s\n", name);
        return false;
    }

    memcpy(region, data, sizeof(*region));
    return encryption_region_bytes(region, plaintext_len);
}

#endif
